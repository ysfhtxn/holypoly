"""V5-O fixed-Gate diagnostics in original raw-sample order."""

import numpy as np
import pandas as pd
from cohort import FILE, NT, check
from d_metrics import FOCUS, describe
from measures import save_table
from n_metrics import key, transitions

BASES = ("d4", "d10")
FRAME_STAGES = ("p0", "p1", "p3")
BETAS = (0.10, 0.125, 0.15, 0.20)
LEVELS = (0.05, 0.10, 0.20)
CENTERS = (80, 100, 120)
HALF_NT = 10
WINDOW = 16
BEST = key("d4", "nearest", 0.10)


def rate_specs():
    """Train only nearest-window Rate with the same step budget at every beta."""
    return {
        key("d4", "nearest", beta): dict(
            base="d4",
            mode="local_nearest",
            rate_beta=beta,
            fixed_gate=True,
            stream="original",
            cap_nt=150,
            zero_nt_length_weight=0.5,
        )
        for beta in BETAS
    }


def validate_frames(rows, gates):
    """Return ragged offsets for [sum(valid_frames)] Gate arrays in read order."""
    counts = rows.valid_frames.to_numpy(np.int64)
    check((counts > 0).all(), "empty valid frame interval")
    edges = np.r_[0, counts.cumsum()]
    for base in BASES:
        g = gates[base]
        check(
            g.shape == (edges[-1],)
            and np.isfinite(g).all()
            and g.min() >= 0
            and g.max() <= 1,
            "invalid Gate buffer",
        )
    return edges


def onset(gate, unit, cut):
    """Locate the first low window after an already complete high window."""
    if len(gate) < 2 * WINDOW:
        return np.nan, np.nan
    sums = np.r_[0.0, gate.cumsum(dtype=float)]
    avg = (sums[WINDOW:] - sums[:-WINDOW]) / WINDOW
    high = np.flatnonzero(avg >= cut)
    if not len(high):
        return np.nan, np.nan
    low = np.flatnonzero((avg < cut) & (np.arange(len(avg)) >= high[0] + WINDOW))
    if not len(low):
        return np.nan, np.nan
    start = low[0]
    return start, unit * sums[start]


def spatial(job, gates):
    """P0 pairs normalized positions. P1 uses a common ungated duration axis."""
    refs = job.refs
    rows = refs["d4"]
    edges = validate_frames(rows, gates)
    stride = job.head["poly_stride"]
    cut = job.plan["gate_cut"]
    bins, events, paired = [], [], []
    for i, row in enumerate(rows.itertuples()):
        uid = row.Index
        data = {k: v[edges[i] : edges[i + 1]].astype(float) for k, v in gates.items()}
        n = row.valid_frames
        info = dict(
            read_id=uid,
            nominal_length_nt=row.nominal_length_nt,
            focus=row.focus,
            quality_tier=row.quality_tier,
            pod5_file_id=row.pod5_file_id,
            label_source=row.label_source,
            status_d4=row.status,
            status_d10=refs["d10"].at[uid, "status"],
            failure_d4=row.failure_reason,
            failure_d10=refs["d10"].at[uid, "failure_reason"],
        )
        if "p0" in job.stages:
            # Match V5-E's floor(10 * frame / n), displayed as 1 through 10.
            bounds = (np.arange(11) * n + 9) // 10
            left, right = data["d4"], data["d10"]
            for j, (a, b) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
                if a == b:
                    continue
                x, y = left[a:b], right[a:b]
                bins.append(
                    dict(
                        **info,
                        decile=j + 1,
                        frames=b - a,
                        start_sample=row.chunk_start_sample + a * stride,
                        end_sample=min(
                            row.chunk_end_sample, row.chunk_start_sample + b * stride
                        ),
                        gate_d4=x.mean(),
                        gate_d10=y.mean(),
                        delta_gate=(y - x).mean(),
                        newly_low=((x >= cut) & (y < cut)).mean(),
                        newly_high=((x < cut) & (y >= cut)).mean(),
                    )
                )
        if "p1" not in job.stages:
            continue
        # Axis independent of both gates and alphas. Include a partial final stride.
        unit = stride / row.s_used
        axis = (np.arange(n) + 0.5) * unit
        for base, g in data.items():
            alpha = refs[base].alpha.iloc[0]
            start, acc = onset(g, unit * alpha, cut)
            events.append(
                dict(
                    **info,
                    model=base,
                    valid_frames=n,
                    event=np.isfinite(start),
                    first_low_frame=start,
                    start_sample=row.chunk_start_sample + start * stride,
                    duration_equiv_nt=start * unit,
                    accumulated_nt=acc,
                    total_duration_equiv_nt=n * unit,
                    accumulated_90_110=int(90 <= acc <= 110)
                    if np.isfinite(acc)
                    else np.nan,
                )
            )
        for center in CENTERS:
            if n * unit < center + HALF_NT:
                continue
            before = (axis >= center - HALF_NT) & (axis < center)
            after = (axis >= center) & (axis < center + HALF_NT)
            result = dict(
                **info, center_nt=center, all_centers=n * unit >= max(CENTERS) + HALF_NT
            )
            for base, g in data.items():
                result[f"{base}_before"] = g[before].mean()
                result[f"{base}_after"] = g[after].mean()
                result[f"{base}_change"] = g[after].mean() - g[before].mean()
            result["delta_change"] = result["d10_change"] - result["d4_change"]
            paired.append(result)
    if bins:
        frame = pd.DataFrame(bins)
        save_table(frame, job.out / "p0_reads.tsv")
        stats = frame.groupby([NT, "decile"]).agg(
            n=("read_id", "size"),
            gate_d4=("gate_d4", "mean"),
            gate_d10=("gate_d10", "mean"),
            delta_gate=("delta_gate", "mean"),
            newly_low=("newly_low", "mean"),
            newly_high=("newly_high", "mean"),
        )
        save_table(stats.reset_index(), job.out / "p0_summary.tsv")
    if events:
        frame = pd.DataFrame(events)
        save_table(frame, job.out / "p1_reads.tsv")
        stats = frame.groupby(["model", NT]).agg(
            n=("read_id", "size"),
            events=("event", "sum"),
            median_duration_nt=("duration_equiv_nt", "median"),
            median_accumulated_nt=("accumulated_nt", "median"),
            near_100=("accumulated_90_110", "sum"),
        )
        save_table(stats.reset_index(), job.out / "p1_summary.tsv")
        cols = [
            *info,
            "center_nt",
            "all_centers",
            "d4_before",
            "d4_after",
            "d10_before",
            "d10_after",
            "d4_change",
            "d10_change",
            "delta_change",
        ]
        support = pd.DataFrame(paired, columns=cols)
        save_table(support, job.out / "p1_windows.tsv")
        for suffix, block in (
            ("window_summary", support),
            ("matched_windows", support.loc[support.all_centers.eq(True)]),
        ):
            stats = block.groupby([NT, "center_nt"]).agg(
                n=("read_id", "size"),
                d4_change=("d4_change", "mean"),
                d10_change=("d10_change", "mean"),
                delta_change=("delta_change", "mean"),
            )
            save_table(stats.reset_index(), job.out / f"p1_{suffix}.tsv")


def changed(ref, tag, sums, stride):
    """Intervene on Gate only, retaining the recipient's speed, alpha and calls."""
    check(
        len(sums) == len(ref)
        and np.isfinite(sums).all()
        and (sums >= 0).all()
        and (sums <= ref.valid_frames + 1e-5).all(),
        "invalid counterfactual Gate sum",
    )
    length = stride * ref.alpha * sums / ref.s_used
    return ref.assign(
        model=tag,
        gate_sum=sums,
        gate_coverage=sums / ref.valid_frames,
        predicted_nt=length,
        constant_rate_nt=length,
        combined_nt=length.mask(ref.status.eq("zero_nt"), 0).mask(
            ref.status.eq("failure")
        ),
    )


def compare_variants(job, stage, blocks):
    """Report paired regression and early-zero changes with explicit failure counts."""
    summaries, reads = [], []
    for base, variants in blocks.items():
        for tag, rows in variants.items():
            reads.append(rows.assign(base=base))
            others = [base]
            if stage == "p4" and tag not in (base, BEST):
                others.append(BEST)
            for other in others:
                stats = describe(rows, variants[other]).assign(
                    model=tag,
                    base=base,
                    reference=other,
                    beta=rows.rate_beta.iloc[0],
                    smoke=job.smoke,
                )
                stats["net10"] = stats.gained10 - stats.lost10
                stats["hits10"] = np.rint(stats.n * stats.within10).astype(int)
                summaries.append(stats)
    summary = pd.concat(summaries, ignore_index=True)
    save_table(pd.concat(reads).reset_index(), job.out / f"{stage}_reads.tsv")
    save_table(summary, job.out / f"{stage}_summary.tsv")
    compact = summary[
        summary.group.isin(["positive", "nt_150", "nt_0", "prior_short"])
        & summary.reference.eq(summary.base)
    ]
    save_table(compact, job.out / f"{stage}_overview.tsv")
    print(
        stage,
        compact[
            compact["mode"].eq("early_zero")
            & compact.group.isin(["positive", "nt_150"])
        ][
            [
                "model",
                "group",
                "n",
                "failures",
                "hits10",
                "net10",
                "nominal_mae",
                "nominal_bias",
            ]
        ]
        .round(3)
        .to_string(index=False),
    )


def swaps(job):
    """P2 is exact on archived sums because both recipient Rates are constant."""
    blocks = {}
    for base, donor in (BASES, BASES[::-1]):
        rows, other = job.refs[base], job.refs[donor]
        keys = [NT, FILE, "chunk_start_sample", "chunk_end_sample", "valid_frames"]
        check(rows[keys].equals(other[keys]), "unpaired Gate swap")
        tag = f"{base}_gate_from_{donor}"
        blocks[base] = {
            base: rows,
            tag: changed(rows, tag, other.gate_sum, job.head["poly_stride"]),
        }
    compare_variants(job, "p2", blocks)


def soften(job, gates):
    """P3 compare floors and partial opening on all reads including nominal zero."""
    offsets = validate_frames(job.refs["d4"], gates)[:-1]
    blocks = {}
    for base, ref in job.refs.items():
        blocks[base] = {base: ref}
        g = gates[base].astype(float)
        for level in LEVELS:
            for mode, v in (
                ("floor", np.maximum(g, level)),
                ("blend", g + level * (1 - g)),
            ):
                tag = f"{base}_{mode}_{round(level * 100):02d}"
                sums = np.add.reduceat(v, offsets)
                blocks[base][tag] = changed(ref, tag, sums, job.head["poly_stride"])
    compare_variants(job, "p3", blocks)


def rate_report(job, scores):
    """P4 compare larger bounds with the budget-matched 10% control."""
    compare_variants(job, "p4", {"d4": scores})
    records = []
    for tag, rows in scores.items():
        if tag in ("d4", BEST):
            continue
        records.append(
            transitions(rows, scores[BEST]).assign(model=tag, reference=BEST)
        )
    save_table(pd.concat(records, ignore_index=True), job.out / "p4_vs_b100.tsv")
    if job.steps == job.meta["steps"] and not job.smoke:
        drift = (
            scores[BEST].predicted_nt - job.nearest.loc[scores[BEST].index].predicted_nt
        )
        save_table(
            pd.DataFrame(
                [
                    dict(
                        n=len(drift),
                        max_delta_nt=drift.abs().max(),
                        above_001_nt=drift.abs().gt(0.01).sum(),
                        mean_delta_nt=drift.abs().mean(),
                    )
                ]
            ),
            job.out / "p4_control_replay.tsv",
        )


def audit_long(job):
    """P5 partition 150 nt ceilings, without moving candidate boundaries."""
    cols = [
        "cohort",
        "candidate_ms",
        "speed_log_sd",
        "has_platform",
        "platform_coverage",
        "right_edge_unknown",
        "uncertain_boundary",
        "internal_interruption",
        "move_anomaly",
        "multiple_platforms",
        "cross_head_platform",
        "endpoint",
        "available_right_samples",
        "left_gap_samples",
        "right_gap_samples",
        "internal_gap_samples",
    ]
    long = job.audit
    frame = job.refs["d4"]
    data = frame[frame[NT].eq(150)].join(long[cols], validate="one_to_one")
    check(
        data.focus.equals(data.cohort.eq(FOCUS)) and data.candidate_ms.gt(0).all(),
        "changed historical short cohort",
    )
    stride = job.head["poly_stride"]
    beta = job.nearest.rate_beta.iloc[0]
    target = 140.0
    data["nearest_nt"] = job.nearest.loc[data.index, "combined_nt"]
    data["nearest_hit"] = data.nearest_nt.sub(150).abs().le(10)
    data["s_nearest2"] = job.nearest.loc[data.index, "s_nearest2"]
    data["at_max_rate_nt"] = data.constant_rate_nt * (1 + beta)
    data["at_min_rate_nt"] = data.constant_rate_nt * (1 - beta)
    capacity = stride * data.alpha * data.valid_frames * (1 + beta)
    data["required_max_samples_per_nt"] = capacity / target
    for name, speed in (
        ("used", data.s_used),
        ("original", data.original_s_local),
        ("nearest", data.s_nearest2),
        ("median", pd.Series(job.plan["train_median"], index=data.index)),
    ):
        check(
            speed.gt(0).all() and np.isfinite(speed).all(), "invalid timing reference"
        )
        data[f"open_max_{name}_nt"] = capacity / speed.clip(*job.head["s_local_clamp"])
    data["deficit"] = np.select(
        [
            data.open_max_used_nt.lt(target) & data.open_max_median_nt.lt(target),
            data.open_max_used_nt.lt(target),
            data.at_max_rate_nt.lt(target),
            data.at_min_rate_nt.gt(160),
        ],
        ["short_even_at_median", "sensitive_to_speed", "gate_limited", "above_at_min"],
        default="within_rate_range",
    )
    extra = (
        np.ceil(target * data.s_used / (stride * data.alpha * (1 + beta)))
        - data.valid_frames
    )
    data["extra_frames_needed"] = extra.clip(lower=0).astype(int)
    data["extra_grid_samples"] = data.extra_frames_needed * stride
    data["extra_grid_ms"] = (
        data.extra_grid_samples
        * data.candidate_ms
        / (data.chunk_end_sample - data.chunk_start_sample)
    )
    save_table(data.reset_index(), job.out / "p5_reads.tsv")
    save_table(data[data.focus].reset_index(), job.out / "p5_focus.tsv")

    def summarize(block):
        """Count unassessed boundary flags separately from observed negatives."""
        extra = block.loc[block.extra_frames_needed.gt(0), "extra_grid_ms"]
        values = dict(
            n=len(block),
            failures=block.status.eq("failure").sum(),
            hits10=block.combined_nt.sub(150).abs().le(10).sum(),
            nearest_hits10=block.nearest_hit.sum(),
            below_max=block.at_max_rate_nt.lt(target).sum(),
            below_open=block.open_max_used_nt.lt(target).sum(),
            median_candidate_ms=block.candidate_ms.median(),
            median_extra_ms=block.extra_grid_ms.median(),
            median_extra_ms_when_short=extra.median(),
            no_right_room=block.available_right_samples.eq(0).sum(),
            insufficient_right_room=block.available_right_samples.lt(
                block.extra_grid_samples
            ).sum(),
        )
        for k in ("used", "original", "median", "nearest"):
            values[f"short_open_{k}"] = block[f"open_max_{k}_nt"].lt(target).sum()
        for k in (
            "right_edge_unknown",
            "uncertain_boundary",
            "internal_interruption",
            "move_anomaly",
            "multiple_platforms",
            "cross_head_platform",
        ):
            values[k + "_yes"] = block[k].eq(1).sum()
            values[k + "_missing"] = block[k].isna().sum()
        return values

    for suffix, keys in (
        ("summary", ["cohort"]),
        ("by_deficit", ["cohort", "deficit"]),
        ("by_speed", ["cohort", "speed_reliability"]),
    ):
        result = [
            dict(zip(keys, values, strict=True), **summarize(block))
            for values, block in data.groupby(keys, dropna=False)
        ]
        save_table(pd.DataFrame(result), job.out / f"p5_{suffix}.tsv")

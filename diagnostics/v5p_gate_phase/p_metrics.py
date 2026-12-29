"""V5-P. Phase and pair diagnostics on checked, unpadded V5-O Gates."""

import numpy as np
import pandas as pd
from cohort import FILE, NT, check
from d_metrics import describe
from measures import save_table

CAP = 100
BETA = 0.10
GRID = tuple(i / 8 for i in range(9))
BIN_FRAMES = 50
GLOBAL = "d10_global_b100"
NEAREST = "d10_nearest_b100"
ID_FIELDS = [
    NT,
    FILE,
    "label_source",
    "quality_tier",
    "speed_reliability",
    "chunk_start_sample",
    "chunk_end_sample",
    "valid_frames",
    "s_used",
    "focus",
    "status",
    "shared_status",
    "failure_reason",
]
REPORT_FIELDS = [
    *ID_FIELDS,
    "model",
    "predicted_nt",
    "combined_nt",
    "gate_sum",
    "gate_coverage",
]


def pair_index(counts):
    """Index complete pairs in a flat valid-frame buffer, restarting at each read."""
    offsets = np.r_[0, np.cumsum(counts, dtype=np.int64)]
    pair_offsets = np.r_[0, np.cumsum(counts // 2, dtype=np.int64)]
    check((counts >= 2).all(), "at least one complete frame pair required per read")
    first = 2 * np.arange(pair_offsets[-1]) + np.repeat(
        offsets[:-1] - 2 * pair_offsets[:-1], counts // 2
    )
    return offsets, pair_offsets, first


def phase_features(ref, gate, cut, stride):
    """Decompose [sum(valid_frames)] into ordered even/odd pairs and a possible tail."""
    n = ref.valid_frames.to_numpy(np.int64)
    edges, offsets, i = pair_index(n)
    a, b = gate[i].astype(float), gate[i + 1].astype(float)
    tail = np.where(n % 2, gate[edges[1:] - 1], 0.0)

    def total(v):
        """Sum a complete-pair quantity within each read."""
        return np.add.reduceat(v, offsets[:-1], dtype=float)

    left, right = total(a), total(b)
    x, y = a >= cut, b >= cut
    high = gate >= cut
    frame = np.arange(len(gate)) - np.repeat(edges[:-1], n)

    def flips(lag):
        """Exclude all comparisons across raw read boundaries."""
        changed = (high != np.roll(high, lag)) & (frame >= lag)
        return np.add.reduceat(changed, edges[:-1]) / np.maximum(1, n - lag)

    pairs = n // 2
    unit = stride * ref.alpha / ref.s_used
    out = ref[REPORT_FIELDS].assign(
        frame_bin_start=(n // BIN_FRAMES) * BIN_FRAMES,
        duration_samples=ref.chunk_end_sample - ref.chunk_start_sample,
        duration_equiv_nt=n * stride / ref.s_used,
        even_gate=(left + tail) / (n - pairs),
        odd_gate=right / pairs,
        flip1=flips(1),
        flip2=flips(2),
        pairs=pairs,
        tail_gate=tail,
        even_sum=left + tail,
        odd_sum=right,
        pair_mass_mean=(left + right) / pairs,
        signed_gap=(left - right) / pairs,
        absolute_gap=total(abs(a - b)) / pairs,
        both_open=total(x & y) / pairs,
        even_only=total(x & ~y) / pairs,
        odd_only=total(~x & y) / pairs,
        both_closed=total(~x & ~y) / pairs,
        pair_nt=(left + right) * unit,
        tail_nt=tail * unit,
        add_odd=total(np.maximum(a - b, 0)),
        add_even=total(np.maximum(b - a, 0)),
    )
    check(
        np.allclose(left + right + tail, ref.gate_sum, atol=1e-5, rtol=0)
        and np.allclose(out.pair_nt + out.tail_nt, ref.predicted_nt, atol=0.01, rtol=0),
        "pair decomposition changed Gate integral",
    )
    return out


def write_phase(job, features):
    """P0 and P2 report read-weighted strata and complete-pair mass conservation."""
    frame = pd.concat(features.values()).reset_index()
    for stage, cols in (
        (
            "p0",
            [
                "gate_coverage",
                "even_gate",
                "odd_gate",
                "flip1",
                "flip2",
                "duration_equiv_nt",
            ],
        ),
        (
            "p2",
            [
                "pairs",
                "pair_mass_mean",
                "signed_gap",
                "absolute_gap",
                "both_open",
                "even_only",
                "odd_only",
                "both_closed",
                "pair_nt",
                "tail_nt",
                "add_odd",
                "add_even",
            ],
        ),
    ):
        if stage not in job.stages:
            continue
        fields = [
            "read_id",
            *REPORT_FIELDS,
            "duration_samples",
            "frame_bin_start",
            *cols,
        ]
        data = frame[list(dict.fromkeys(fields))].copy()
        data["failure"] = data.status.eq("failure")
        data["frequent_flips"] = frame.flip1.ge(0.5)
        save_table(data, job.out / f"{stage}_reads.tsv")
        for key in [None, "frame_bin_start", "quality_tier", "speed_reliability", FILE]:
            keys = ["model", NT] + ([key] if key else [])
            stats = data.groupby(keys, dropna=False).agg(
                n=("read_id", "size"),
                failures=("failure", "sum"),
                frequent_flips=("frequent_flips", "sum"),
                **{k: (k, "mean") for k in cols},
            )
            suffix = "summary" if key is None else "by_" + key
            save_table(stats.reset_index(), job.out / f"{stage}_{suffix}.tsv")
    if "p2" in job.stages:
        counts = job.refs["d10"].valid_frames.to_numpy(np.int64)
        _, offsets, i = pair_index(counts)
        pairs = {}
        for base, gate in job.gates.items():
            pairs[base + "_mass"] = gate[i] + gate[i + 1]
            pairs[base + "_gap"] = gate[i] - gate[i + 1]
        np.savez_compressed(
            job.out / "p2_pairs.npz",
            read_ids=np.asarray(job.refs["d10"].index, dtype=str),
            offsets=offsets,
            **pairs,
        )


def intervention(ref, name, gate_sum, predicted, correction=0.0):
    """Keep recipient speed, calls and failure masks for an alternative integral."""
    check(
        gate_sum.index.equals(ref.index)
        and predicted.index.equals(ref.index)
        and gate_sum.between(-1e-6, ref.valid_frames + 1e-6).all()
        and np.isfinite(predicted).all()
        and predicted.ge(-1e-6).all(),
        "invalid or unpaired Gate intervention",
    )
    return ref.assign(
        model=name,
        gate_sum=gate_sum,
        gate_coverage=gate_sum / ref.valid_frames,
        predicted_nt=predicted,
        combined_nt=predicted.mask(ref.status.eq("zero_nt"), 0).mask(
            ref.status.eq("failure")
        ),
        fraction=correction,
    )


def fixed(ref, name, mass, stride, correction=0.0):
    """Convert a modified Gate sum to nt at the recipient's constant Rate."""
    return intervention(
        ref, name, mass, stride * ref.alpha * mass / ref.s_used, correction
    )


def report(job, stage, models, comparisons):
    """Publish continuous and early-zero agreement, with matched gains and losses."""
    tables = []
    for tag, other in comparisons:
        rows, control = models[tag], models[other]
        stats = describe(rows, control).assign(
            model=tag, reference=other, smoke=job.smoke
        )
        stats["hits10"] = np.rint(stats.n * stats.within10).astype(int)
        stats["net10"] = stats.gained10 - stats.lost10
        tables.append(stats)
    result = pd.concat(tables, ignore_index=True)
    save_table(result, job.out / f"{stage}_summary.tsv")
    compact = result[
        (result["mode"] == "early_zero")
        & result.group.isin(["positive", "nt_0", "nt_100", "nt_150", "prior_short"])
    ]
    save_table(compact, job.out / f"{stage}_overview.tsv")
    reads = pd.concat([df[REPORT_FIELDS + ["fraction"]] for df in models.values()])
    save_table(reads.reset_index(), job.out / f"{stage}_reads.tsv")
    print(
        stage,
        compact.loc[
            compact.group.eq("nt_150"),
            [
                "model",
                "reference",
                "n",
                "hits10",
                "net10",
                "under",
                "over",
                "nominal_mae",
                "nominal_bias",
            ],
        ]
        .round(3)
        .to_string(index=False),
    )


def sweep(job, features):
    """P1 exchange phases and change only complete pairs for within-read controls."""
    models = {}
    comparisons = []
    for base, donor in [("d10", "d4"), ("d4", "d10")]:
        ref = job.refs[base]
        own = features[base]
        other = features[donor]
        models[base] = ref.assign(fraction=0.0)
        comparisons.append((base, base))
        masses = {
            "donor_even": other.even_sum + own.odd_sum,
            "donor_odd": own.even_sum + other.odd_sum,
            "donor_both": other.gate_sum,
            "copy_even": 2 * own.even_sum - own.tail_gate,
            "copy_odd": 2 * own.odd_sum + own.tail_gate,
            "pair_max": own.gate_sum + own.add_odd + own.add_even,
            "pair_mean": own.gate_sum,
        }
        for method, mass in masses.items():
            name = f"{base}_{method}"
            models[name] = fixed(ref, name, mass, job.stride)
            comparisons.append((name, base))
        if base == "d10":
            for k in GRID[1:]:
                name = f"d10_raise_odd_{round(1000 * k):04d}"
                models[name] = fixed(
                    ref, name, own.gate_sum + k * own.add_odd, job.stride, k
                )
                comparisons.append((name, base))
    report(job, "p1", models, comparisons)


def calibrate(ref, delta):
    """Choose a fraction per held-out file using only other 1..100 nt raw scores."""
    check(
        ref.index.is_unique
        and ref.index.equals(delta.index)
        and not ref[FILE].isna().any()
        and ref[FILE].nunique() >= 2,
        "need paired rows and at least two POD5 files",
    )
    selected = pd.Series(np.nan, index=ref.index, dtype=float)
    trace = []
    for held in sorted(ref[FILE].unique()):
        test = ref[FILE].eq(held)
        train = ref.loc[
            ~test & ref[NT].between(1, CAP) & ref.shared_status.ne("failure")
        ]
        check(
            len(train) > 0
            and train[NT].max() <= CAP
            and not train[FILE].eq(held).any(),
            "invalid calibration split",
        )
        scores = []
        for k in GRID:
            ae = (train.predicted_nt + k * delta.loc[train.index] - train[NT]).abs()
            check(np.isfinite(ae).all(), "nonfinite calibration score")
            scores.append(
                dict(
                    held_file=held,
                    n_fit=len(train),
                    n_held=test.sum(),
                    fit_max_nt=train[NT].max(),
                    fraction=k,
                    hits10=ae.le(10).sum(),
                    nominal_mae=ae.mean(),
                )
            )
        best = min(
            scores,
            key=lambda row: (-row["hits10"], row["nominal_mae"], row["fraction"]),
        )
        selected.loc[test] = best["fraction"]
        trace.extend(dict(row, selected=row is best) for row in scores)
    check(selected.isin(GRID).all(), "incomplete calibration")
    return selected, pd.DataFrame(trace)


def rate_comparison(job, features, nearest_delta=None):
    """P3-P4 retain the same out-of-file Gate correction across all Rate arms."""
    ref = job.refs["d10"]
    gain = features["d10"].add_odd
    delta = job.stride * ref.alpha * gain / ref.s_used
    fraction, trace = calibrate(ref, delta)
    save_table(trace, job.out / "calibration.tsv")
    mass = ref.gate_sum + fraction * gain
    models = {
        "d10": ref.assign(fraction=0.0),
        "gate": fixed(ref, "gate", mass, job.stride, fraction),
    }
    controls = [("d10", "d10"), ("gate", "d10")]
    if "p3" in job.stages:
        report(job, "p3", models, controls)
    if "p4" not in job.stages:
        return
    for tag, rate in job.rates.items():
        if tag == GLOBAL:
            # Global T1 uses one constant multiplier for all valid frames of a read.
            inc = gain * (rate.predicted_nt / ref.gate_sum)
        else:
            check(
                tag == NEAREST
                and nearest_delta is not None
                and nearest_delta.index.equals(ref.index),
                "missing local T1 increments",
            )
            inc = nearest_delta
        check(
            np.isfinite(inc).all() and (abs(inc - delta) <= BETA * delta + 1e-4).all(),
            "T1 increment exceeds trained Rate bounds",
        )
        both = "gate_" + tag
        models[tag] = rate.assign(fraction=0.0)
        models[both] = intervention(
            ref, both, mass, rate.predicted_nt + fraction * inc, fraction
        )
        controls.extend([(tag, "d10"), (both, "d10"), (both, tag), (both, "gate")])
    report(job, "p4", models, controls)


def ceilings(job):
    """P5 audit the archived D4 150 nt cohort at the four existing denominators."""
    df = job.audit.copy()
    speeds = ["used", "original", "median", "nearest"]
    short = pd.DataFrame({k: df[f"open_max_{k}_nt"].lt(140) for k in speeds})
    df["short_count"] = short.sum(axis=1)
    df["short_all"] = short.all(axis=1)
    df["short_pattern"] = short.astype(int).astype(str).agg("".join, axis=1)
    df["shortfall_nt"] = (140 - df.open_max_used_nt).clip(lower=0)
    df["speed_change_pct"] = 100 * (df.required_max_samples_per_nt / df.s_used - 1)
    df["right_room_short"] = df.available_right_samples.lt(df.extra_grid_samples)
    save_table(df.reset_index(), job.out / "p5_reads.tsv")

    def summary(rows):
        """Separate speed sensitivity, missing evidence and theoretical headroom."""
        use = short.loc[rows.index]
        extra = rows.loc[use.used, "extra_grid_ms"]
        return dict(
            n=len(rows),
            failures=rows.status.eq("failure").sum(),
            actual_hits=rows.nearest_hit.sum(),
            mean_gate=rows.gate_coverage.mean(),
            median_ms=rows.candidate_ms.median(),
            short_current=use.used.sum(),
            short_all=rows.short_all.sum(),
            short_some=rows.short_count.between(1, 3).sum(),
            short_none=rows.short_count.eq(0).sum(),
            median_extra_ms_if_short=extra.median(),
            right_room_short=rows.right_room_short.sum(),
            edge_unknown=rows.right_edge_unknown.eq(1).sum(),
            edge_missing=rows.right_edge_unknown.isna().sum(),
            interruption=rows.internal_interruption.eq(1).sum(),
            interruption_missing=rows.internal_interruption.isna().sum(),
        )

    for key in ["cohort", "short_pattern", "speed_reliability", "deficit"]:
        keys = ["cohort"] if key == "cohort" else ["cohort", key]
        stats = [
            dict(zip(keys, values, strict=True), **summary(group))
            for values, group in df.groupby(keys, dropna=False)
        ]
        suffix = "summary" if key == "cohort" else "by_" + key
        save_table(pd.DataFrame(stats), job.out / f"p5_{suffix}.tsv")
    records = []
    for label, rows in df.groupby("cohort"):
        for k in speeds:
            sub = short.loc[rows.index]
            records.append(
                dict(
                    cohort=label,
                    speed=k,
                    n=len(rows),
                    below_140=sub[k].sum(),
                    released=(sub.used & ~sub[k]).sum(),
                    new_short=(~sub.used & sub[k]).sum(),
                )
            )
    save_table(pd.DataFrame(records), job.out / "p5_speeds.tsv")

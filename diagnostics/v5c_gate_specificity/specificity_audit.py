"""Offline matched-platform, upper-tail and Gate/alpha diagnostics."""

import numpy as np
import pandas as pd
from archives import read_long
from closure import validate_frames, validate_scores
from cohort import NT, check, table
from insertions import DOSES, GRID
from measures import save_table
from odd_regions import platform_mask
from probe import checked
from quick import FIELDS
from repeat_probe import DONOR_FRAMES
from window_metrics import ID, publish

TAGS = ("c2", "c5")


def aligned(rows, frames):
    """Measure soft Gate inside and outside provisional spans in raw samples."""
    records = []
    for (tag, uid), f in frames.groupby(["model", ID], sort=False):
        row = rows.loc[uid]
        mask = platform_mask(row)
        a = f.start_sample.to_numpy() - row.chunk_start_sample
        b = f.end_sample.to_numpy() - row.chunk_start_sample
        widths = b - a
        check(
            a[0] == 0
            and b[-1] == len(mask)
            and np.array_equal(a[1:], b[:-1])
            and (widths > 0).all(),
            "invalid raw sample coverage",
        )
        gate = f.gate.to_numpy()
        mass = f.contribution_nt.to_numpy()
        cum = np.r_[0, mask.cumsum()]
        inside = cum[b] - cum[a]
        outside = widths - inside
        valid = inside.sum() > 0
        contrast = valid and outside.sum() > 0
        g_in = np.average(gate, weights=inside) if valid else np.nan
        g_out = np.average(gate, weights=outside) if contrast else np.nan
        nt_in = mass @ (inside / widths) if valid else np.nan
        records.append(
            dict(
                read_id=uid,
                model=tag,
                nominal_length_nt=row[NT],
                label_source=row.label_source,
                quality_tier=row.quality_tier,
                supported=valid,
                comparable=contrast,
                reason="no_platform"
                if not valid
                else ("" if contrast else "no_outside"),
                platform_fraction=mask.mean() if valid else np.nan,
                inside_samples=inside.sum(),
                outside_samples=outside.sum() if valid else np.nan,
                inside_gate=g_in,
                outside_gate=g_out,
                gate_contrast=g_in - g_out,
                inside_nt=nt_in,
                outside_nt=mass.sum() - nt_in,
                inside_mass_fraction=nt_in / mass.sum() if mass.sum() > 0 else np.nan,
                even_sum=gate[::2].sum(),
                odd_sum=gate[1::2].sum(),
                gate_sum=gate.sum(),
                gate_mean=gate.mean(),
                nt_per_unit=row.nt_per_unit,
                valid_frames=len(gate),
                predicted_nt=mass.sum(),
            )
        )
    return pd.DataFrame(records)


def extreme(job, full, scores, frames, regions):
    """Keep all reads and rank only positive-labeled, positive-bias nonfailures."""
    qc = table(checked(job.qc, "08_summary/read_decomposition.tsv", job.qc_done))
    check(
        qc.split.eq("validation").all() and qc[FIELDS].equals(full[FIELDS]),
        "unpaired evidence",
    )
    ids = job.frame_panel.index if job.smoke else full.index
    fields = [
        "quality_tier",
        "s_local",
        "valid_frames",
        "speed_reliability",
        "platform_samples",
        "platform_coverage",
        "has_platform",
        "right_edge_unknown",
        "uncertain_boundary",
        "cross_head_platform",
        "multiple_platforms",
        "internal_interruption",
        "move_anomaly",
        "signal_mad_pa",
        "s_train_median",
        "chunk_start_sample",
        "chunk_end_sample",
    ]
    df = qc.loc[ids, [NT, "label_source", "label_status", *fields]].copy()
    df["frame_support"] = df.index.isin(job.frame_panel.index)
    df["replay_panel"] = df.index.isin(job.panel.index)
    for tag in TAGS:
        model = scores[scores.model.eq(tag)].set_index(ID).loc[ids]
        df[tag + "_nt"] = model.predicted_nt
        df[tag + "_status"] = model.shared_status
        df[tag + "_gate_frames"] = model.gate_sum
        df[tag + "_bias_nt"] = (model.predicted_nt - model[NT]).mask(model.failure)
        df[tag + "_zero"] = model.zero
        df[tag + "_failure"] = model.failure
    df["c5_minus_c2_nt"] = df.c5_nt - df.c2_nt
    df["c5_above10"] = df.c5_bias_nt.gt(10) & df.c5_bias_nt.notna()
    df["candidate_equivalent_nt"] = full.loc[ids, "raw_duration_nt"]
    df["c5_train_speed_nt"] = (
        df.c5_gate_frames
        * full.loc[ids, "alpha"]
        * GRID
        / df.s_train_median.clip(*job.plan["model_config"]["s_local_clamp"])
    )
    eligible = df[NT].gt(0) & df.c5_bias_nt.gt(0)
    df["rank"] = df.c5_bias_nt.where(eligible).rank(ascending=False, method="first")
    df["panel_rank"] = df.c5_bias_nt.where(eligible & df.frame_support).rank(
        ascending=False, method="first"
    )
    for tag in TAGS:
        part = regions[regions.model.eq(tag)].set_index(ID)
        df = df.join(part[["inside_nt", "outside_nt"]].add_prefix(tag + "_"))
    featured = df["rank"].le(job.top) | df.panel_rank.le(job.top)
    output = df.reset_index()
    save_table(output, job.out / "p4_reads.tsv")
    save_table(
        df.loc[featured].sort_values("rank").reset_index(), job.out / "p4_extremes.tsv"
    )
    summary = df.groupby(NT).agg(
        n=("c5_nt", "size"),
        c5_zero=("c5_zero", "sum"),
        c5_failure=("c5_failure", "sum"),
        c5_bias_nt=("c5_bias_nt", "mean"),
        c5_above10=("c5_above10", "sum"),
        c5_max_nt=("c5_nt", "max"),
        c5_max_bias_nt=("c5_bias_nt", "max"),
        c5_p99_bias_nt=("c5_bias_nt", lambda a: a.quantile(0.99)),
        c2_bias_nt=("c2_bias_nt", "mean"),
        frame_support=("frame_support", "sum"),
    )
    save_table(summary.reset_index(), job.out / "p4_summary.tsv")
    focus = df.index[featured & df.frame_support]
    odd = read_long(checked(job.cl, "p1_odd_frames.tsv", job.rc))
    odd = odd[odd[ID].isin(focus)]
    event = frames[frames[ID].isin(focus)].copy()
    event = event.merge(
        odd[[ID, "frame", "mean_pa", "platform_fraction"]],
        on=[ID, "frame"],
        how="left",
        validate="many_to_one",
    )
    check(event.mean_pa.notna().equals(event.frame.mod(2).eq(1)), "missing odd current")
    save_table(event, job.out / "p4_extreme_frames.tsv")


def phase_variants(df):
    """Reweight existing integrals without fitting, editing labels or running heads."""
    n = df.valid_frames
    check(
        (n >= 2).all()
        and (df.odd_sum >= -1e-4).all()
        and (df.even_sum >= -1e-4).all()
        and (df.odd_sum <= n // 2 + 1e-3).all()
        and (df.even_sum <= (n + 1) // 2 + 1e-3).all(),
        "invalid odd or even mass",
    )
    gate = df.even_sum + df.odd_sum
    check(
        np.allclose(
            gate * df.nt_per_unit * df.alpha, df.predicted_nt, atol=0.01, rtol=0
        ),
        "native integral mismatch",
    )
    versions = {
        "native": gate,
        "odd_only": df.odd_sum,
        "even_only": df.even_sum,
        "odd_density": df.odd_sum * n / (n // 2),
        "even_density": df.even_sum * n / ((n + 1) // 2),
        "all_open": n,
    }
    for scale, value in (("learned", df.alpha), ("unit", 1.0)):
        for variant, mass in versions.items():
            pred = mass * df.nt_per_unit * value
            delta = pred - df.predicted_nt
            yield df.assign(
                scale=scale,
                variant=variant,
                adjusted_nt=pred,
                change_nt=delta,
                abs_change_nt=delta.abs(),
                shift_gt10=delta.abs().gt(10),
            )


def phase_inputs(regions, scores, trace):
    """Recover extension phase totals using the even-length, phase-aligned edit."""
    keys = ["model", ID]
    reg = regions.set_index(keys)
    native = (
        reg[["odd_sum", "even_sum", "nt_per_unit", "predicted_nt", "valid_frames", NT]]
        .join(scores.set_index(keys)[["alpha", "shared_status"]], validate="one_to_one")
        .reset_index()
    )
    native["copies"] = 0
    prior = trace[trace.encoder.eq("tuned")].copy()
    prev = prior.join(
        reg[["nt_per_unit", "odd_sum", "predicted_nt"]].rename(
            columns={"predicted_nt": "old_nt"}
        ),
        on=keys,
        validate="many_to_one",
    )
    check(
        np.allclose(prev.old_nt, prev.native_nt, atol=0.01, rtol=0),
        "extension baseline differs from original frames",
    )
    added = prev.copies * DONOR_FRAMES
    odd = (
        prev.odd_sum
        - (prev.valid_frames // 2) * prev.odd_original_drop
        + (added // 2) * prev.odd_inserted_gate
    )
    total = prev.predicted_nt / (prev.alpha * prev.nt_per_unit)
    extended = prev.assign(
        odd_sum=odd,
        even_sum=total - odd,
        valid_frames=prev.valid_frames + added,
        shared_status=prev.new_status,
    )
    return pd.concat([native, extended[native.columns]], ignore_index=True)


def parity(out, df):
    """Pair +4/+8 on the 64-read subset. Original read agreement is nominal only."""
    data = pd.concat(phase_variants(df), ignore_index=True)
    keys = ["model", "scale", "variant"]
    unit = data.nt_per_unit
    data["zero"] = data.shared_status.eq("zero_nt")
    data["failure"] = data.shared_status.eq("failure")
    data["nominal_abs_delta_nt"] = (
        (data.adjusted_nt - data[NT]).abs().where(data.copies.eq(0) & ~data.failure)
    )
    data["nominal_within10"] = (
        (data.nominal_abs_delta_nt.le(10) & ~data.failure)
        .where(data.copies.eq(0), np.nan)
        .astype(float)
    )
    pairs = (
        data[data.copies.gt(0)].sort_values([*keys, ID, "copies"]).groupby([*keys, ID])
    )
    check(
        pairs.size().eq(2).all() and set(data.copies) == {0, *DOSES},
        "missing paired doses",
    )
    data["marginal_response"] = pairs.adjusted_nt.diff() / (
        (DOSES[1] - DOSES[0]) * DONOR_FRAMES * unit
    )
    check(data.marginal_response.notna().equals(data.copies.eq(8)), "unpaired margins")
    publish(
        out,
        "p5",
        data,
        [*keys, "copies"],
        [
            "adjusted_nt",
            "change_nt",
            "abs_change_nt",
            "shift_gt10",
            "nominal_abs_delta_nt",
            "nominal_within10",
            "marginal_response",
            "zero",
            "failure",
        ],
    )


def audits(job):
    """Validate raw coordinates and archived model identity before any aggregation."""
    scores = read_long(checked(job.phase, "p5_reads.tsv", job.phase_done))
    full = validate_scores(scores, job.phase_meta)
    frames = read_long(checked(job.phase, "p1_frames.tsv", job.phase_done))
    if job.smoke:
        frames = frames[frames[ID].isin(job.frame_panel.index)]
    validate_frames(frames, job.frame_panel, scores)
    frames = frames[frames.model.isin(TAGS)]
    regions = aligned(job.frame_panel, frames)
    if "p3" in job.stages:
        publish(
            job.out,
            "p3",
            regions,
            ["model"],
            [
                "supported",
                "comparable",
                "platform_fraction",
                "inside_samples",
                "outside_samples",
                "inside_gate",
                "outside_gate",
                "gate_contrast",
                "inside_nt",
                "outside_nt",
                "inside_mass_fraction",
                "gate_mean",
            ],
        )
    if "p4" in job.stages:
        extreme(job, full, scores, frames, regions)
    if "p5" in job.stages:
        data = phase_inputs(
            regions, scores, job.trace[job.trace.step.eq(job.meta["steps"])]
        )
        parity(job.out, data)

"""Outcome-independent validation pairing and read-weighted transition curves."""

import numpy as np
import pandas as pd
from cohort import NT, check
from curves import summarize
from duration_tables import MODELS
from measures import save_table
from window_metrics import ID

LOW, HIGH, STEP = 200, 500, 10
PAIR_FIELDS = [
    "valid_frames",
    "raw_ms",
    "s_local",
    "duration_nt",
    "gate_mean",
    "gate_fraction_of_template",
    "predicted_nt",
    "gap_nt",
    "zero",
    "failure",
]
CURVE = [
    "raw_ms",
    "duration_nt",
    "s_local",
    "gate_mean",
    "gate_fraction_of_template",
    "gap_nt",
    "close_1nt",
    "close_frame",
    "nominal_gain_nt",
    "zero",
    "failure",
]


def frame_pairs(full):
    """Pair opposite ends within nominal length and a fixed frame or nt bin."""
    data = full[full[NT].gt(0) & full.valid_frames.between(LOW, HIGH)].sort_index()
    result = []
    for mode, bucket, order, minimum in (
        ("same_frames", data.valid_frames, "candidate_equivalent_nt", 10),
        ("same_equivalent", data.candidate_equivalent_nt.round(), "valid_frames", 20),
    ):
        for _, group in data.groupby([NT, "sample_rate_hz", bucket]):
            if len(group) < 2:
                continue
            values = group[order].sort_values(kind="stable")
            for i in range(len(values) // 2):
                if values.iloc[-i - 1] - values.iloc[i] < minimum:
                    break
                result.append((mode, values.index[i], values.index[-i - 1]))
    return pd.DataFrame(result, columns=["match", "left_id", "right_id"])


def zero_pairs(full):
    """Use each control once within exact sample count and acquisition rate."""
    data = full.sort_index()
    result = []
    for _, group in data.groupby(["sample_rate_hz", "samples"]):
        pool = group.loc[group[NT].gt(0), "s_local"]
        for uid, speed in group.loc[group[NT].eq(0), "s_local"].items():
            if pool.empty:
                break
            other = (pool - speed).abs().idxmin()
            result.append(("zero_positive", uid, other))
            pool = pool.drop(other)
    return pd.DataFrame(result, columns=["match", "left_id", "right_id"])


def compare(rows, pairs):
    """Report right minus left, with common IDs across models and separate status."""
    check(len(pairs) > 0, "no eligible duration pairs")
    for _, group in pairs.groupby("match"):
        check(
            pd.concat([group.left_id, group.right_id]).is_unique, "reused pair member"
        )
    fields = [NT, "samples", "status", "quality_tier", "has_platform", *PAIR_FIELDS]
    parts = []
    for model in MODELS:
        arm = rows[rows.model.eq(model)].set_index(ID)
        df = pairs.assign(model=model).copy()
        for side in ("left", "right"):
            selected = arm.loc[df[side + "_id"], fields].reset_index(drop=True)
            df = df.join(selected.add_prefix(side + "_"))
        for key in PAIR_FIELDS:
            df["delta_" + key] = df["right_" + key].astype(float) - df[
                "left_" + key
            ].astype(float)
        df["abs_speed_gap"] = df.delta_s_local.abs()
        df["abs_duration_gap"] = df.delta_duration_nt.abs()
        df["abs_gate_gap"] = df.delta_gate_mean.abs()
        df["both_status_agree"] = df.left_zero & df.right_status.eq("poly_present")
        df["gate_higher"] = df.delta_gate_mean.gt(0.001)
        df["gate_tied"] = df.abs_gate_gap.le(0.001)
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def measurements(scores, full):
    """Use the actual per-read sample rate; preserve zero and failure categories."""
    rows = scores.join(
        full[["samples", "sample_rate_hz"]], on=ID, validate="many_to_one"
    )
    expected = np.where(rows.model.eq("c2"), rows.valid_frames, rows.valid_frames // 2)
    err = (rows.predicted_nt - rows[NT]).abs()
    gap = (rows.predicted_nt - rows.template_nt).abs()
    return rows.assign(
        raw_ms=1000 * rows.samples / rows.sample_rate_hz,
        gate_fraction_of_template=rows.gate_frames
        / np.where(expected > 0, expected, np.nan),
        gap_nt=gap,
        close_1nt=gap.le(1),
        close_frame=(rows.gate_frames - expected).abs().le(1),
        nominal_gain_nt=((rows.template_nt - rows[NT]).abs() - err).mask(rows.failure),
    )


def audits(job):
    """Summarize observed curves and pairs separately from synthetic edits."""
    rows = measurements(job.scores, job.full)
    metrics = ["delta_" + k for k in PAIR_FIELDS] + [
        "abs_speed_gap",
        "abs_duration_gap",
        "abs_gate_gap",
        "gate_higher",
        "gate_tied",
    ]
    if "p0" in job.stages:
        pos = rows[rows[NT].gt(0)].copy()
        bins = pos.valid_frames
        pos["frame_bin_start"] = np.where(
            bins < LOW, -1, np.where(bins > HIGH, HIGH + 1, bins // STEP * STEP)
        )
        save_table(pos, job.out / "p0_reads.tsv")
        for label, keys in (
            ("summary", ["frame_bin_start"]),
            ("by_length", ["frame_bin_start", NT]),
            ("by_tier", ["frame_bin_start", "quality_tier"]),
        ):
            save_table(
                summarize(pos, ["model", *keys], CURVE), job.out / f"p0_{label}.tsv"
            )
        df = compare(rows, job.frame_pairs).drop(columns="both_status_agree")
        save_table(df, job.out / "p0_pairs.tsv")
        save_table(
            summarize(df, ["model", "match"], metrics), job.out / "p0_pair_summary.tsv"
        )
    if "p5" in job.stages:
        df = compare(rows, job.zero_pairs)
        check(
            df.left_samples.eq(df.right_samples).all() and df.delta_raw_ms.eq(0).all(),
            "unequal duration",
        )
        metrics += [
            "left_zero",
            "right_zero",
            "both_status_agree",
            "left_gate_mean",
            "right_gate_mean",
            "left_predicted_nt",
            "right_predicted_nt",
        ]
        save_table(df, job.out / "p5_pairs.tsv")
        save_table(summarize(df, ["model"], metrics), job.out / "p5_summary.tsv")
        save_table(
            summarize(
                df.assign(speed_gap_le_1=df.abs_speed_gap.le(1)),
                ["model", "speed_gap_le_1"],
                metrics,
            ),
            job.out / "p5_by_speed.tsv",
        )
        save_table(
            summarize(df, ["model", "right_" + NT], metrics),
            job.out / "p5_by_length.tsv",
        )
        matched = set(df.left_id) | set(df.right_id)
        rows = rows.assign(matched=rows.read_id.isin(matched))
        save_table(rows, job.out / "p5_reads.tsv")
        save_table(
            summarize(rows, ["model", "group", "matched"], CURVE),
            job.out / "p5_support.tsv",
        )

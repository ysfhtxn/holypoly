"""Paired, CPU-only training-cap comparison on previously scored validation reads."""

import numpy as np
import pandas as pd
from cohort import CLASSES, LABEL, NT, check, read_json, table
from curves import frame_ms, summarize
from measures import save_table
from probe import checked
from quick import FIELDS

from holypoly.training.v5b_sampling import fingerprint


def verify_training(src, receipt, plan):
    """Require matching initial states and capped draws in both supervision streams."""
    comparisons = []
    for arm, limit in (("original", 150), ("holdout100", 100)):
        prefix = f"training/{arm}/"
        summary = read_json(checked(src, prefix + "complete.json", receipt))
        schedule = read_json(checked(src, prefix + "schedule.json", receipt))
        check(
            summary["frozen_verified"]
            and summary["global_step"] == plan["global_step"]
            and summary["checkpoint_sha256"] == receipt["sha256"][prefix + "final.pt"]
            and schedule["variant"] == arm
            and schedule["max_training_nt"] == limit
            and schedule["validation"]["length_validation"] == plan["order"]
            and schedule["draws"],
            "training origin mismatch",
        )
        draws = []
        for epoch in schedule["draws"]:
            for key in ("length", "sequence"):
                stream = epoch[key]
                counts = stream["counts"]
                check(
                    max(map(int, counts)) == limit
                    and sum(counts.values()) == stream["n"],
                    "unexpected training lengths or draw count",
                )
                draws.append(stream["n"])
        comparisons.append(
            (
                summary["initial_parameters_sha256"],
                draws,
                {
                    k: schedule[k]
                    for k in (
                        "inputs",
                        "head_rates",
                        "sampling",
                        "variable_weight",
                        "alpha_trainable",
                        "validation",
                    )
                },
            )
        )
    check(comparisons[0] == comparisons[1], "comparison training budgets differ")


def align(src, receipt, plan, prior):
    """Pair IDs and coordinates and count the full Gate mass of the last frame."""
    verify_training(src, receipt, plan)
    a, b = [
        table(checked(src, f"training/{name}/reads.tsv", receipt))
        for name in ("original", "holdout100")
    ]
    check(
        a.index.equals(prior.index)
        and fingerprint(a.index) == plan["order"]
        and a[FIELDS].equals(b[FIELDS])
        and a.model.eq("original").all()
        and b.model.eq("holdout100").all()
        and a.label_source.eq(LABEL).all()
        and a[NT].equals(prior[NT])
        and a.shared_status.equals(prior.shared_status)
        and np.allclose(a.gate_sum, prior.gate_sum, atol=0.001, rtol=0)
        and np.allclose(a.predicted_nt, prior.prediction_nt, atol=0.01, rtol=0),
        "original and holdout validation mismatch",
    )
    data = prior[
        [
            NT,
            "label_source",
            "duration_ms",
            "duration_band",
            "speed_band",
            "s_local",
            "right_edge_unknown",
            "valid_frames",
        ]
    ].copy()
    scale = frame_ms(plan)
    stride = plan["model_config"]["poly_stride"]
    samples = a.chunk_end_sample - a.chunk_start_sample
    check(
        np.array_equal(data.valid_frames, (samples + stride - 1) // stride)
        and np.allclose(data.duration_ms, samples * scale / stride)
        and np.allclose(data.s_local, a.s_local),
        "duration, speed or mask drift",
    )
    for arm, df in (("original", a), ("holdout", b)):
        check(
            df.shared_status.isin(CLASSES).all()
            and np.isfinite(df.predicted_nt).all()
            and df.gate_sum.between(0, df.valid_frames + 1e-4).all(),
            "bad archived outputs",
        )
        data[arm + "_ms"] = df.gate_sum * scale
        data[arm + "_gate"] = df.gate_sum / df.valid_frames
        data[arm + "_nt"] = df.predicted_nt
        data[arm + "_status"] = df.shared_status
        data[arm + "_zero"] = df.shared_status.eq("zero_nt")
        data[arm + "_failure"] = df.shared_status.eq("failure")
    data["held_out"] = data[NT].gt(100)
    data["delta_ms"] = data.holdout_ms - data.original_ms
    data["delta_nt"] = data.holdout_nt - data.original_nt
    data["status_changed"] = data.holdout_status != data.original_status
    return data


def slope(x, y):
    """Return a descriptive within-stratum ms/ms slope with an intercept."""
    if len(x) < 3 or x.nunique() < 2:
        return np.nan
    centered = x - x.mean()
    return np.dot(centered, y - y.mean()) / np.dot(centered, centered)


def compare(data, out):
    """Report paired duration curves and tails without assuming a plateau value."""
    save_table(data.reset_index(), out / "p5_reads.tsv")
    fields = [
        "duration_ms",
        "s_local",
        "original_ms",
        "holdout_ms",
        "delta_ms",
        "original_gate",
        "holdout_gate",
        "original_nt",
        "holdout_nt",
        "delta_nt",
        "status_changed",
        "original_zero",
        "holdout_zero",
        "original_failure",
        "holdout_failure",
    ]
    for name, keys in [
        ("summary", [NT, "duration_band"]),
        ("speed", [NT, "duration_band", "speed_band"]),
    ]:
        result = summarize(data, keys, fields)
        med = (
            data.groupby(keys)[["original_ms", "holdout_ms", "delta_ms"]]
            .median()
            .add_prefix("median_")
        )
        save_table(result.join(med, on=keys), out / f"p5_{name}.tsv")
    records = []
    for nt, part in data.groupby(NT):
        for threshold in (300, 350, 400, 450, 500, 600):
            group = part[part.duration_ms > threshold]
            if group.empty:
                continue
            ref = group.original_ms.mean()
            records.append(
                dict(
                    nominal_length_nt=nt,
                    above_ms=threshold,
                    n=len(group),
                    mean_duration_ms=group.duration_ms.mean(),
                    original_ms=ref,
                    holdout_ms=group.holdout_ms.mean(),
                    delta_ms=group.delta_ms.mean(),
                    median_delta_ms=group.delta_ms.median(),
                    mean_ratio=group.holdout_ms.mean() / ref if ref > 0 else np.nan,
                    original_slope=slope(group.duration_ms, group.original_ms),
                    holdout_slope=slope(group.duration_ms, group.holdout_ms),
                    fraction_shorter=group.delta_ms.lt(0).mean(),
                )
            )
    tail = pd.DataFrame(records)
    check(not tail.empty, "no long reads")
    save_table(tail, out / "p5_tail.tsv")
    print("P5", tail[tail[NT] == 150].round(3).to_string(index=False))

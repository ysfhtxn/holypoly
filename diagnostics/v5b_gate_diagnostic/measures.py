"""Frame reductions, exact integral replay and paired validation diagnostics."""

import numpy as np
import pandas as pd
from cohort import CLASSES, FILE, FLAGS, NT, check

PREDICTION_ATOL_NT = 0.01


def check_prediction(saved, current, nominal, threshold):
    """Check independent forwards for sub-base drift and exact group membership."""
    diff = np.abs(saved - current)
    check(
        np.all(diff <= PREDICTION_ATOL_NT),
        f"validation prediction drift up to {diff.max()} nt",
    )
    check(
        np.array_equal(saved <= threshold, current <= threshold)
        and np.array_equal(saved < nominal - threshold, current < nominal - threshold)
        and np.array_equal(saved > nominal + threshold, current > nominal + threshold),
        "validation threshold group changed",
    )


def reference_frames(path, index, df, alpha):
    """Slice the ragged E15 float32 archive in validation order without inference."""
    with np.load(path, allow_pickle=False) as old:
        offsets = old["offsets"]
        check(
            offsets[0] == 0
            and offsets[-1] == len(old["gate"]) == len(old["rate"])
            and np.all(np.diff(offsets) > 0)
            and np.array_equal(np.diff(offsets)[index], df.valid_frames),
            "invalid archived offsets",
        )
        parts = [slice(offsets[i], offsets[i + 1]) for i in index]
        result = {}
        for k in ("gate", "rate"):
            values = old[k]
            result[k] = np.concatenate([values[s] for s in parts])
    check(alpha > 0, "nonpositive alpha")
    return dict(
        result,
        offsets=np.r_[0, df.valid_frames.to_numpy().cumsum()],
        read_id=df.index.to_numpy(dtype=str),
        estimate=df.E15.to_numpy(),
    )


def measure(df, tag, arrays, head, alpha, threshold, edge):
    """Compute per-read quantities using valid frames only, all lengths in nt."""
    stride = head["poly_stride"]
    beta = head["rate_beta"]
    check(
        0 < beta < 1 and alpha > 0 and not head["use_exit_bias"], "unsupported integral"
    )
    gate, rate = arrays["gate"].astype(float), arrays["rate"].astype(float)
    offsets = arrays["offsets"]
    n = np.diff(offsets)
    duration = df.chunk_end_sample - df.chunk_start_sample
    check(
        np.array_equal(df.index, arrays["read_id"])
        and offsets[0] == 0
        and offsets[-1] == len(gate) == len(rate)
        and np.array_equal(n, df.valid_frames)
        and np.array_equal(n, (duration + stride - 1) // stride)
        and np.all(n > 0),
        f"invalid frame geometry {tag}",
    )
    delta = (rate / alpha - 1) / beta
    check(
        np.all((gate >= 0) & (gate <= 1)) and np.all(np.abs(delta) < 1.00001),
        f"invalid gate or rate {tag}",
    )

    def reduce(values):
        """Accumulate ragged segments in double precision, one result per read."""
        return np.add.reduceat(values, offsets[:-1], dtype=np.float64)

    def mean(values):
        """Arithmetic mean over this read's valid frames."""
        return reduce(values) / n

    scale = stride / np.clip(
        df.s_local.to_numpy(np.float32).astype(float), *head["s_local_clamp"]
    )
    base = df[
        [
            NT,
            FILE,
            "split",
            "label_source",
            "label_status",
            "s_local",
            "valid_frames",
            "chunk_start_sample",
            "chunk_end_sample",
            "matching_spans",
            *FLAGS,
        ]
    ].copy()
    base["model"] = tag
    base["predicted_nt"] = arrays["estimate"]
    base["saved_nt"] = df[tag]
    base["prediction_delta_nt"] = base.predicted_nt - base.saved_nt
    check_prediction(base.saved_nt, base.predicted_nt, base[NT], threshold)
    base["shared_status"] = df[tag + "_status"]
    base["alpha"] = alpha
    base["nt_per_unit"] = scale
    base["gate_mean"] = mean(gate)
    base["gate_sd"] = np.sqrt(np.maximum(0, mean(gate**2) - mean(gate) ** 2))
    base["gate_low"] = mean(gate <= edge)
    base["gate_high"] = mean(gate >= 1 - edge)
    base["gate_middle"] = mean((gate > edge) & (gate < 1 - edge))
    base["rate_mean"] = mean(rate)
    base["rate_high"] = mean(delta >= 1 - edge)
    base["rate_low"] = mean(delta <= edge - 1)
    base["D_nt"] = scale * alpha * n
    base["G_nt"] = scale * alpha * reduce(gate - 1)
    base["R_nt"] = scale * reduce(gate * (rate - alpha))
    total = base.D_nt + base.G_nt + base.R_nt
    check(
        np.allclose(total, scale * reduce(gate * rate), rtol=1e-9, atol=1e-8)
        and np.allclose(total, base.predicted_nt, rtol=1e-5, atol=1e-3),
        f"length replay error {tag}",
    )
    base["replay_error_nt"] = total - base.predicted_nt
    base["bias_nt"] = base.predicted_nt - base[NT]
    base["abs_nt"] = base.bias_nt.abs()
    base["within_threshold"] = base.abs_nt.le(threshold)
    base["under_threshold"] = base.bias_nt.lt(-threshold)
    base["low_length"] = base.predicted_nt.le(threshold)
    base["status_wrong"] = base.shared_status.ne(base.label_status)
    base["status_failure"] = base.shared_status.eq("failure")
    if tag != "E15":
        loc, length = arrays["location_logits"], arrays["length_logits"]
        check(
            loc.shape == length.shape == (len(df), 3)
            and np.isfinite(loc).all()
            and np.isfinite(length).all(),
            "bad status logits",
        )
        for prefix, values in [("location", loc), ("length", length)]:
            base[prefix + "_status"] = np.asarray(CLASSES)[values.argmax(axis=1)]
            for i, state in enumerate(CLASSES):
                base[f"{prefix}_logit_{state}"] = values[:, i]
        scores = (loc.astype(float) + length) / 2
        probs = np.exp(scores - scores.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        check(
            np.array_equal(
                np.asarray(CLASSES)[scores.argmax(axis=1)], base.shared_status
            ),
            "status replay mismatch",
        )
        for i, state in enumerate(CLASSES):
            base["prob_" + state] = probs[:, i]
        base["heads_disagree"] = base.location_status.ne(base.length_status)
    return base


def aggregate(frame, keys, values):
    """Return one row per observed stratum, weighting reads equally."""
    rows = frame.groupby(keys, dropna=False, sort=True)
    return rows[values].mean().join(rows.size().rename("n")).reset_index()


def save_table(frame, path):
    """Create a new TSV with explicit missing values for unsupported measurements."""
    frame.to_csv(path, index=False, sep="\t", mode="x", na_rep="NA")


def outputs(out, df, masks, review, frames):
    """Summarize saturation, contributions, transitions, status and quality risks."""
    all_rows = pd.concat(frames.values()).reset_index()
    keys = ["model", NT]
    gate = [
        "gate_mean",
        "gate_sd",
        "gate_low",
        "gate_middle",
        "gate_high",
        "rate_mean",
        "rate_low",
        "rate_high",
    ]
    length = [
        "D_nt",
        "G_nt",
        "R_nt",
        "predicted_nt",
        "bias_nt",
        "abs_nt",
        "within_threshold",
        "under_threshold",
        "low_length",
    ]
    save_table(all_rows, out / "01_frames/reads.tsv")
    save_table(aggregate(all_rows, keys, gate), out / "02_saturation/by_length.tsv")
    save_table(
        aggregate(all_rows, keys, length), out / "03_decomposition/by_length.tsv"
    )
    paired = df[[NT, FILE, "s_local"]].join(masks)
    for tag, data in frames.items():
        for k in ["predicted_nt", "gate_mean", "D_nt", "G_nt", "R_nt", "shared_status"]:
            paired[f"{tag}_{k}"] = data[k]
    for field in ["predicted_nt", "gate_mean", "D_nt", "G_nt", "R_nt"]:
        paired["C3_minus_C2_" + field] = frames["C3"][field] - frames["C2"][field]
    save_table(paired.reset_index(), out / "04_read_comparison/paired.tsv")
    save_table(review.join(paired).reset_index(), out / "04_read_comparison/pages.tsv")
    compare = [paired.loc[masks[k]].assign(group=k) for k in masks]
    save_table(
        aggregate(
            pd.concat(compare),
            ["group", NT],
            [v for v in paired.columns if v.startswith("C3_minus_C2_")],
        ),
        out / "04_read_comparison/changes.tsv",
    )
    status = aggregate(
        all_rows,
        keys + ["shared_status", "low_length"],
        [
            "gate_mean",
            "predicted_nt",
            "status_wrong",
            "heads_disagree",
            "prob_poly_present",
            "prob_zero_nt",
            "prob_failure",
        ],
    )
    check(status.n.sum() == len(all_rows), "incomplete status table")
    save_table(status, out / "05_status_conflict/counts.tsv")
    live = all_rows[all_rows.model != "E15"]
    save_table(
        aggregate(
            live,
            keys + ["location_status", "length_status"],
            ["gate_mean", "predicted_nt", "heads_disagree", "prob_poly_present"],
        ),
        out / "05_status_conflict/heads.tsv",
    )
    risks = []
    for flag in FLAGS:
        subset = all_rows.assign(
            value=all_rows[flag].astype("string").fillna("unknown")
        )
        summary = aggregate(subset, keys + ["value"], gate + length + ["status_wrong"])
        check(summary.n.sum() == len(all_rows), f"missing {flag} strata")
        risks.append(summary.assign(feature=flag))
    save_table(pd.concat(risks), out / "06_quality_association/by_flag.tsv")
    return paired

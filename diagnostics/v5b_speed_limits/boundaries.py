"""Paired boundary and context contrasts from completed frozen forwards."""

import numpy as np
import pandas as pd
from cohort import CLASSES, NT, check
from measures import save_table


def aligned(obs, panel, plan, stage):
    """Check the exact same unmodified read and require complete matched inputs."""
    check(
        obs.stage.eq(stage).all()
        and set(obs.read_id) == set(panel.index)
        and obs.reason.fillna("").eq("").all(),
        f"{stage} requires a complete panel with all perturbations supported",
    )
    src = panel.loc[obs.read_id].reset_index(drop=True)
    check(
        np.array_equal(obs[NT], src[NT])
        and np.array_equal(obs.original_status, src.shared_status)
        and obs.shared_status.isin(CLASSES).all()
        and np.allclose(obs.original_nt, src.prediction_nt, rtol=0, atol=0.01)
        and np.allclose(
            obs.delta_nt, obs.prediction_nt - obs.original_nt, rtol=0, atol=0.0001
        )
        and obs.gate.between(0, 1).all()
        and np.allclose(obs.gate - obs.gate_change, src.gate_mean, rtol=0, atol=1e-5),
        "panel replay, label or Gate drift",
    )
    n = src.chunk_end_sample - src.chunk_start_sample
    if stage == "p2":
        hz = plan["settings"]["calibration"]["sample_rate_hz"]
        check(
            np.array_equal(obs.shift_samples, np.rint(obs.shift_ms * hz / 1000)),
            "wrong shift units",
        )
        n = n - obs.shift_samples
    else:
        n = n + obs.prefix_samples.where(obs.kind.eq("history_full"), 0)
    check(
        (n > 0).all() and np.array_equal(n, obs.valid_samples), "invalid valid length"
    )
    return src


def summarize(df, keys, metrics, out, stage):
    """Preserve signed and absolute effects by construct and for the pooled panel."""
    check(
        not df.duplicated(["read_id", *keys]).any()
        and np.isfinite(df[metrics]).all().all(),
        "invalid paired contrast",
    )
    save_table(df, out / f"{stage}_reads.tsv")
    results = []
    for pooled in (True, False):
        part = df.assign(**{NT: "all"}) if pooled else df
        groups = part.groupby([NT, *keys])
        stats = groups[metrics].mean().join(groups.size().rename("n"))
        stats = stats.join(
            groups.abs_delta_nt.quantile(0.95).rename("p95_abs_delta_nt")
        )
        results.append(stats.reset_index())
    result = pd.concat(results, ignore_index=True)
    save_table(result, out / f"{stage}_summary.tsv")
    print(stage, result[result[NT] == "all"].round(4).to_string(index=False))


def boundary(obs, panel, plan, shifts, out):
    """Split delta into duration, Gate and residual Rate at fixed alpha."""
    df = obs.reset_index(drop=True).copy()
    src = aligned(df, panel, plan, "p2")
    check(
        set(df.shift_ms) == set(shifts) and len(df) == len(shifts) * len(panel),
        "missing shift",
    )
    stride = plan["model_config"]["poly_stride"]
    df["frames"] = (df.valid_samples + stride - 1) // stride
    unit = stride / src.s_used
    dt = df.frames * unit
    old = src.duration_nt
    g0 = df.gate - df.gate_change
    alpha = src.alpha
    df["duration_delta_nt"] = alpha * (dt - old)
    df["gate_delta_nt"] = alpha * (dt * (df.gate - 1) - old * (g0 - 1))
    before = df.original_nt - alpha * old * g0
    after = df.prediction_nt - alpha * dt * df.gate
    df["rate_delta_nt"] = after - before
    df["effective_rate_before"] = df.original_nt / (old * g0).where(g0 > 0)
    df["effective_rate_after"] = df.prediction_nt / (dt * df.gate).where(df.gate > 0)
    df["s_used"] = src.s_used
    effects = ["duration_delta_nt", "gate_delta_nt", "rate_delta_nt"]
    check(
        np.allclose(df[effects].sum(axis=1), df.delta_nt, rtol=0, atol=1e-4)
        and np.allclose(before, src.rate_correction_nt, rtol=0, atol=0.01)
        and (df.prediction_nt <= dt * df.gate * src.rate_max + 0.01).all(),
        "boundary integral mismatch",
    )
    for key in effects:
        df["abs_" + key] = df[key].abs()
    summarize(
        df,
        ["shift_ms"],
        [
            "delta_nt",
            "abs_delta_nt",
            "gt10",
            "status_changed",
            *effects,
            *["abs_" + k for k in effects],
        ],
        out,
        "p3",
    )


def context(obs, panel, plan, widths, out):
    """Subtract matched controls at fixed width, position and head support in turn."""
    df = obs.reset_index(drop=True)
    aligned(df, panel, plan, "p5")
    check(
        not df.duplicated(["read_id", "width_samples", "kind", "prefix_samples"]).any()
        and set(df.width_samples) == set(widths),
        "invalid context grid",
    )
    ref = widths[0]

    def cell(width, kind, prefix):
        """Return a full arm in panel order, never an intersection of supported IDs."""
        part = df[
            (df.width_samples == width)
            & (df.kind == kind)
            & (df.prefix_samples == prefix)
        ]
        check(set(part.read_id) == set(panel.index), f"missing {kind} at width {width}")
        return part.set_index("read_id").loc[panel.index]

    def contrast(width, prefix, kind, left, right):
        """Positive values mean the second intervention increased the regression."""
        change = right.prediction_nt - left.prediction_nt
        return pd.DataFrame(
            {
                NT: panel[NT],
                "width_samples": width,
                "prefix_samples": prefix,
                "contrast": kind,
                "before_nt": left.prediction_nt,
                "after_nt": right.prediction_nt,
                "delta_nt": change,
                "abs_delta_nt": change.abs(),
                "gt10": (change.abs() > 10).astype(int),
                "status_before": left.shared_status,
                "status_after": right.shared_status,
                "status_changed": left.shared_status.ne(right.shared_status).astype(
                    int
                ),
                "zero_after": right.shared_status.eq("zero_nt").astype(int),
                "failure_after": right.shared_status.eq("failure").astype(int),
            }
        ).reset_index()

    native = cell(ref, "padding", 0)
    pieces = []
    common = df[
        (df.width_samples == ref) & (df.kind == "zero_crop")
    ].prefix_samples.unique()
    check(len(common) == 1, "ambiguous common prefix")
    for width in widths:
        pad = cell(width, "padding", 0)
        same = cell(width, "zero_crop", common[0])
        pieces.append(contrast(width, common[0], "common_zero_shift", pad, same))
        if width == ref:
            continue
        prefix = width - ref
        zero = cell(width, "zero_crop", prefix)
        real = cell(width, "history_crop", prefix)
        full = cell(width, "history_full", prefix)
        path = [native, pad, zero, real, full]
        labels = [
            "suffix_padding",
            "position_with_zero",
            "encoder_content",
            "head_support",
        ]
        steps = [
            contrast(width, 0 if i == 0 else prefix, label, path[i], path[i + 1])
            for i, label in enumerate(labels)
        ]
        total = contrast(width, prefix, "total", native, full)
        check(
            np.allclose(
                sum(step.delta_nt for step in steps), total.delta_nt, rtol=0, atol=1e-6
            ),
            "context changes do not add up",
        )
        pieces.extend([*steps, total])
    summarize(
        pd.concat(pieces, ignore_index=True),
        ["width_samples", "prefix_samples", "contrast"],
        [
            "delta_nt",
            "abs_delta_nt",
            "gt10",
            "status_changed",
            "zero_after",
            "failure_after",
        ],
        out,
        "p4",
    )

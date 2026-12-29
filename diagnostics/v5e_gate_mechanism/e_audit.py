"""Archive-only V5-E diagnostics. All comparisons use nominal weak labels."""

import numpy as np
import pandas as pd
from cohort import FILE, NT, check
from phase_metrics import means
from timing import METHODS

CONTEXT = [
    "quality_tier",
    "speed_reliability",
    "label_source",
    "label_status",
    "shared_status",
    "failure_reason",
    FILE,
    NT,
    "focus",
]
BASE = CONTEXT + [
    "model",
    "valid_frames",
    "s_local",
    "gate_sum",
    "alpha",
    "predicted_nt",
]
RISK = [
    "head_fallback",
    "head_windows",
    "nearest_gap_samples",
    "selected_after_head",
    "right_edge_unknown",
    "uncertain_boundary",
    "internal_interruption",
    "cross_head_platform",
    "move_anomaly",
    "speed_log_sd",
    "platform_coverage",
    "platform_gap_ms",
    "has_platform",
    "raw_duration_ms",
    "sample_rate_hz",
    "endpoint",
    "raw_signal_length",
    "left_platform_delay_ms",
    "right_platform_gap_ms",
]


def slopes(frame):
    """Estimate local Gate frames per input frame, within nominal strata only."""
    rows = []
    for (model, nt, lo), group in frame.groupby(["model", NT, "window_start_frame"]):
        x = group.valid_frames.to_numpy(dtype=float, copy=True)
        y = group.gate_sum.to_numpy()
        x -= x.mean()
        ok = len(group) >= 30 and group.valid_frames.nunique() >= 5
        rows.append(
            dict(
                model=model,
                nominal_length_nt=nt,
                window_start_frame=lo,
                n=len(group),
                min_frame=group.valid_frames.min(),
                max_frame=group.valid_frames.max(),
                supported=ok,
                gate_slope=np.dot(x, y - y.mean()) / np.dot(x, x) if ok else np.nan,
            )
        )
    return pd.DataFrame(rows)


def curves(job):
    """Use all original validation outputs, including failures and zero calls."""
    data = pd.concat(
        [
            ref[BASE].join(job.evidence[["raw_duration_ms"]], validate="one_to_one")
            for ref in job.refs.values()
        ]
    ).reset_index()
    n = data.valid_frames
    data["gate_fraction"] = data.gate_sum / n
    data["effective_alpha"] = data.alpha * data.gate_fraction
    data["closed_frames"] = n - data.gate_sum
    data["frame_bin"] = n // 25 * 25
    data["ms_bin"] = np.floor(data.raw_duration_ms / 30).astype(int) * 30
    data["window_start_frame"] = np.minimum(n // 100 * 100, 500)
    data["failure"] = data.shared_status.eq("failure")
    data["zero"] = data.shared_status.eq("zero_nt")
    data["half_match"] = (data.gate_sum - n // 2).abs().le(0.001)
    fields = [
        "raw_duration_ms",
        "valid_frames",
        "gate_sum",
        "gate_fraction",
        "closed_frames",
        "alpha",
        "effective_alpha",
        "predicted_nt",
        "half_match",
        "zero",
        "failure",
    ]
    return dict(
        p1_reads=data,
        p1_summary=means(data, ["model", NT, "frame_bin"], fields),
        p1_by_ms=means(data, ["model", NT, "ms_bin"], fields),
        p1_by_focus=means(data, ["model", NT, "focus"], fields),
        p1_by_quality=means(data, ["model", NT, "quality_tier"], fields),
        p1_slopes=slopes(data),
    )


def summarize_timing(data, keys):
    """Count tolerance transitions and ceiling changes against the same D4 baseline."""
    return (
        data.groupby(keys, dropna=False)
        .agg(
            n=("read_id", "size"),
            failure=("failure", "sum"),
            zero=("zero", "sum"),
            fallback=("fallback", "sum"),
            usable=("usable", "sum"),
            below_ceiling_band=("limited", "sum"),
            still_limited=("still_limited", "sum"),
            new_limited=("new_limited", "sum"),
            released=("released", "sum"),
            within10=("within10", "sum"),
            gained10=("gained10", "sum"),
            lost10=("lost10", "sum"),
            median_s=("s_used", "median"),
            median_ms=("raw_duration_ms", "median"),
            median_nt=("estimate_nt", "median"),
            median_open_nt=("open_nt", "median"),
            median_extra_ms=("missing_ms", "median"),
            median_coverage=("platform_coverage", "median"),
            right_edge_unknown_n=("right_edge_unknown", "sum"),
            at_read_end=("at_read_end", "sum"),
            uncertain_boundary_n=("uncertain_boundary", "sum"),
            move_anomaly=("move_anomaly", "sum"),
            internal_interruption=("internal_interruption", "sum"),
        )
        .reset_index()
    )


def timing_audit(job):
    """Freeze D4 Gate and alpha. Vary only the samples per nt in the denominator."""
    ref = job.refs["d4"]
    ref = ref.loc[ref[NT].eq(150)]
    data = ref[BASE + ["chunk_start_sample", "chunk_end_sample"]].join(
        job.evidence[RISK + ["s_" + key for key in METHODS]], validate="one_to_one"
    )
    data["at_read_end"] = data.chunk_end_sample.eq(data.raw_signal_length)
    data["failure"] = data.shared_status.eq("failure")
    data["zero"] = data.shared_status.eq("zero_nt")
    data["cohort"] = np.where(data.focus, "prior_short", "other_150")
    stride = job.head["poly_stride"]
    bounds = job.head["s_local_clamp"]
    lower = data[NT] - 10
    data["native_open_nt"] = (
        data.valid_frames * stride * data.alpha / data.s_local.clip(*bounds)
    )
    data["native_limited"] = data.native_open_nt.lt(lower)
    data["native_within10"] = ~data.failure & (data.predicted_nt - data[NT]).abs().le(
        10
    )
    data["max_s_for_lower_open"] = data.valid_frames * stride * data.alpha / lower
    data["max_s_for_lower_fixed"] = data.gate_sum * stride * data.alpha / lower
    rows = []
    for method in METHODS:
        speed = data.s_local if method == "reliability" else data["s_" + method]
        check(
            np.isfinite(speed).all() and speed.gt(0).all(), "invalid speed alternative"
        )
        used = speed.clip(*bounds)
        fallback = data.head_fallback & (method in ("nearest2", "head_median"))
        estimate = data.gate_sum * stride * data.alpha / used
        ceiling = data.valid_frames * stride * data.alpha / used
        limited = ceiling < lower
        hit = ~data.failure & (estimate - data[NT]).abs().le(10)
        if method == "reliability":
            check(
                np.allclose(estimate, data.predicted_nt, rtol=0, atol=0.01),
                "D4 timing drift",
            )
            estimate = data.predicted_nt
            hit = data.native_within10
        rows.append(
            data.assign(
                method=method,
                s_used=used,
                clamped=used.ne(speed),
                fallback=fallback,
                usable=~fallback & ~data.failure,
                estimate_nt=estimate,
                open_nt=ceiling,
                limited=limited,
                missing_ms=(
                    lower * used / data.alpha - data.valid_frames * stride
                ).clip(lower=0)
                * 1000
                / data.sample_rate_hz,
                within10=hit,
                gained10=hit & ~data.native_within10,
                lost10=~hit & data.native_within10,
                still_limited=limited & data.native_limited,
                new_limited=limited & ~data.native_limited,
                released=~limited & data.native_limited,
            )
        )
    frame = pd.concat(rows).reset_index()
    check(
        len(frame) == len(data) * len(METHODS)
        and not frame.duplicated(["read_id", "method"]).any(),
        "incomplete timing alternatives",
    )
    # Keep unavailable head-only timings out of the cross-method evidence count.
    usable = frame[frame.usable].groupby("read_id")
    counts = usable.agg(
        usable_methods=("method", "size"),
        limited_methods=("limited", "sum"),
        hits=("within10", "sum"),
        min_open_nt=("open_nt", "min"),
        max_open_nt=("open_nt", "max"),
    )
    audit = data.join(counts)
    audit["all_usable_limited"] = audit.usable_methods.gt(0) & audit.usable_methods.eq(
        audit.limited_methods
    )
    audit["varies_with_speed"] = audit.limited_methods.gt(0) & audit.limited_methods.lt(
        audit.usable_methods
    )
    keys = ["cohort", "method"]
    return dict(
        p5_reads=frame,
        p5_summary=summarize_timing(frame, keys),
        p5_by_quality=summarize_timing(frame, keys + ["quality_tier"]),
        p5_by_boundary=summarize_timing(
            frame, keys + ["right_edge_unknown", "uncertain_boundary"]
        ),
        p5_usable=summarize_timing(frame[frame.usable], keys),
        p5_consensus=audit.reset_index(),
    )

"""CPU-only counterfactuals on frozen validation results with nominal weak labels."""

import numpy as np
import pandas as pd
from cohort import CLASSES, FILE, NT, check
from g_metrics import GRID, ID
from timing import METHODS

KEYS = [
    NT,
    FILE,
    "model",
    "label_source",
    "label_status",
    "quality_tier",
    "shared_status",
    "focus",
    "valid_frames",
    "s_local",
    "gate_sum",
    "alpha",
    "predicted_nt",
    "chunk_start_sample",
    "chunk_end_sample",
]
RISK = [
    "right_edge_unknown",
    "at_read_end",
    "uncertain_boundary",
    "move_anomaly",
    "internal_interruption",
]


def timing(scores, cases, head):
    """Factor out scale, speed and Gate ceiling on identical 150 nt records."""
    rows = scores[scores[NT].eq(150)].copy()
    check(
        len(cases) == len(rows)
        and cases.index.is_unique
        and rows[KEYS].equals(cases.reindex(rows.index)[KEYS]),
        "timing alignment drift",
    )
    cases = cases.loc[rows.index]
    lower = rows[NT] - 10
    unit = rows.predicted_nt / rows.alpha
    raw = rows.chunk_end_sample - rows.chunk_start_sample
    check(
        rows.valid_frames.eq((raw + GRID - 1) // GRID).all()
        and cases.sample_rate_hz.gt(0).all(),
        "invalid sample duration",
    )
    rows = rows.join(
        cases[
            [
                *RISK,
                "group",
                "head_fallback",
                "sample_rate_hz",
                "platform_coverage",
                "platform_gap_ms",
            ]
        ]
    )
    rows["unit_alpha_nt"] = unit
    rows["unit_open_nt"] = rows.valid_frames * GRID / rows.s_used
    rows["cohort"] = np.select(
        [rows.failure, ~rows.focus, unit.lt(lower), unit.gt(rows[NT] + 10)],
        ["failure", "other_150", "still_short", "now_high"],
        default="in_band",
    )
    rows["native_hit"] = ~rows.failure & (rows.predicted_nt - rows[NT]).abs().le(10)
    rows["unit_hit"] = ~rows.failure & (unit - rows[NT]).abs().le(10)
    rows["unit_gate_gap_nt"] = rows.unit_open_nt - unit
    rows["unit_coverage_short"] = rows.unit_open_nt.lt(lower) & ~rows.failure
    rows["max_speed_for_lower"] = rows.gate_sum * GRID / lower
    rows["raw_gap_samples"] = (lower * rows.s_used - raw).clip(lower=0)
    rows["raw_gap_ms"] = rows.raw_gap_samples * 1000 / rows.sample_rate_hz
    rows["rounding_nt"] = rows.unit_open_nt - rows.candidate_nt
    # Keep both the true raw duration and the rounded valid-frame ceiling.
    parts = []
    for method in METHODS:
        speed = rows.s_local if method == "reliability" else cases["s_" + method]
        fallback = rows.head_fallback & (method in ("nearest2", "head_median"))
        check(speed.gt(0).all() and np.isfinite(speed).all(), "invalid speed")
        used = speed.clip(*head["s_local_clamp"])
        ok = ~rows.failure & ~fallback
        for scale in ("native", "unit"):
            alpha = rows.alpha if scale == "native" else 1.0
            fixed = rows.gate_sum * GRID * alpha / used
            if method == "reliability":
                anchor = rows.predicted_nt if scale == "native" else unit
                check(np.allclose(fixed, anchor, rtol=0, atol=0.01), "D4 timing drift")
                fixed = anchor
            ceiling = rows.valid_frames * GRID * alpha / used
            hit = (fixed - rows[NT]).abs().le(10)
            parts.append(
                rows[["cohort", "group", "focus", "failure", *RISK]].assign(
                    method=method,
                    scale=scale,
                    speed=used,
                    fallback=fallback,
                    usable=ok,
                    fixed_nt=fixed.where(ok),
                    open_nt=ceiling.where(ok),
                    candidate_nt=(raw * alpha / used).where(ok),
                    platform_nt=(rows.platform_samples * alpha / used).where(
                        ok & rows.has_platform
                    ),
                    gap_ms=(
                        (lower * used / alpha - raw).clip(lower=0)
                        * 1000
                        / rows.sample_rate_hz
                    ).where(ok),
                    below=ok & fixed.lt(lower),
                    limited=ok & ceiling.lt(lower),
                    hit=ok & hit,
                    gained=ok & hit & ~rows.native_hit,
                    lost=ok & ~hit & rows.native_hit,
                )
            )
    grid = pd.concat(parts).reset_index()
    one = grid[grid.scale.eq("unit") & grid.usable].groupby(ID)
    rows["usable_methods"] = one.size().reindex(rows.index, fill_value=0)
    rows["unit_hits"] = one.hit.sum().reindex(rows.index, fill_value=0)
    rows["always_limited"] = one.limited.all().reindex(
        rows.index, fill_value=False
    ) & rows.usable_methods.gt(0)

    def summary(keys):
        """Count gains and losses versus D4 only on non-fallback pairs."""
        return (
            grid.groupby([*keys, "method", "scale"], dropna=False)
            .agg(
                n=(ID, "size"),
                usable=("usable", "sum"),
                failure=("failure", "sum"),
                fallback=("fallback", "sum"),
                mean_nt=("fixed_nt", "mean"),
                mean_open_nt=("open_nt", "mean"),
                below=("below", "sum"),
                limited=("limited", "sum"),
                within10=("hit", "sum"),
                gained=("gained", "sum"),
                lost=("lost", "sum"),
                median_gap_ms=("gap_ms", "median"),
            )
            .reset_index()
        )

    boundary = (
        rows.groupby(["cohort", "always_limited", *RISK[:3]], dropna=False)
        .agg(
            n=("focus", "size"),
            median_gap_ms=("raw_gap_ms", "median"),
            mean_coverage=("platform_coverage", "mean"),
            move_anomaly=("move_anomaly", "sum"),
            internal_interruption=("internal_interruption", "sum"),
            any_unit_hit=("unit_hits", lambda z: z.gt(0).sum()),
        )
        .reset_index()
    )
    return dict(
        p4_reads=rows.reset_index(),
        p4_grid=grid,
        p4_summary=summary(["cohort"]),
        p4_by_focus=summary(["focus"]),
        p4_by_prior=summary(["group"]),
        p4_by_boundary=boundary,
    )


def consistency(scores, ref):
    """Keep raw regression, shared status and the prior early readout distinct."""
    check(
        scores.index.is_unique
        and scores[KEYS].equals(ref[KEYS])
        and ref.shared_status.isin(CLASSES).all()
        and ref.early_status.isin(CLASSES[:2]).all()
        and scores.failure.eq(ref.shared_status.eq("failure")).all(),
        "inconsistent validation status or order",
    )
    frame = scores[KEYS + ["failure", "failure_reason", "gate_fraction"]].join(
        ref[["early_status", "status", "combined_nt"]]
    )
    valid = ~frame.failure
    expected = frame.predicted_nt.mask(frame.early_status.eq("zero_nt"), 0).where(valid)
    check(
        frame.status.eq(frame.early_status.where(valid, "failure")).all()
        and np.allclose(frame.combined_nt, expected, rtol=0, atol=0.01, equal_nan=True),
        "combined length drift",
    )
    raw = frame.predicted_nt.where(valid)
    zero = frame.shared_status.eq("zero_nt")
    early = frame.status.eq("zero_nt")
    frame["used"] = valid
    frame["raw_nt"] = raw
    frame["shared_zero"] = zero
    frame["early_zero"] = early
    frame["status_disagree"] = valid & frame.shared_status.ne(frame.status)
    frame["shared_zero_gt10"] = zero & raw.gt(10)
    frame["early_zero_gt10"] = early & raw.gt(10)
    frame["present_le10"] = valid & ~zero & raw.le(10)
    frame["shared_wrong"] = valid & frame.shared_status.ne(frame.label_status)
    frame["early_wrong"] = valid & frame.status.ne(frame.label_status)
    frame["raw_hit"] = valid & (raw - frame[NT]).abs().le(10)
    frame["combined_hit"] = valid & (frame.combined_nt - frame[NT]).abs().le(10)
    frame["gained"] = frame.combined_hit & ~frame.raw_hit
    frame["lost"] = ~frame.combined_hit & frame.raw_hit
    frame["raw_band"] = np.select(
        [frame.failure, raw.le(10)], ["failure", "le10"], default="gt10"
    )
    rows = frame.reset_index()

    def summary(keys):
        """Report counts with explicit eligible totals rather than pooling failures."""
        fields = [
            "used",
            "failure",
            "shared_zero",
            "early_zero",
            "status_disagree",
            "shared_zero_gt10",
            "early_zero_gt10",
            "present_le10",
            "shared_wrong",
            "early_wrong",
            "raw_hit",
            "combined_hit",
            "gained",
            "lost",
        ]
        return (
            rows.groupby(keys, dropna=False)
            .agg(
                n=(ID, "size"),
                **{field: (field, "sum") for field in fields},
                mean_raw_nt=("raw_nt", "mean"),
                mean_combined_nt=("combined_nt", "mean"),
            )
            .reset_index()
        )

    return dict(
        p5_reads=rows,
        p5_summary=summary([NT]),
        p5_by_quality=summary([NT, "quality_tier"]),
        p5_cross=summary([NT, "shared_status", "status", "raw_band"]),
    )

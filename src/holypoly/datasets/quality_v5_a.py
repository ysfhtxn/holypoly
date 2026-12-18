"""Label-free V5-A evidence on full forward raw-edge candidates.

All spans use absolute, zero-based, half-open raw sample coordinates. The
provisional tiers are for auditing only. No function here accepts targets.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from itertools import pairwise
from typing import Any

import numpy as np

from holypoly.datasets.platform_quality_v2 import (
    ContinuityConfig,
    _stats,
    assess_platform_quality,
)
from holypoly.datasets.strict_poly_candidates import StrictPolyConfig

RISK_FLAGS = (
    "long_platform",
    "multiple_platforms",
    "cross_head_platform",
    "excess_background",
    "internal_interruption",
    "uncertain_boundary",
    "right_edge_unknown",
    "move_anomaly",
)


@dataclass(frozen=True)
class AuditRules:
    """Fixed calibration and provisional review thresholds, never admission rules."""

    long_platform_threshold: float
    move_gap_ms: float
    move_gap_factor: float
    speed_log_sd_limit: float
    speed_outlier_factor: float
    background_ms: float
    severe_background_ms: float
    interruption_ms: float

    def __post_init__(self) -> None:
        """Reject invalid thresholds before reading signals."""
        for name, value in asdict(self).items():
            if (
                type(value) not in (float, int)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"invalid {name}")
        if (
            self.speed_outlier_factor <= 1
            or self.severe_background_ms < self.background_ms
        ):
            raise ValueError("inconsistent audit thresholds")


def _geometry(
    out: dict[str, Any],
    signal: Any,
    start: int,
    fs: float,
    cfg: ContinuityConfig,
    rules: AuditRules,
    det: StrictPolyConfig,
    scale: float,
) -> None:
    """Measure the disjoint v2 matching union, without promoting morphology alone."""
    end = len(signal)
    ms = 1000 / fs
    spans = out["matching_spans"]
    out.update(
        candidate_duration_ms=(end - start) * ms,
        multiple_platforms=(
            out["support_count"] + out["crossing_count"] > 1 or len(spans) > 1
        ),
        cross_head_platform=bool(out["crossings"]),
    )
    if not out["level_calibrated"] or out["grade"] == "uninformative":
        return
    samples = sum(b - a for a, b in spans)
    out.update(
        platform_count=len(spans),
        platform_duration_ms=samples * ms,
        platform_coverage=samples / (end - start),
    )
    if not spans:
        return
    first, last = spans[0][0], spans[-1][1]
    if len(spans) == 1:
        out.update(platform_start_sample=first, platform_end_sample=last)
    gaps = [(next_a - b) * ms for (_, b), (next_a, _) in pairwise(spans)]
    head, tail = (first - start) * ms, (end - last) * ms
    width, step = round(cfg.window_ms / ms), round(cfg.hop_ms / ms)
    spreads, unstable_ms = [], []
    stable_count = window_count = 0
    for a, b in spans:
        part = signal[a:b]
        level, spread, _ = _stats(part)
        spreads.append(float(spread))
        if len(part) < width:
            continue
        windows = np.lib.stride_tricks.sliding_window_view(part, width)[::step]
        levels, mad, drift = _stats(windows)
        stable = (
            (mad <= det.extend_s_max * scale)
            & (drift <= det.extend_d_max * scale)
            & (np.abs(levels - level) <= det.level_tolerance * scale)
        )
        stable_count += int(stable.sum())
        window_count += len(stable)
        # Only runs flanked by stable windows count as internal interruptions.
        for distance in np.diff(np.flatnonzero(stable)):
            if distance > 1:
                unstable_ms.append((int(distance) - 1) * step * ms)
    out.update(
        head_gap_ms=head,
        tail_gap_ms=tail,
        platform_gaps_ms=gaps,
        platform_continuity=samples / (last - first),
        platform_mad_pa=spreads,
        unstable_runs_ms=unstable_ms,
        platform_stability=stable_count / window_count if window_count else None,
        excess_background=max(head, tail) > rules.background_ms,
        internal_interruption=max(gaps + unstable_ms, default=0)
        >= rules.interruption_ms,
        right_edge_unknown=tail <= det.edge_margin_ms,
        uncertain_boundary=not (
            out.get("endpoint") == "two_sided"
            and out["stable"]
            and spans == out["intervals"]
            and not out["crossings"]
        ),
    )


def _timed_risks(
    out: dict[str, Any],
    signal: Any,
    fs: float,
    anchors: Any,
    speed: float | None,
    rules: AuditRules,
    det: StrictPolyConfig,
    scale: float,
) -> None:
    """Reproduce the historical unique contained v1 platform timing diagnostic."""
    if len(out["intervals"]) != 1:
        out["move_failure_reason"] = "no_unique_contained_platform"
        return
    left, right = out["intervals"][0]
    duration = right - left
    if speed is not None and out["level_calibrated"]:
        out["platform_over_speed"] = duration / speed
        out["long_platform"] = duration / speed >= rules.long_platform_threshold
    if anchors is None:
        out["move_failure_reason"] = "moves_unavailable"
        return
    inside = anchors[(anchors >= left) & (anchors < right)]
    out["move_anchor_count"] = len(inside)
    if len(inside) < 2:
        out["move_failure_reason"] = "insufficient_move_anchors"
        return
    out["move_anchor_fraction"] = int(inside[-1] - inside[0]) / duration
    if speed is None:
        out["move_failure_reason"] = "missing_s_local"
        return
    minimum = max(round(rules.move_gap_ms * fs / 1000), rules.move_gap_factor * speed)
    gaps = []
    for index in np.flatnonzero(np.diff(inside) >= minimum):
        a, b = int(inside[index]), int(inside[index + 1])
        _, mad, drift = _stats(signal[a:b])
        if mad <= det.extend_s_max * scale and drift <= det.extend_d_max * scale:
            gaps.append((a, b))
    out.update(
        move_anomaly_spans=gaps,
        move_anomaly=bool(gaps),
        move_anomaly_fraction=sum(b - a for a, b in gaps) / duration,
    )


def measure_signal(
    signal_pa: Any,
    fs: float,
    start: int,
    end: int,
    acquisition_id: str,
    cfg: ContinuityConfig,
    rules: AuditRules,
    anchors: Any,
    speed: float | None,
) -> dict[str, Any]:
    """Measure one 1-D pA trace. Moves and original speed enter after detection."""
    signal = np.asarray(signal_pa)
    det = StrictPolyConfig()
    out = assess_platform_quality(
        signal,
        fs,
        start,
        end,
        acquisition_id=acquisition_id,
        continuity=cfg,
        detector=det,
    )
    # v1's unique morphology gaps need not describe the recovered level support.
    for key in ("head_gap_ms", "tail_gap_ms"):
        out["original_" + key] = out.pop(key, None)
    scale = max(
        float(np.ptp(np.quantile(signal, [0.25, 0.75])) / 1.349),
        det.normalization_floor,
    )
    _geometry(out, signal, start, fs, cfg, rules, det, scale)
    _timed_risks(out, signal, fs, anchors, speed, rules, det, scale)
    return out


def grade_quality(row: dict[str, Any], rules: AuditRules) -> None:
    """Add reproducible, provisional signal-only tiers and all applicable reasons."""
    risks = [name for name in RISK_FLAGS if row.get(name)]
    severe = any(
        name in risks
        for name in (
            "long_platform",
            "multiple_platforms",
            "cross_head_platform",
            "move_anomaly",
        )
    )
    reasons = risks.copy()
    if row["status"] != "ok":
        reasons.append("signal_failure")
        severe = True
    elif not row["level_calibrated"]:
        reasons.append("uncalibrated")
        severe = True
    elif row["grade"] == "uninformative":
        reasons.append("uninformative")
        severe = True
    elif row["evidence_reason"] != "retained":
        reasons.append(row["evidence_reason"])
    elif row["grade"] == "review":
        reasons.append("original_review")
    if (
        max(row.get("head_gap_ms", 0), row.get("tail_gap_ms", 0))
        > rules.severe_background_ms
    ):
        reasons.append("severe_background")
        severe = True
    if row["speed_reliability"] != "stable":
        reasons.append("speed_" + row["speed_reliability"])
        severe = True
    if row.get("level_supported") and row.get("move_failure_reason"):
        reasons.append(row["move_failure_reason"])
    row.update(
        risk_flags=risks,
        quality_tier="tier_3" if severe else "tier_2" if reasons else "tier_1",
        tier_reasons=reasons or ["stable_two_sided"],
    )

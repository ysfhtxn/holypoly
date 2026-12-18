"""Assess forward raw-edge platform evidence without a length prior or model.

Bounds are absolute 0-based, half-open raw-sample coordinates. Evidence close
to the acquisition edge does not establish completeness or molecular identity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from holypoly.datasets.strict_poly_candidates import (
    StrictPolyConfig,
    detect_strict_poly_platforms,
    interval_iou,
    restrict_platforms_to_interval,
)


@dataclass(frozen=True)
class PlatformQualityConfig:
    """Diagnostic settings for perturbation stability and head proximity."""

    perturbation: float = 0.10
    minimum_iou: float = 0.80
    max_shift_ms: float = 5.0
    head_gap_ms: float = 10.0

    def __post_init__(self) -> None:
        """Check the thresholds before opening signal inputs."""
        if not 0 < self.perturbation < 1 or not 0 < self.minimum_iou <= 1:
            raise ValueError("invalid perturbation or overlap threshold")
        if not all(
            math.isfinite(x) and x >= 0 for x in (self.max_shift_ms, self.head_gap_ms)
        ):
            raise ValueError("invalid boundary thresholds")


def _vary(config: StrictPolyConfig, factor: float) -> StrictPolyConfig:
    """Vary only waveform tolerances and keep window geometry fixed."""
    return replace(
        config,
        **{
            field: getattr(config, field) * factor
            for field in (
                "core_s_max",
                "core_d_max",
                "extend_s_max",
                "extend_d_max",
                "level_tolerance",
            )
        },
    )


def _supported(detection: dict[str, Any], start: int, end: int) -> list[dict[str, Any]]:
    """Retain wholly contained supported intervals without clipping or ranking."""
    scoped = restrict_platforms_to_interval(detection, start, end)
    return [r for r in scoped["regions"] if r["morphology_supported"]]


def assess_platform(
    signal_pa: Any,
    sample_rate_hz: float,
    start_sample: int,
    end_sample: int,
    *,
    detector: StrictPolyConfig | None = None,
    quality: PlatformQualityConfig | None = None,
) -> dict[str, Any]:
    """Grade one forward read using its full one-dimensional current in pA.

    Return coarse evidence and separately report potentially censored edges.
    Only a unique contained platform gets a boundary assessment. No output
    interval is a training label. The caller supplies the v4 head boundary.
    """
    detector = detector or StrictPolyConfig()
    quality = quality or PlatformQualityConfig()
    signal = np.asarray(signal_pa)
    if (
        signal.ndim != 1
        or end_sample != len(signal)
        or type(start_sample) is not int
        or type(end_sample) is not int
        or not 0 <= start_sample < end_sample
    ):
        raise ValueError("expected a forward raw-edge interval")
    detected = detect_strict_poly_platforms(signal, sample_rate_hz, "forward", detector)
    regions = detected["regions"]
    crossing = [
        r
        for r in regions
        if r["morphology_supported"] and r["start"] < start_sample < r["end"]
    ]
    scoped = restrict_platforms_to_interval(detected, start_sample, end_sample)
    chosen = _supported(detected, start_sample, end_sample)
    result: dict[str, Any] = dict(
        grade="unresolved",
        stable=False,
        accepted=False,
        candidate_count=len(scoped["regions"]),
        support_count=len(chosen),
        intervals=[(r["start"], r["end"]) for r in chosen],
        crossings=[(r["start"], r["end"]) for r in crossing],
        crossing_count=len(crossing),
        reason="",
    )
    if not detected["signal_informative"]:
        result.update(grade="uninformative", reason="no_signal_variation")
        return result
    if not chosen:
        grade = "cross_head" if crossing else "weak" if scoped["regions"] else "absent"
        result.update(grade=grade, reason="no_contained_supported_platform")
        return result
    if len(chosen) > 1:
        result.update(grade="multiple", reason="ambiguous_supported_platforms")
        return result
    region = chosen[0]
    left, right = int(region["start"]), int(region["end"])
    ms_per_sample = 1000 / sample_rate_hz
    head_gap = (left - start_sample) * ms_per_sample
    edge = bool(region["near_raw_edge"])
    endpoint = (
        "edge_unknown"
        if edge
        else "two_sided"
        if region["boundary_status"] == "two_sided_signal_support"
        else "weak_right"
    )
    result.update(
        left=left,
        right=right,
        platform_samples=right - left,
        head_gap_ms=head_gap,
        tail_gap_ms=(end_sample - right) * ms_per_sample,
        endpoint=endpoint,
        scales=len(region["support_window_samples"]),
        bad_fraction=region["bad_window_fraction"],
        median_spread=region["median_spread"],
        left_transition=region["left_boundary"]["status"],
        right_transition=region["right_boundary"]["status"],
    )
    reasons = []
    for name, delta in (
        ("tight", -quality.perturbation),
        ("loose", quality.perturbation),
    ):
        changed = detect_strict_poly_platforms(
            signal, sample_rate_hz, "forward", _vary(detector, 1 + delta)
        )
        alternatives = _supported(changed, start_sample, end_sample)
        result[name + "_count"] = len(alternatives)
        if len(alternatives) != 1:
            reasons.append(name + "_not_unique")
            continue
        other = alternatives[0]
        iou = interval_iou(region, other)
        shift = (
            max(abs(other["start"] - left), abs(other["end"] - right)) * ms_per_sample
        )
        result.update(
            {
                name + "_left": other["start"],
                name + "_right": other["end"],
                name + "_iou": iou,
                name + "_shift_ms": shift,
            }
        )
        if iou < quality.minimum_iou or shift > quality.max_shift_ms:
            reasons.append(name + "_boundary_change")
    result["stable"] = not reasons
    if crossing:
        reasons.append("crossing_competitor")
    if head_gap > quality.head_gap_ms:
        reasons.append("late_start")
    if endpoint == "weak_right":
        reasons.append("weak_right")
    result.update(
        grade="review" if reasons else "stable_" + endpoint,
        accepted=not reasons,
        reason=",".join(reasons),
    )
    return result

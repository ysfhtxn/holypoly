"""Add continuous-platform and calibrated level evidence to forward v1 grades.

Uses only the calibrated full-read current, its run metadata and the existing
raw-edge candidate. All spans are 0-based, half-open original sample indices.
These diagnostics never select a training interval or change v1 admission.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from holypoly.datasets.platform_quality import PlatformQualityConfig, assess_platform
from holypoly.datasets.strict_poly_candidates import StrictPolyConfig

Span = tuple[int, int]


@dataclass(frozen=True)
class ContinuityConfig:
    """Acquisition-specific robust reference and signal-only recovery settings."""

    acquisition_sha256: str
    sample_rate_hz: float
    level_center_pa: float
    level_scale_pa: float
    level_width: float = 3.0
    window_ms: float = 5.0
    hop_ms: float = 1.0
    min_run_ms: float = 4.0
    bridge_ms: float = 8.0
    veto_ms: float = 2.0
    veto_offset: float = 0.5
    search_head_ms: float = 10.0
    search_min_ms: float = 16.0

    def __post_init__(self) -> None:
        """Validate parameters before reading any signal."""
        if not re.fullmatch("[0-9a-f]{64}", self.acquisition_sha256):
            raise ValueError("expected lowercase SHA256 of acquisition ID")
        for field, value in asdict(self).items():
            if field == "acquisition_sha256":
                continue
            if (
                isinstance(value, bool)
                or not math.isfinite(value)
                or (field != "level_center_pa" and value <= 0)
            ):
                raise ValueError(f"invalid {field}")
        if (
            self.hop_ms > self.window_ms
            or self.veto_ms > self.bridge_ms
            or self.search_min_ms < self.window_ms
            or self.min_run_ms > self.search_min_ms
        ):
            raise ValueError("inconsistent continuity thresholds")


def _union(spans: list[Span]) -> list[Span]:
    """Merge overlapping and adjacent evidence without choosing a winner."""
    merged: list[Span] = []
    for left, right in sorted(spans):
        if merged and left <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(right, merged[-1][1]))
        else:
            merged.append((left, right))
    return merged


def _stats(x: Any) -> tuple[Any, Any, Any]:
    """Median, scaled MAD and half-window drift in pA along the final axis."""
    mid = x.shape[-1] // 2
    med = np.median(x, axis=-1)
    spread = 1.4826 * np.median(np.abs(x - np.expand_dims(med, -1)), axis=-1)
    drift = np.abs(np.median(x[..., :mid], axis=-1) - np.median(x[..., mid:], axis=-1))
    return med, spread, drift


class _Recovery:
    """Cache strided pA windows whose full extent lies inside the raw candidate."""

    def __init__(
        self,
        signal: Any,
        start: int,
        fs: float,
        cfg: ContinuityConfig,
        det: StrictPolyConfig,
    ) -> None:
        """Use the same whole-read robust scale as the original detector."""
        self.signal, self.start, self.fs = signal, start, fs
        self.cfg, self.det = cfg, det
        self.step = self.points(cfg.hop_ms)
        self.width = self.points(cfg.window_ms)
        if self.step < 1 or min(self.width, self.points(cfg.veto_ms)) < 2:
            raise ValueError("sample rate too low for continuity windows")
        self.scale = max(
            float(np.ptp(np.quantile(signal, [0.25, 0.75])) / 1.349),
            det.normalization_floor,
        )
        self.starts = np.arange(start, len(signal) - self.width + 1, self.step)
        self.centers = self.starts + self.width // 2
        if len(self.starts):
            windows = np.lib.stride_tricks.sliding_window_view(signal, self.width)
            self.level, mad, drift = _stats(windows[self.starts])
            self.core = (mad <= det.core_s_max * self.scale) & (
                drift <= det.core_d_max * self.scale
            )
            self.stable = (mad <= det.extend_s_max * self.scale) & (
                drift <= det.extend_d_max * self.scale
            )

    def points(self, ms: float) -> int:
        """Convert milliseconds to whole acquisition samples."""
        return round(ms * self.fs / 1000)

    def matches(self, reference: float) -> Iterator[Span]:
        """Get sustained stable runs near the original seed's fixed level."""
        valid = self.stable & (
            abs(self.level - reference) <= self.det.level_tolerance * self.scale
        )
        edges = np.diff(np.r_[0, valid.astype(int), 0])
        for left, right in zip(
            np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True
        ):
            if (right - left) * self.step >= self.points(self.cfg.min_run_ms):
                yield (
                    int(self.centers[left]) - self.step // 2,
                    int(self.centers[right - 1]) + self.step - self.step // 2,
                )

    def search(self) -> list[Span]:
        """Seek a single near-head run with upstream contrast only if no seed exists."""
        if not len(self.starts):
            return []
        width = self.points(self.cfg.search_min_ms)
        for i in np.flatnonzero(self.core):
            left = int(self.starts[i])
            if left - self.start > self.points(self.cfg.search_head_ms):
                break
            if left < width or left + width > len(self.signal):
                continue
            med, mad, drift = _stats(self.signal[left : left + width])
            if (
                mad > self.det.extend_s_max * self.scale
                or drift > self.det.extend_d_max * self.scale
                or abs(med - np.median(self.signal[left - width : left]))
                < self.det.boundary_level_min * self.scale
            ):
                continue
            for a, b in self.matches(med):
                if a <= self.centers[i] < b and b - a >= width:
                    return [(a, b)]
        return []

    def conflict(self, left: int, right: int, reference: float) -> bool:
        """Stop at a short stable plateau whose current differs from the seed."""
        width = self.points(self.cfg.veto_ms)
        if right - left < width:
            return False
        windows = np.lib.stride_tricks.sliding_window_view(
            self.signal[left:right], width
        )
        level, mad, _ = _stats(windows)
        return bool(
            np.any(
                (mad <= self.det.extend_s_max * self.scale)
                & (abs(level - reference) >= self.cfg.veto_offset * self.scale)
            )
        )

    def grow(self, seed: Span) -> Span:
        """Extend both ends independently without updating the reference level."""
        left, right = seed
        if not len(self.starts) or right - left < self.points(self.det.min_duration_ms):
            return seed
        limit = self.points(self.cfg.bridge_ms)
        reference = float(np.median(self.signal[left:right]))
        matches = list(self.matches(reference))
        for a, b in reversed(matches):
            if b >= left - limit and a < left:
                if self.conflict(b, left, reference):
                    break
                left = a
        for a, b in matches:
            if a <= right + limit and b > right:
                if self.conflict(right, a, reference):
                    break
                right = b
        return left, right


def assess_platform_quality(
    signal_pa: Any,
    sample_rate_hz: float,
    start_sample: int,
    end_sample: int,
    *,
    acquisition_id: str,
    continuity: ContinuityConfig,
    orientation: str = "forward",
    detector: StrictPolyConfig | None = None,
    quality: PlatformQualityConfig | None = None,
) -> dict[str, Any]:
    """Preserve v1 fields and add independent v2 evidence for poly(A) and controls.

    Input is 1-D calibrated whole-read current. A missing or different acquisition
    or sampling frequency leaves level evidence unknown. No length is inferred.
    """
    if orientation != "forward":
        raise ValueError("v2 requires forward raw-edge candidates")
    signal = np.asarray(signal_pa)
    det = detector or StrictPolyConfig()
    out = assess_platform(
        signal, sample_rate_hz, start_sample, end_sample, detector=det, quality=quality
    )
    recover = _Recovery(signal, start_sample, sample_rate_hz, continuity, det)
    seeds = [
        (max(start_sample, a), min(end_sample, b))
        for a, b in out["intervals"] + out["crossings"]
        if max(start_sample, a) < min(end_sample, b)
    ]
    original = _union(seeds)
    found = [] if seeds or out["grade"] == "uninformative" else recover.search()
    spans = _union([recover.grow(span) for span in seeds or found])
    usable = [(a, b) for a, b in spans if b - a >= recover.points(det.min_duration_ms)]
    calibrated = bool(
        acquisition_id
        and sample_rate_hz == continuity.sample_rate_hz
        and hashlib.sha256(acquisition_id.encode()).hexdigest()
        == continuity.acquisition_sha256
    )
    levels = [float(np.median(signal[a:b])) for a, b in usable]
    matches = [
        span
        for span, level in zip(usable, levels, strict=True)
        if calibrated
        and abs(level - continuity.level_center_pa)
        <= continuity.level_scale_pa * continuity.level_width
    ]
    if out["grade"] == "uninformative":
        reason = "uninformative"
    elif not spans:
        reason = "no_support"
    elif not usable:
        reason = "too_short"
    elif not calibrated:
        reason = "uncalibrated"
    elif not matches:
        reason = "level_mismatch"
    elif found:
        reason = "rediscovered"
    elif spans != original:
        reason = "extended"
    else:
        reason = "retained"
    out.update(
        quality_version="platform-quality-v2",
        original_spans=original,
        recovered_spans=spans,
        level_spans=usable,
        median_levels_pa=levels,
        matching_spans=matches,
        rediscovered=bool(found),
        level_calibrated=calibrated,
        duration_supported=bool(usable),
        level_supported=bool(matches) if calibrated else None,
        evidence_reason=reason,
        added_samples=sum(b - a for a, b in spans) - sum(b - a for a, b in original),
    )
    return out

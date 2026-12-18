"""Signal-only tests of V5-A measurements and provisional audit rules."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from holypoly.datasets.platform_quality_v2 import ContinuityConfig
from holypoly.datasets.quality_v5_a import AuditRules, grade_quality, measure_signal

CFG = ContinuityConfig(hashlib.sha256(b"synthetic").hexdigest(), 5000, 60.0, 3.0)
RULES = AuditRules(**json.loads(Path("configs/dataset_v5_a.json").read_text()))


def _trace(*spans: tuple[int, int]) -> np.ndarray:
    """Generate label-free pA signals with deterministic two-level segments."""
    rng = np.random.default_rng(17)
    signal = rng.normal(100, 20, 5000)
    for start, end in spans:
        signal[start:end] = 60 + rng.normal(0, 0.8, end - start)
    return signal


def _measure(signal, start=3590, speed=10, anchors=None, run="synthetic", fs=5000):
    """Measure the same candidate irrespective of construct or prediction."""
    return measure_signal(
        signal, fs, start, len(signal), run, CFG, RULES, anchors, speed
    )


def test_unique_and_multiple_disjoint_spans():
    """Do not count gaps as support or force one pair of coordinates."""
    signal = _trace((3600, 4100), (4400, 4900))
    original = signal.copy()
    report = _measure(signal)
    (first, middle), (later, last) = report["matching_spans"]
    assert "platform_start_sample" not in report and "platform_end_sample" not in report
    samples = middle - first + last - later
    assert report["platform_duration_ms"] == pytest.approx(samples / 5)
    assert report["platform_coverage"] == pytest.approx(samples / (5000 - 3590))
    assert report["platform_continuity"] == pytest.approx(samples / (last - first))
    assert report["head_gap_ms"] == pytest.approx((first - 3590) / 5)
    assert report["tail_gap_ms"] == pytest.approx((5000 - last) / 5)
    assert report["platform_count"] == len(report["platform_mad_pa"]) == 2
    assert report["multiple_platforms"] and report["internal_interruption"]
    assert report["move_failure_reason"] == "no_unique_contained_platform"
    assert "long_platform" not in report
    np.testing.assert_array_equal(signal, original)


def test_move_and_long_use_only_unique_v1_support_and_original_speed():
    """Timing changes no measured level, shape or boundary."""
    signal = _trace((3600, 5000))
    anchors = np.array([3520, 3700, 3800, 3810, 5000])
    report = _measure(signal, speed=7, anchors=anchors)
    [(first, last)] = report["matching_spans"]
    assert (report["platform_start_sample"], report["platform_end_sample"]) == (
        first,
        last,
    )
    assert report["long_platform"] and report["right_edge_unknown"]
    assert report["move_anchor_count"] == 3
    assert report["move_anomaly_spans"] == [(3700, 3800)]
    assert report["move_anomaly_fraction"] == pytest.approx(100 / (last - first))
    slow = _measure(signal, speed=14, anchors=anchors)
    assert not slow["long_platform"] and slow["move_anomaly_fraction"] == 0
    missing = _measure(signal, speed=None, anchors=anchors)
    assert "long_platform" not in missing and "move_anomaly_fraction" not in missing
    for key in (
        "matching_spans",
        "recovered_spans",
        "platform_coverage",
        "median_levels_pa",
        "platform_stability",
        "original_spans",
    ):
        assert report[key] == missing[key] == slow[key]
    crossing = _measure(signal, start=3630)
    assert crossing["cross_head_platform"] and crossing["uncertain_boundary"]
    assert crossing["platform_start_sample"] >= 3630
    assert crossing["crossings"][0][0] < 3630


@pytest.mark.parametrize("run,fs", [("other", 5000), ("synthetic", 4000)])
def test_uncalibrated_is_unknown_even_with_strong_morphology(run, fs):
    """Never transfer a long-platform threshold or report negative support."""
    row = _measure(_trace((3600, 5000)), speed=5, run=run, fs=fs)
    assert row["level_supported"] is None and row["recovered_spans"]
    assert "platform_count" not in row and "long_platform" not in row
    row.update(status="ok", speed_reliability="stable")
    grade_quality(row, RULES)
    assert row["quality_tier"] == "tier_3" and "uncalibrated" in row["tier_reasons"]


def test_tier_reasons_accumulate_without_changing_evidence():
    """A tier is an audit annotation, never an overwrite of v1 admission."""
    row = dict(
        status="ok",
        grade="stable_two_sided",
        accepted=True,
        level_calibrated=True,
        level_supported=True,
        speed_reliability="stable",
        evidence_reason="retained",
    )
    grade_quality(row, RULES)
    assert row["quality_tier"] == "tier_1"
    row.update(evidence_reason="rediscovered", uncertain_boundary=True)
    grade_quality(row, RULES)
    assert row["quality_tier"] == "tier_2"
    row.update(long_platform=True, move_anomaly=True, speed_reliability="variable")
    grade_quality(row, RULES)
    assert row["quality_tier"] == "tier_3" and row["accepted"]
    assert {
        "long_platform",
        "move_anomaly",
        "uncertain_boundary",
        "rediscovered",
        "speed_variable",
    } <= set(row["tier_reasons"])
    with pytest.raises(ValueError):
        replace(RULES, move_gap_ms=float("nan"))
    with pytest.raises(ValueError):
        replace(RULES, speed_outlier_factor=1)

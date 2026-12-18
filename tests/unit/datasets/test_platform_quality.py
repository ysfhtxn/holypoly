"""Synthetic checks for forward platform evidence without nominal inputs."""

from dataclasses import replace

import numpy as np
import pytest

from holypoly.datasets.platform_quality import PlatformQualityConfig, assess_platform
from holypoly.datasets.strict_poly_candidates import StrictPolyConfig


def _signal(end: int = 4100) -> np.ndarray:
    """Make a low-noise region with known boundaries in a variable background."""
    signal = np.random.default_rng(17).normal(100, 20, 5000)
    signal[3600:end] = 60 + np.random.default_rng(1).normal(0, 0.8, end - 3600)
    return signal


def test_evidence_has_no_length_prior():
    """Duration bounds have no effect on accepted evidence or detector positions."""
    signal = _signal()
    result = assess_platform(signal, 5000, 3590, 5000)
    assert result["grade"] == "stable_two_sided" and result["accepted"]
    assert result["left"] == 3604 and result["right"] == 4096
    detector = replace(
        StrictPolyConfig(), min_duration_ratio=99, max_duration_ratio=100
    )
    assert assess_platform(signal, 5000, 3590, 5000, detector=detector) == result
    with pytest.raises(TypeError):
        assess_platform(signal, 5000, 3590, 5000, nominal_length_nt=42)


def test_terminal_does_not_claim_completeness():
    """Changing the anchor changes the conflict flag without clipping the platform."""
    signal = _signal(5000)
    result = assess_platform(signal, 5000, 3590, 5000)
    assert result["grade"] == "stable_edge_unknown"
    assert result["endpoint"] == "edge_unknown"
    conflict = assess_platform(signal, 5000, 3630, 5000)
    assert conflict["grade"] == "cross_head" and not conflict["accepted"]
    assert conflict["intervals"] == [] and conflict["crossings"] == result["intervals"]
    late = assess_platform(signal, 5000, 3480, 5000)
    assert late["stable"] and "late_start" in late["reason"]
    assert not late["accepted"]


def test_multiple_and_uninformative_are_not_negatives():
    """No forced platform selection or implicit 0 nt result."""
    signal = _signal()
    signal[4300:4700] = 65 + np.random.default_rng(2).normal(0, 0.5, 400)
    result = assess_platform(signal, 5000, 3590, 5000)
    assert result["grade"] == "multiple" and not result["accepted"]
    assert len(result["intervals"]) == 2
    assert assess_platform(np.zeros(5000), 5000, 3590, 5000)["grade"] == "uninformative"


@pytest.mark.parametrize(
    "start,end", [(10, 4999), (-1, 5000), (5000, 5000), (10, 5001)]
)
def test_only_valid_raw_edge(start, end):
    """Do not silently change the caller's coordinates."""
    with pytest.raises(ValueError):
        assess_platform(_signal(), 5000, start, end)


@pytest.mark.parametrize(
    "kw",
    [
        dict(perturbation=1),
        dict(minimum_iou=0),
        dict(head_gap_ms=-1),
        dict(max_shift_ms=np.nan),
    ],
)
def test_invalid_quality_config(kw):
    """Reject non-finite or out-of-range diagnostic settings."""
    with pytest.raises(ValueError):
        PlatformQualityConfig(**kw)

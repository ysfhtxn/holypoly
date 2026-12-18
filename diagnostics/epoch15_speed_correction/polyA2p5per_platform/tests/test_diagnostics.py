"""Synthetic checks for valid frames, unresolved boundaries and blind decisions."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))

from integrate import attribute, union_weights
from stats import levels, near_cross


def _record():
    """Make two frames including a short terminal frame."""
    return SimpleNamespace(
        start=40,
        end=48,
        raw_samples=8,
        fs=5000,
        s_local=6,
        predicted_length_nt=1.5,
        grade="review",
        intervals="[[43,47]]",
        crossings="[]",
        tight_count=0,
        loose_count=0,
    )


def test_integral_with_short_frame():
    """All contributions must add up even when a boundary cuts through a frame."""
    row = _record()
    values = attribute(row, np.array([1, 0.5]), np.ones(2), 6, [4, 60])
    assert values["before_nt"] == pytest.approx(0.5)
    assert values["inside_nt"] == pytest.approx(0.75)
    assert values["after_nt"] == pytest.approx(0.25)
    assert values["far_5ms"] == pytest.approx(0)


def test_ambiguity_uses_union():
    """Overlapping regions must never double count, even from across the head."""
    a = np.array([40, 46])
    b = np.array([46, 48])
    np.testing.assert_allclose(union_weights(a, b, [(38, 44), (42, 47)]), [1, 0.5])
    np.testing.assert_allclose(union_weights(a, b, [(41, 42), (43, 45)]), [0.5, 0])
    row = _record()
    row.intervals = "[[40,44],[42,47]]"
    result = attribute(row, np.array([1, 0.5]), np.ones(2), 6, [4, 60])
    assert result["in_union"] == pytest.approx(1.25)
    assert "before_nt" not in result
    row.intervals = "[]"
    row.crossings = "[[39,47]]"
    result = attribute(row, np.array([1, 0.5]), np.ones(2), 6, [4, 60])
    assert "outside_nt" not in result and "outside_union" not in result
    assert result["cross_signal_nt"] == pytest.approx(1.25)


def test_crossing_sensitivity_preserves_ambiguity():
    """A small head crossing with a distant right edge does not qualify."""
    assert near_cross([[75, 495]], 100, 500, 5000, 5)
    assert not near_cross([[74, 495]], 100, 500, 5000, 5)
    assert not near_cross([[80, 470]], 100, 500, 5000, 5)
    assert not near_cross([[80, 490], [90, 495]], 100, 500, 5000, 5)


def test_blind_tiers_ignore_labels_and_scores():
    """Original evidence alone determines inclusion, including for a 0-nt control."""
    d = pd.DataFrame(
        dict(
            file=[8, 8],
            support_count=[1, 0],
            grade=["stable_edge_unknown", "cross_head"],
            stable=[True, False],
            crossing_count=[0, 1],
            endpoint=["edge_unknown", None],
            accepted=[True, False],
            head_gap_ms=[1.0, np.nan],
            start=[100, 100],
            end=[500, 500],
            fs=[5000, 5000],
            crossings=["[]", "[[92,495]]"],
        )
    )
    masks = levels(d)
    assert masks["primary"].tolist() == [True, False]
    assert masks["extended5"].tolist() == [True, True]
    for n in (0, 60, 150):
        changed = levels(
            d.assign(nominal_length_nt=n, predicted_length_nt=n + 999, legacy_ratio=42)
        )
        for name in masks:
            assert masks[name].equals(changed[name])


def test_distal_like_current_and_shift_are_distinct():
    """Known plateau continuation and shifted background must not be conflated."""
    from context import audit_current
    from residual import outside

    signal = np.random.default_rng(1).normal(100, 12, 5000)
    signal[3600:] = 60
    row = SimpleNamespace(
        start=3600,
        end=5000,
        left=3600,
        right=4100,
        fs=5000,
        s_local=12,
        intervals="[[3600,4100]]",
        crossings="[]",
    )
    head = dict(poly_stride=6, s_local_clamp=[4, 60])
    cfg = dict(
        normalization_floor=1e-6,
        level_tolerance=0.25,
        extend_s_max=0.25,
        extend_d_max=0.25,
    )
    g = np.ones(234)
    match = audit_current(signal, row, g, g, head, cfg)
    signal[4100:] = 110
    mismatch = audit_current(signal, row, g, g, head, cfg)
    assert match["like"] == pytest.approx(match["assessable"])
    assert match["far"] == pytest.approx(outside(row, g, g, 6, [4, 60], 10))
    assert match["assessable"] > 0 and mismatch["like"] == 0
    row.crossings = "[[3590,4900]]"
    assert outside(row, g, g, 6, [4, 60], 10) < match["far"]


def test_risk_retains_missing_timing():
    """A missing speed never becomes a zero-length platform."""
    from risk import normalized_span

    row = SimpleNamespace(
        s_local=10, support_count=1, platform_samples=150, crossings="[[35,45]]"
    )
    assert normalized_span(row, False) == 15
    assert normalized_span(row, True) == 1
    row.s_local = np.nan
    assert np.isnan(normalized_span(row, False))

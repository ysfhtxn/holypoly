"""Synthetic invariants only. No access to signals, weights or manifests."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from endpoint import ARMS, OFFSETS, compare, eligible, perturb, windows
from holdout import complete
from summaries import interval, strata_indices, wilson


def record():
    """Create a partial last frame with a full interior overlap."""
    return SimpleNamespace(
        read_id="sample",
        start=15,
        end=4016,
        raw_samples=4001,
        left=50,
        right=4000,
        s_local=12.0,
        tail_gap_ms=3.2,
        timing="ok",
        support_count=1,
    )


@pytest.mark.parametrize("delta", [40, 80])
def test_position_mapping(delta):
    """Interventions never move a compared sample into or across the splice."""
    row = record()
    assert eligible(row, 6, 12000)
    raw = np.arange(row.raw_samples, dtype=float)
    changed = perturb(raw, delta, 6)
    original = raw.copy()
    for offset in OFFSETS:
        positions = windows(row, 6, delta, offset)
        for key in ARMS:
            sl = positions[key]
            ref = positions["at_edge" if key == "extend" else "reference"]
            np.testing.assert_array_equal(
                raw[6 * ref.start : 6 * ref.stop],
                changed[key][6 * sl.start : 6 * sl.stop],
            )
    np.testing.assert_array_equal(raw, original)
    assert len(changed["end"]) == len(changed["front"]) == len(raw) - delta * 6
    assert len(changed["extend"]) == len(raw) + delta * 6
    assert len(changed["replace"]) == len(raw)


def test_common_frames_and_integral():
    """Use the same 40 original frames even with a partial final frame."""
    row = record()

    def fake(length):
        """Constant gate and rate give an exactly known window mass."""
        return (None, None, np.ones(length) * 0.25, np.ones(length))

    base = fake(667)
    variants = {
        k: fake(667 + delta) for k, delta in zip(ARMS, [-80, -80, 0, 80], strict=True)
    }
    observed = compare(row, base, variants, 6, 80)
    assert len(observed) == 3
    for item in observed:
        for name in [*ARMS, "at_edge", "reference"]:
            assert item[name + "_nt"] == 5.0
    row.raw_samples = 1200
    assert not eligible(row, 6, 12000)
    row = record()
    row.tail_gap_ms = 6.0
    assert not eligible(row, 6, 12000)


def test_missing_timing():
    """Signal screening remains independent of label, prediction and timing."""
    fields = dict(
        support_count=1,
        left=10,
        right=1010,
        anchored_samples=600,
        gap_candidates=[(30, 130), (160, 340)],
        veto_pa=True,
    )
    passed = complete(dict(s_local=15, timing="ok"), fields.copy(), 100)
    assert passed["gap_count"] == 1 and passed["gap_fraction"] == 0.18
    failed = complete(dict(timing="bad"), fields.copy(), 100)
    assert failed["veto_pa"] and "gap_count" not in failed
    for n in [0, 150]:
        trial = complete(
            dict(s_local=15, timing="ok", nominal_length_nt=n), fields.copy(), 100
        )
        assert trial["is_long"] == passed["is_long"]
        assert trial["gap_fraction"] == passed["gap_fraction"]


def test_grouped_resampling():
    """Resampling keeps strata sizes and within-read pairing."""
    d = pd.DataFrame(dict(file=[7, 7, 9, 9], nominal_length_nt=[0, 0, 20, 40]))
    idx = strata_indices(d)
    np.testing.assert_array_equal(idx, strata_indices(d))
    assert (idx[:, 2] == 2).all() and (idx[:, 3] == 3).all()
    assert interval(np.array([1.0, 1.0, 2.0, 4.0]), idx) == (2.0, 2.0, 2.0)
    assert wilson(0, 100)[1] < 0.05 and wilson(100, 100)[0] > 0.95


def test_formula_separates_gate_and_denominator():
    """Gate and rate are unchanged when only the common denominator changes."""
    from coupling import numerator

    gate = np.array([0.25, 0.75])
    rate = np.array([0.5, 1.5])
    base = numerator(gate, rate, 12, 6, [4, 60], 12, 0.15)
    slow = numerator(gate, rate, 48, 6, [4, 60], 12, 0.15)
    assert base["mass"] == slow["mass"] == 7.5
    assert slow["raw"] == base["raw"] / 4
    np.testing.assert_allclose(
        [slow["half"], slow["reliable"]], base["raw"] / 2, rtol=1e-14
    )
    assert slow["fixed"] == base["raw"]
    zero = numerator(gate * 0, rate, 48, 6, [4, 60], 12, 0.15)
    assert zero["raw"] == 0 and np.isnan(zero["rate"])


def test_log_identity():
    """A within-stratum projection preserves the exact multiplicative identity."""
    from coupling import residualize

    frame = pd.DataFrame(
        dict(
            file=[7, 7, 9, 9],
            nominal_length_nt=[20, 20, 40, 40],
            s_local=[10.0, 15.0, 11.0, 14.0],
            frames=[40, 60, 50, 80],
            gate=[0.2, 0.3, 0.7, 0.8],
            rate=[1.0, 1.0, 0.9, 1.0],
        )
    )
    frame["mass"] = 6 * frame.gate * frame.frames * frame.rate
    frame["raw"] = frame.mass / frame.s_local
    projected = residualize(frame)
    np.testing.assert_allclose(
        projected.raw,
        projected.frames + projected.gate + projected.rate - projected.s_local,
        atol=1e-12,
    )

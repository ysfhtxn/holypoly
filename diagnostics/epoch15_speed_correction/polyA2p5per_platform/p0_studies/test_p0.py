"""Synthetic-only invariants, executed in the isolated environment."""

from types import SimpleNamespace

import numpy as np
import pytest
from measure import CFG, RULE, challenge, continuity, frame_values, indicator
from morphology import Evidence, gap_spans, merge, move_stats


def test_dedup_censor():
    """Neither a repeated move, outside anchor nor table end is a new internal move."""
    positions = np.array([0, 10, 10, 112, 200, 399])
    anchors, info = move_stats(positions, 10, 200, 5000, 12, CFG)
    np.testing.assert_array_equal(anchors, [10, 112])
    assert info["coverage"] == pytest.approx(102 / 190)
    found = gap_spans(np.ones(400), anchors, 1, 5000, 12, CFG, RULE)
    assert found["main"] == [[10, 112]] and found["strict"] == []
    assert not gap_spans(np.ones(400), anchors, 1, 5000, 14, CFG, RULE)["main"]
    anchors, info = move_stats(positions, 113, 400, 5000, 12, CFG)
    assert info["anchors"] == 1 and info["coverage"] == 0
    assert not gap_spans(np.ones(400), anchors, 1, 5000, 12, CFG, RULE)["main"]


def test_drift():
    """A long gap with a large current change is not a stable gap."""
    raw = np.repeat([50.0, 70.0], 100)
    assert not gap_spans(raw, np.array([0, 198]), 10, 5000, 12, CFG, RULE)["loose"]


def test_frame_weights():
    """The partial last frame contributes its full integral."""
    row = SimpleNamespace(raw_samples=8, s_local=6, predicted_length_nt=1.5)
    mass, _, _ = frame_values(
        row,
        np.array([1.0, 0.5]),
        np.ones(2),
        {"poly_stride": 6, "s_local_clamp": [4, 60]},
    )
    mask = indicator([[38, 44], [42, 47]], 40, 48)
    assert len(mass) == 8 and mass[mask].sum() == pytest.approx(1.25)
    assert merge([[10, 30], [1, 4], [4, 11]]) == [[1, 30]]
    with pytest.raises(ValueError):
        merge([[12, 12]])


def test_recover():
    """Weak near-head search needs contrast. Missing evidence is not a prediction."""
    raw = np.ones(1200) * 80
    ev = Evidence(raw, 500, 1200, 5000, 10, CFG, RULE)
    assert ev.search() == []
    assert "grow8_far" not in continuity(ev, [], np.ones(700))
    raw[:500] = 100
    ev = Evidence(raw, 500, 1200, 5000, 10, CFG, RULE)
    assert ev.search()
    spans = continuity(ev, [], None)
    assert spans["researched"] and "veto_nt" not in spans
    ev = Evidence(raw, 1190, 1200, 5000, 10, CFG, RULE)
    assert not ev.search()


def test_impulse_challenge():
    """Recover noisy interruptions while stopping on a short shifted level."""
    trial = challenge(np.full(1000, 100.0), 0, 1000, 5000, 10)
    assert trial["noise_veto"] and trial["clean_veto"]
    assert not trial["step_veto"] and not trial["short_step_veto"]
    assert trial["short_step_8"] and not trial["noise_3"]


def test_bounds_and_monotonicity():
    """Preserve seeds and do not extend past the original candidate limits."""
    raw = np.repeat([90.0, 70.0, 120.0], [250, 500, 250])
    ev = Evidence(raw, 250, 1000, 5000, 10, CFG, RULE)
    seed = [[350, 500]]
    with pytest.raises(ValueError):
        ev.grow([[230, 380]], 8)
    spans = continuity(ev, seed, np.ones(750))
    assert (
        spans["original_nt"]
        <= spans["grow3_nt"]
        <= spans["grow8_nt"]
        <= spans["grow16_nt"]
    )
    assert spans["grow16_nt"] <= 500
    assert spans["veto_nt"] <= spans["grow8_nt"]
    assert spans["veto_far"] >= spans["grow8_far"]


def test_blind_level_calibration():
    """Exclude all held-out files from calibration, including extreme observations."""
    import pandas as pd
    from levels_p0 import assess, calibrate

    raw = pd.DataFrame(
        dict(
            file=[6, 6, 6, 8],
            pa=[50.0, 51.0, 52.0, 500.0],
            head_pa=[75.0, 75.0, 75.0, 75.0],
            level_scale_pa=[10.0] * 4,
        )
    )
    band = calibrate(raw)
    assert band == calibrate(raw.assign(nominal_length_nt=[10, 20, 30, 40]))
    assert band["pa"]["center"] == 51
    row = SimpleNamespace(fs=5000, start=100, end=1000)
    trace = np.repeat([75.0, 51.0, 99.0], [100, 700, 200])
    assert assess(trace, row, [(100, 139)], band)["duration"] == 0
    positive = assess(trace, row, [(100, 800)], band)
    assert positive["pa"] == 0 and np.isnan(positive["relative"])
    assert assess(trace, row, [(800, 1000)], band)["pa"] > 3


def test_equal_time_control():
    """For constant per-sample mass, the two discount schemes must coincide."""
    import pandas as pd
    from analysis_p0 import CROP, PRED, variants

    fields = {PRED: [8.0, 7.0, np.nan], "mass": [6.0, np.nan, np.nan]}
    for name in CFG["risk"]:
        fields[name + "_nt"] = [3.0, np.nan, np.nan]
        fields[name + "_fraction"] = [0.5, np.nan, np.nan]
    for name in CROP:
        fields[name + "_nt"] = [6.0, np.nan, np.nan]
        fields[name + "_far"] = [2.0, np.nan, np.nan]
    result, _ = variants(pd.DataFrame(fields))
    np.testing.assert_allclose(result.main_25, [7.25, 7, np.nan])
    np.testing.assert_allclose(result.main_25, result.uniform_main_25)
    np.testing.assert_allclose(result.guard_veto, [6.0, 7, np.nan])

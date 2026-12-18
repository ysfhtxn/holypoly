"""Synthetic checks for matched cohort and training diagnostic calculations."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import analysis
import learning
from ablate import split_effect
from transfer import key


def test_centres_no_target_or_missing_imputation():
    """The centre adjustment has no nominal-length input or fallback."""
    data = pd.DataFrame(
        dict(
            read_id=["a", "b", "c"],
            s_local=[9, 9, np.nan],
            log_sd=[0.15, 0.15, np.nan],
            original=[33, 33, np.nan],
            nominal_length_nt=[0, 60, 60],
            prediction_status=["ok", "ok", "failure"],
            failure_reason=["", "", "missing"],
        )
    )
    y = analysis.correct(data, 16, 25, np.array([4, 4, 4]), [4, 60])
    np.testing.assert_allclose(y.half[:2], [24.75] * 2)
    np.testing.assert_allclose(y.stable_run[:2], [19.8] * 2)
    np.testing.assert_allclose(y.half_matched[:2], [49.5] * 2)
    assert np.isnan(y.half.iloc[-1]) and y.failure_reason.iloc[-1] == "missing"
    assert key("uuid") == key("uuid") and key("other") != key("uuid")


def test_short_frame_fraction_and_conservation():
    """A one-sample overlap in a two-sample final frame gets half its integral."""
    g = np.array([1.0, 0.5])
    r = np.ones(2)
    got = analysis.integral(g, r, 15, 23, 18, 22, 6)
    np.testing.assert_allclose(got, [0.5, 0.75, 0.25])
    with pytest.raises(AssertionError):
        analysis.integral(g, r, 15, 23, 14, 20, 6)


def test_macro_uses_equal_length_weights_and_paired_qc(monkeypatch):
    """Replicating reads at a single length must not upweight that length."""
    monkeypatch.setattr(analysis, "NBOOT", 20)
    records = []
    for n in analysis.POS:
        for _ in range(300 if n == 20 else 25):
            err = 12 if n == 20 else 0
            records.append(
                dict(
                    nominal_length_nt=n,
                    prediction_status="ok",
                    seq_pass=True,
                    qc_pass=True,
                    **dict.fromkeys(analysis.ALL, n + err),
                )
            )
    df = pd.DataFrame(records)
    runs = dict.fromkeys(["A_fresh", "B_fresh", "B_old"], df)
    stats = pd.DataFrame(analysis.standardize(runs, np.random.default_rng(12)))
    part = stats[
        (stats.group == "macro") & (stats.field == "mae") & (stats.method == "original")
    ]
    assert part.query(
        "cohort=='A_fresh' and stage=='raw'"
    ).estimate.item() == pytest.approx(2, abs=1e-12)
    assert np.allclose(part[part.cohort.eq("B_minus_A")].estimate, 0)
    assert np.allclose(part[part.stage.eq("qc_minus_raw")].estimate, 0)


def test_training_attribution_and_paired_seeds(monkeypatch):
    """Product split sums to the prediction change and keeps reads as clusters."""
    g = np.array([0.2, 0.6, 0.7])
    r = np.array([0.8, 1.0, 1.1])
    a, b = split_effect(g, r, g + 0.1, r - 0.2, 12)
    assert a + b == pytest.approx(0.5 * (np.dot(g + 0.1, r - 0.2) - np.dot(g, r)))
    assert split_effect(g, r, g, r + 0.1, 12)[0] == 0
    monkeypatch.setattr(learning, "NBOOT", 80)
    data = np.array([-4, 1, 2, 6])
    draw = learning.paired_draws([data, -data], np.random.default_rng(10))
    assert draw["delta"] == draw["lo"] == draw["hi"] == 0


def test_high_group_inside_count_and_unresolved(monkeypatch, tmp_path):
    """Two inside-only high reads must count as two. Unknown platforms remain NA."""
    rows = []
    for i in range(3):
        rows.append(
            dict(
                read_id=str(i),
                nominal_length_nt=60,
                s_local=6,
                log_sd=0.1,
                external_speed=6,
                raw_samples=480,
                mean_q=30,
                platform="review",
                qc_pass=False,
                supported=int(i < 2),
                boundary="one_sided",
                left=0,
                right=480,
                start=0,
                end=480,
                original=80,
            )
        )
    monkeypatch.setattr(analysis, "ALL", ["original"])
    np.savez(
        tmp_path / "frames.npz",
        ids=np.array(list(map(str, range(340)))),
        counts=np.full(340, 80),
        gate=np.ones(340 * 80),
        rate=np.ones(340 * 80),
    )
    details, summary = analysis.sixty(tmp_path, {"B_old": pd.DataFrame(rows)})
    assert summary[0]["inside_high"] == 2 and summary[0]["unique"] == 2
    assert np.isnan(details.iloc[-1].outside)

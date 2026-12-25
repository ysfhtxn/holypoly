"""Deterministic CPU fixtures for Max/Union, fold isolation and paired stresses."""

import sys

import numpy as np
import pandas as pd
import pytest
from cohort import NT
from crossval import assign_folds, bootstrap, choose
from robustness import anchors
from speed_grid import candidates, grid, predict, weights
from validate_speed import ALL, evaluate, options

PLAN = dict(
    model_config=dict(s_local_clamp=[4, 60]),
    train_median=12.0,
    settings=dict(calibration=dict(sample_rate_hz=5000)),
)
PARAMS = (300.0, 500.0, 0.15)


def fixture():
    """Include true zero labels, missing evidence and one explicit failure call."""
    length = np.repeat([0, 100, 150], 20)
    rng = np.random.default_rng(42)
    data = pd.DataFrame(
        {
            NT: length,
            "label_source": "toy",
            "quality_tier": "test",
            "label_status": np.where(length == 0, "zero_nt", "poly_present"),
            "shared_status": np.where(length == 0, "zero_nt", "poly_present"),
            "speed_reliability": np.tile(["variable", "stable"], 30),
            "s_local": rng.uniform(8, 15, len(length)),
            "speed_log_sd": 0.15,
            "duration_ms": 400.0,
            "prediction_nt": np.maximum(0, length + rng.normal(0, 14, len(length))),
            "move_anomaly": np.nan,
            "uncertain_boundary": 1,
            "right_edge_unknown": 1,
        },
        index=pd.Index([f"sim{i}" for i in range(len(length))], name="read_id"),
    )
    data.loc["sim0", "shared_status"] = "failure"
    return data


def test_original_and_weights():
    """Default formulas, denominator clamps and routing without target labels."""
    df = fixture()
    result = predict(df, PLAN, PARAMS)
    without = df[["s_local", "duration_ms", "prediction_nt", "speed_log_sd"]]
    assert result.equals(predict(without, PLAN, PARAMS))
    w = weights(df.duration_ms, df.speed_log_sd, PARAMS)
    assert w["max"].eq(0.5).all() and w["union"].eq(0.75).all()
    assert np.allclose(result["max"], df.prediction_nt * np.sqrt(df.s_local / 12))
    assert np.allclose(result["union"], df.prediction_nt * (df.s_local / 12) ** 0.75)
    assert np.allclose(
        predict(df.assign(s_local=1), PLAN, PARAMS).local, df.prediction_nt
    )
    with pytest.raises(ValueError, match="grid"):
        grid(PARAMS[:2], 0.15, 120, 0.025)


def test_folds_and_pairing():
    """Changing a held-out target must never change the selected parameters."""
    df = fixture()
    folds = assign_folds(df, 8)
    assert np.array_equal(folds, assign_folds(df, 8))
    assert np.array_equal(np.bincount(folds), np.full(5, 12))
    sweep = grid(PARAMS[:2], 0.15, 50, 0.025)
    values, config = candidates(df, PLAN, sweep)
    for fold in range(5):
        train = folds != fold
        y = df[NT].to_numpy().copy()
        first = choose(y, values, config, train, "union")
        y[~train] += 500
        assert first == choose(y, values, config, train, "union")
    prediction = predict(df, PLAN, PARAMS)
    prediction["union"] = prediction["max"]
    interval = bootstrap(df, prediction, 100, 8)
    assert interval.equals(bootstrap(df, prediction, 100, 8))
    diff = interval[interval.reference.eq("max")]
    assert (
        (diff[["gain_pp_lo", "gain_pp_hi", "ae_gain_nt_lo", "ae_gain_nt_hi"]] == 0)
        .all()
        .all()
    )
    with pytest.raises(ValueError, match="invalid strata"):
        assign_folds(pd.concat([df, df]), 8)


def test_all_stages(tmp_path):
    """Test fixed and recalculated time weights on the same two signal probes."""
    rows = fixture()
    panel = rows.iloc[-2:]
    extreme = panel.iloc[:1][[NT, "prediction_nt"]]
    obs = panel.reset_index()[["read_id", NT]].assign(
        condition="shift_ms_-20",
        original_nt=panel.prediction_nt.to_numpy(),
        prediction_nt=panel.prediction_nt.to_numpy() + 5,
        valid_samples=2100,
        original_status="poly_present",
        shared_status="poly_present",
        shift_samples=-100,
        shift_ms=-20,
        stage="p2",
        delta_nt=5,
        reason="",
    )
    anchors(obs, rows, panel.index, PLAN, "p2")
    with pytest.raises(ValueError, match="unmatched"):
        anchors(obs.assign(original_nt=0), rows, panel.index, PLAN, "p2")
    sweep = grid(PARAMS[:2], 0.15, 50, 0.025)
    evaluate(ALL, rows, (panel, obs, extreme), PARAMS, sweep, 100, 8, PLAN, tmp_path)

    def read(name):
        """Open only toy outputs."""
        return pd.read_csv(tmp_path / (name + ".tsv"), sep="\t")

    for stage in ALL:
        assert len(read(stage + "_summary")) > 0
    assert len(read("p1_summary").query("group=='all'")) == 18
    assert len(read("p2_summary").query("group=='all'")) == 10
    assert len(read("p3_folds")) == 20
    assert read("p3_reads").read_id.nunique() == len(rows)
    assert read("p3_summary").query("group=='all'").failure.eq(1).all()
    assert len(read("p4_reads")) == 80
    assert "unknown" in read("p4_summary").value.values
    assert len(read("p5_extremes")) == 1
    changes = read("p5_reads")
    assert changes.query("arm=='local'").delta_nt.eq(5).all()
    assert changes.query("arm=='union'").weight_shift_nt.ne(0).all()


def test_cli(monkeypatch):
    """Reject path traversal and simultaneous preflight and write requests."""
    cmd = ["validate_speed.py", "all", "--source", "example", "--name", "toy"]
    monkeypatch.setattr(sys, "argv", cmd)
    args, stages = options()
    assert stages == ALL and not args.run
    for extra in (["--run", "--dry-run"], ["--name", "../x"], ["--bootstrap", "0"]):
        monkeypatch.setattr(sys, "argv", cmd + extra)
        with pytest.raises(SystemExit):
            options()

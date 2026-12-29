"""Synthetic CPU checks for the V5-J CLI, fold exclusions and frozen probes."""

import sys
from types import SimpleNamespace

import experiment_j as cli
import i_signals
import i_speed
import j_folds
import j_probes
import j_speed
import numpy as np
import pandas as pd
import pytest
import test_response_h as previous_h
import test_saturation_f as previous_f
import test_speed_i as previous_i
import torch
from cohort import FILE, NT, read_json, sha
from d_metrics import detector
from j_folds import LOFO, LOLO, STRICT


def fixture():
    """Make a panel with long and short controls and two reliability strata."""
    rows = previous_i.fixture().assign(
        speed_reliability=["stable", "variable", "stable", "variable"] * 3,
        s_original=11.0,
        speed_log_sd=0.12,
        reliability_weight=0.25,
        raw_duration_ms=370.0,
        gate_fraction=0.9,
        has_platform=True,
        head_fallback=False,
        move_anomaly=np.nan,
        internal_interruption=False,
        uncertain_boundary=True,
        platform_coverage=0.6,
        platform_samples=850,
        platform_nt=90.0,
    )
    rows.loc["x2", ["s_used", "valid_frames"]] = [15.0, 304]
    rows["nt_per_unit"] = 6 / rows.s_used
    rows["predicted_nt"] = rows.gate_sum * rows.nt_per_unit
    return rows


def test_cli(monkeypatch):
    """All stage groups default to preflight and invalid combinations fail."""
    common = ["--source", "old", "--name", "new"]
    for mode in (*cli.MODES, *cli.PRIORITIES):
        monkeypatch.setattr(sys, "argv", ["j", mode, *common])
        args, stages = cli.options()
        assert not args.run and stages == cli.MODES.get(mode, (mode,))
    for extra in (
        ["--source", ".."],
        ["--name", "a/b"],
        ["--run", "--dry-run"],
        ["--smoke"],
    ):
        monkeypatch.setattr(sys, "argv", ["j", "cpu", *common, *extra])
        with pytest.raises(SystemExit):
            cli.options()


@pytest.mark.parametrize("protocol", [LOLO, LOFO, STRICT])
def test_exclusions(protocol):
    """No held positive length or held file enters the corresponding calibration."""
    rows = fixture()
    rows.loc["x1", "failure"] = True
    count = np.zeros(len(rows), int)
    for fit, held, info in j_folds.folds(rows, protocol):
        count += held
        assert not rows.loc[fit, "failure"].any()
        assert not (fit & held).any()
        if protocol != LOFO:
            assert info["held_length_nt"] not in rows.loc[fit, NT].values
        if protocol != LOLO:
            assert info["held_file"] not in rows.loc[fit, FILE].values
    assert np.array_equal(count, (rows[NT].to_numpy() > 0) | (protocol == LOFO))


def test_speed():
    """Match V5-I references and check bounded shrinkage for both directions."""
    rows = fixture()
    for method, stage in (("step", "p0"), ("ramp", "p1")):
        prior, _, _ = i_speed.select(rows, stage, 12.0)
        values, _ = j_speed.calibrate(rows, 12.0, LOFO, method)
        assert values.policy.equals(prior.policy)
        assert np.allclose(values.estimate_nt, prior.estimate_nt)
    _, w, _, v = j_speed.candidates(rows, 12.0, "no_increase")
    assert not w[:, 2].any() and (v <= rows.predicted_nt.to_numpy() + 1e-9).all()
    _, w, _, _ = j_speed.candidates(rows, 12.0, "reliability")
    assert w.max() == 0.75
    values, folds = j_speed.calibrate(rows, 12.0, STRICT, "stratified")
    assert len(values) == 9 and folds.fallback.any()
    assert (values.loc[values[NT] == 100, "policy"] != "").all()


def test_probes():
    """Ridge predictions are continuous and strict calibration omits both groups."""
    rows = fixture()
    rng = np.random.default_rng(1729)
    x = rng.normal(size=(len(rows), len(i_signals.LAYERS), 4))
    x[:, 0, 0] = rows[NT].eq(0).to_numpy() * 100.0
    rows.loc["x5", "failure"] = True
    job = SimpleNamespace(natural=rows, stages=("p3", "p4"))
    tables = j_probes.probe_tables(job, x)
    p3 = tables["p3_reads"]
    p4 = tables["p4_reads"]
    paired = tables["p4_vs_duration"]
    assert "duration_nt+T01+T18" in paired.method.values
    control = paired[paired.method.eq("duration_nt")]
    assert control.gained.eq(0).all() and control.lost.eq(0).all()
    assert control.mean_abs_gain_nt.eq(0).all()
    valid = ~rows.failure
    expected = detector(rows.loc[valid], x[valid, 0, :], 150)
    observed = p3[p3.method.eq("T01") & p3.protocol.eq(LOFO)].set_index("read_id")
    assert observed.loc[expected.index, "called_zero"].equals(
        expected.early_status.eq("zero_nt")
    )
    assert not p3.loc[p3.failure, "called_zero"].any()
    assert p4.loc[p4.failure, "estimate_nt"].isna().all()
    assert set(p4.method) >= {"D4", "frames", "duration_raw", "duration_nt", "T01+T18"}
    assert (p4[NT] > 0).all()
    assert (p4.loc[p4.method == "T01+T18", "estimate_nt"].dropna() % 1 != 0).any()
    # Perturb only the union excluded from the strict calibration for x2.
    excluded = (rows[NT].eq(100) | rows[FILE].eq("a")) & (rows.index != "x2")
    x[excluded] *= 1e3
    repeat = j_probes.probe_tables(job, x)
    for stage, field in (("p3_reads", "threshold"), ("p4_reads", "estimate_nt")):
        frame = tables[stage]
        target = frame.protocol.eq(STRICT) & frame.read_id.eq("x2")
        assert np.allclose(frame.loc[target, field], repeat[stage].loc[target, field])


def test_kernel():
    """Recover the primal linear ridge fit with fit-only scale and intercept."""
    x = np.random.default_rng(41).normal(size=(20, 4))
    fit = np.arange(20) < 12
    held = ~fit
    train, test = j_probes.centered_kernel(x @ x.T, fit, held)
    y = np.arange(12, dtype=float) - 5.5
    z = (x - x[fit].mean(0)) / np.sqrt(x[fit].var(0).sum())
    dual = test @ np.linalg.solve(train + np.eye(12), y)
    primal = z[held] @ np.linalg.solve(z[fit].T @ z[fit] + np.eye(4), z[fit].T @ y)
    assert np.allclose(dual, primal)


def test_replay(tmp_path, monkeypatch):
    """Use the miniature 18-layer CPU checkpoint and two synthetic signal chunks."""
    monkeypatch.setattr(previous_f, "tiny", previous_h.tiny)
    job = previous_f.tiny_job(tmp_path, monkeypatch)
    job.natural = job.panel
    job.scan = i_signals.selection(SimpleNamespace(natural=job.natural))
    job.plan["batch"] = 2
    vectors = j_probes.extract(job, i_signals.signals(job), torch.device("cpu"))
    assert (
        vectors.shape[:2] == (2, len(i_signals.LAYERS)) and np.isfinite(vectors).all()
    )


def test_cpu(tmp_path, monkeypatch):
    """Exercise all table stages, preserve failures and verify fresh output receipts."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    rows = fixture()
    rows.loc["x1", "failure"] = True
    path = tmp_path / "early_features.npz"
    np.savez(
        path,
        read_ids=rows.index.to_numpy(str),
        transformer_1=rows[NT].eq(0).to_numpy(float)[:, None],
    )
    job = SimpleNamespace(
        scores=rows,
        plan=dict(train_median=12.0, training_seed=5),
        prior={s: i_speed.select(rows, s, 12.0)[0] for s in ("p0", "p1")},
        early_source=(tmp_path, dict(sha256={path.name: sha(path)})),
        head={},
        source=tmp_path,
        source_hash="toy",
        stages=cli.CPU,
        out=tmp_path / "out",
        models=(),
        started=cli.utc(),
        endpoints={},
    )
    args = SimpleNamespace(smoke=False, config=cli.HERE / "run.sh")
    cli.execute(job, args)
    done = read_json(job.out / "complete.json")
    assert all(sha(job.out / k) == v for k, v in done["sha256"].items())
    data = pd.read_csv(job.out / "p5_reads.tsv", sep="\t")
    assert len(data) == (12 + 9) * len(j_speed.METHODS)
    assert data.loc[data.failure, "estimate_nt"].isna().all()
    assert data.loc[data[NT] == 0, "estimate_nt"].eq(0).all()
    controls = pd.read_csv(job.out / "p2_summary.tsv", sep="\t")
    assert controls.loc[controls.cohort.eq("long_20_100"), "n"].tolist() == [1, 1]
    assert not (job.out / "cache").exists()
    with pytest.raises(FileExistsError):
        cli.execute(job, args)
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="changed result"):
        cli.load_early(job)

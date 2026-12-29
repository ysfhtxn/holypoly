"""Synthetic CPU checks of V5-I timing, raw windows and seven frozen probes."""

import sys
from types import SimpleNamespace

import experiment_i as cli
import g_metrics
import h_replay
import i_layers
import i_signals
import i_speed
import numpy as np
import pandas as pd
import pytest
import test_response_h as prior_h
import test_saturation_f as prior_f
import torch
from cohort import FILE, NT, read_json, sha
from e_replay import restore
from timing import METHODS


def test_cli(monkeypatch):
    """Check all advertised entry points and reject ambiguous requests."""
    common = ["--source", "source", "--name", "new"]
    for mode in (*cli.MODES, *cli.PRIORITIES):
        monkeypatch.setattr(sys, "argv", ["i", mode, *common])
        args, stages = cli.options()
        assert not args.run and stages == cli.MODES.get(mode, (mode,))
    for extra in (
        ["--source", ".."],
        ["--name", "x/y"],
        ["--smoke"],
        ["--dry-run", "--run"],
    ):
        monkeypatch.setattr(sys, "argv", ["i", "tables", *common, *extra])
        with pytest.raises(SystemExit):
            cli.options()


def fixture():
    """Return three files with positive and negative nominal controls."""
    rows = pd.DataFrame(
        dict(
            pod5_file_id=np.repeat(list("abc"), 4),
            nominal_length_nt=[0, 20, 100, 150] * 3,
            quality_tier="toy",
            focus=False,
            valid_frames=[100, 110, 300, 330] * 3,
            gate_sum=[80, 40, 200, 300] * 3,
            s_used=10.0,
            alpha=1.0,
            failure=False,
            failure_reason="",
            shared_zero=False,
            early_zero=[True, False, False, False] * 3,
            position=np.arange(12),
        ),
        index=pd.Index([f"x{k}" for k in range(12)], name="read_id"),
    )
    rows["predicted_nt"] = rows.gate_sum * 6 / rows.s_used
    rows["combined_nt"] = rows.predicted_nt.mask(rows.early_zero, 0)
    return rows


def test_calibration():
    """Changing targets on one file cannot change its policy, calls or estimates."""
    rows = fixture()
    other = rows.copy()
    held = rows[FILE].eq("a")
    other.loc[held, NT] = [20, 0, 150, 100]
    for stage in ("p0", "p1"):
        a, fold, grid = i_speed.select(rows, stage, 12.0)
        b, _, _ = i_speed.select(other, stage, 12.0)
        assert a.loc[held, "policy"].equals(b.loc[held, "policy"])
        assert a.loc[held, "estimate_nt"].equals(b.loc[held, "estimate_nt"])
        assert grid.selected_folds.sum() == 3 and fold.calibration_n.eq(6).all()
        assert a.speed.between(10, 12.0001).all()
    frames = np.array([288, 319, 320, 352])
    assert i_speed.weights(frames, 320, 0, 1).tolist() == [0, 0, 1, 1]
    assert np.allclose(i_speed.weights(frames, 320, 32, 1), [0, 31 / 64, 0.5, 1])
    x = rows[NT].to_numpy()[:, None]
    for key in ["called_zero", "positive_nt", "threshold"]:
        a = i_layers.probe(rows, x, "T01")
        b = i_layers.probe(other, x, "T01")
        assert a.loc[held.to_numpy(), key].equals(b.loc[held.to_numpy(), key])


def test_sampling():
    """Whole shuffled validation batches are nested and independent of predictions."""
    rows = pd.DataFrame(
        {NT: np.repeat([0, 20, 150], 24), FILE: ["a", "b"] * 36, "s_used": 12.0}
    )
    plan = dict(training_seed=41, batch=2)
    full = i_signals.natural_batches(rows, plan, False)
    small = i_signals.natural_batches(rows, plan, True)
    assert full.groupby(NT).size().eq(16).all() and len(small) == 6
    assert small.index.isin(full.index).all()
    assert full.index.equals(i_signals.natural_batches(rows, plan, False).index)
    assert (full.position.to_numpy().reshape(-1, 2)[:, 0] % 2 == 0).all()


def test_archive_only(tmp_path, monkeypatch):
    """No GPU, signal or weights are needed for the three table-only stages."""
    rows = fixture()
    rows.loc["x1", ["failure", "combined_nt"]] = [True, np.nan]
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    job = SimpleNamespace(
        out=tmp_path / "new",
        started=cli.utc(),
        models=(),
        source=tmp_path,
        source_hash="toy",
        head={},
        plan=dict(training_seed=2, train_median=12.0),
        scores=rows,
        stages=cli.TABLES,
        endpoints={},
    )
    args = SimpleNamespace(smoke=False, config=cli.HERE / "run.sh")
    cli.execute(job, args)
    done = read_json(job.out / "complete.json")
    assert all(sha(job.out / k) == v for k, v in done["sha256"].items())
    grid = pd.read_csv(job.out / "p5_reads.tsv", sep="\t")
    assert (
        len(grid) == 12 * len(rows)
        and grid.loc[grid.failure, "estimate_nt"].isna().all()
    )
    native = grid[(grid.policy == "native") & (grid.readout == "early")]
    assert np.allclose(native.estimate_nt, rows.combined_nt, equal_nan=True)
    assert not (job.out / "cache").exists()
    with pytest.raises(FileExistsError):
        cli.execute(job, args)


def test_boundaries():
    """Preserve half-open coordinates, unavailable windows and frame rounding."""
    long = (
        fixture()
        .query("nominal_length_nt==150")
        .assign(
            focus=True,
            valid_frames=[200, 300, 280],
            gate_sum=[199.0, 300.0, 250.0],
            at_read_end=True,
            always_limited=[True, False, False],
            unit_hit=[False, True, False],
            unit_alpha_nt=[99.5, 150.0, 125.0],
            chunk_start_sample=[20, 400, 400],
            sample_rate_hz=5000,
            right_edge_unknown=True,
            uncertain_boundary=True,
            raw_duration_ms=240.0,
            raw_gap_ms=0.0,
            platform_coverage=1.0,
            gate_fraction=1.0,
        )
    )
    long["chunk_end_sample"] = long.chunk_start_sample + long.valid_frames * 6 - 1
    long["platform_samples"] = long.valid_frames * 6 - 1
    long["matching_spans"] = [
        str([[r.chunk_start_sample, r.chunk_end_sample]]) for r in long.itertuples()
    ]
    terms = pd.concat(
        [
            long.assign(
                method=k,
                usable=True,
                speed=12.0,
                scale="unit",
                open_nt=long.valid_frames / 2,
                fixed_nt=long.gate_sum / 2,
                limited=long.valid_frames.lt(280),
            )
            for k in METHODS
        ]
    ).reset_index()
    cases, timing = i_signals.cases_for(long, terms, False)
    raw = {
        r.Index: (0, np.arange(r.chunk_end_sample, dtype=np.float32))
        for r in cases.itertuples()
    }
    tables = i_signals.boundaries(SimpleNamespace(cases=cases, timing=timing), raw)
    windows = tables["p2_windows"]
    assert len(windows) == 36 and (~windows.supported).sum() == 3
    assert windows.loc[windows.window.eq("center"), "distribution_gap_z"].eq(0).all()
    assert tables["p2_reads"].min_gap_samples.tolist() == [481, 0, 1]
    with pytest.raises(ValueError, match="incomplete"):
        i_signals.cases_for(long, terms.iloc[1:], False)


def test_pooled():
    """Mean pooling includes the last odd frame and masks the padded suffix."""
    tensor = torch.tensor([[[1.0], [3.0], [200.0]], [[4.0], [40.0], [400.0]]])
    x = i_layers.pooled({"transformer_04": tensor}, np.array([3, 2]), 4)
    assert x.flatten().tolist() == [2.0, 4.0]


def test_replay(tmp_path, monkeypatch):
    """Anchor synthetic V5-H donors and exercise signal union and D4 probes."""
    monkeypatch.setattr(prior_f, "tiny", prior_h.tiny)
    job = prior_f.tiny_job(tmp_path, monkeypatch)
    del job.cases  # V5-F timing fixture still uses the original unshifted chunks.
    job.stages = ("p3", "p4")
    job.models = ("d4",)
    with np.load(tmp_path / "cache" / "cache.npz") as data:
        x = data["signal"]
    rng = np.random.default_rng(99)
    raw = np.r_[rng.normal(size=1200), x[:1199], rng.normal(size=1200), x[1199:]]
    path = tmp_path / "cache" / "signals.npz"
    np.savez(
        path,
        signal=np.tile(raw.astype(np.float32), 2),
        read_ids=["x", "y", "u", "v"],
        offsets=[0, 2399, 4799, 7198, 9598],
    )
    job.entries = [dict(name=path.name, sha256=sha(path), path="toy", count=4)]
    frame = job.panel.assign(
        chunk_start_sample=1200,
        chunk_end_sample=[2399, 2400],
        matching_spans=["[[1200,2399]]", "[[1200,2400]]"],
        position=[0, 1],
    )
    donors = frame.assign(head_start_sample=300, p3_reason=["", "short"])
    job.panel = g_metrics.design(frame, donors, 3600)
    controls = frame.rename(index={"x": "u", "y": "v"}).assign(nominal_length_nt=0)
    job.natural = pd.concat([frame, controls]).assign(failure=False, position=range(4))
    job.scan = i_signals.selection(job)
    assert len(job.scan) == 4 and job.scan.loc["x", "chunk_start_sample"] == 300
    signals = i_signals.signals(job)
    cpu = torch.device("cpu")
    model = restore(job, "d4", cpu)
    inputs = i_layers.inputs(job.panel, signals, 3600)
    heads = np.zeros((2, 576), np.float32)
    heads[0] = raw[300:876]
    with torch.no_grad():
        speed, _ = i_layers.native(model, job.panel, inputs, cpu, False)
        items = [
            rec
            for n in i_signals.DOSES
            for rec in h_replay.sweep(model, job.panel, inputs, heads, speed, n)
        ]
    job.controls = pd.DataFrame(items).set_index(["read_id", "frames"])
    job.natural[FILE] = ["a", "b", "a", "b"]
    tables = i_layers.replay(job, signals, cpu)
    assert len(tables["p3_reads"]) == 56 and tables["p3_summary"].used.eq(1).all()
    assert len(tables["p4_summary"]) == 9 and tables["p4_summary"].n.eq(4).all()
    assert (
        tables["p3_summary"].query("frames==96").platform_duration_gap.abs().max()
        < 1e-6
    )
    job.controls["head_nt"] += 10
    with pytest.raises(ValueError, match="donor replay"):
        list(i_layers.contrast(job, model, job.panel, signals, cpu))

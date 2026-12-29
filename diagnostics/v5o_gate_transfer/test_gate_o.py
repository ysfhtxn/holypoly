"""Synthetic V5-O checks. No real checkpoints, CRF training or signal files."""

import sys
from types import SimpleNamespace

import experiment_o as cli
import n_training as training
import numpy as np
import o_metrics as metrics
import o_replay as replay
import pandas as pd
import pytest
import torch
from cohort import NT, read_json, sha
from test_frozen_n import CPU, fixture

from holypoly.training.losses import PolyAuxiliaryLoss, PolyLossWeights


def example(tmp_path):
    """Extend N's synthetic two-read panel with a long-read boundary audit."""
    job, model, batch, shared, stream, reader, near = fixture(tmp_path)
    job.stages = cli.PRIORITIES
    job.models = metrics.BASES
    job.frames = True
    job.arms = metrics.rate_specs()
    job.meta = {"steps": 512}
    job.plan.update(
        gate_cut=0.5, train_median=12.0, settings={"chunk_size_samples": 2400}
    )
    job.nearest = job.refs["d4"].assign(
        rate_beta=0.10, s_nearest2=pd.Series(near), model=metrics.BEST
    )
    job.audit = pd.DataFrame(
        dict(
            cohort=metrics.FOCUS,
            candidate_ms=240.0,
            speed_log_sd=0.1,
            has_platform=False,
            platform_coverage=0.0,
            right_edge_unknown=np.nan,
            uncertain_boundary=True,
            internal_interruption=False,
            move_anomaly=False,
            multiple_platforms=False,
            cross_head_platform=False,
            endpoint="unknown",
            available_right_samples=0,
            left_gap_samples=np.nan,
            right_gap_samples=np.nan,
            internal_gap_samples=np.nan,
        ),
        index=job.full.index[-1:],
    )
    return job, model, batch, shared, stream, reader, near


def test_cli(monkeypatch):
    """All six stages default to preflight and only P4 permits a step budget."""
    common = ["--source", "v5n", "--name", "v5o"]
    for stage in (*cli.PRIORITIES, *cli.GROUPS):
        monkeypatch.setattr(sys, "argv", ["run", stage, *common])
        args, stages = cli.options()
        assert not args.run and stages == cli.GROUPS.get(stage, (stage,))
    assert set(cli.GROUPS["cpu"] + cli.GROUPS["gate"] + ("p4",)) == set(cli.PRIORITIES)
    for stage, extra in (
        ("all", ["--name", ".."]),
        ("all", ["--source", "a/b"]),
        ("all", ["--run", "--dry-run"]),
        ("p4", ["--smoke", "--steps", "128"]),
        ("p4", ["--steps", "1024"]),
        ("gate", ["--steps", "512"]),
        ("cpu", ["--smoke"]),
    ):
        monkeypatch.setattr(sys, "argv", ["run", stage, *common, *extra])
        with pytest.raises(SystemExit):
            cli.options()


def test_onset():
    """Use the window start, not its end or the first individual low frame."""
    g = np.r_[np.ones(16), np.zeros(16)]
    assert metrics.onset(g, 0.5, 0.5) == (16, 8.0)
    assert metrics.onset(np.r_[np.ones(40), np.zeros(20)], 1, 0.5) == (33, 33.0)
    for gate in (np.ones(55), np.zeros(50), g[:-1]):
        assert np.isnan(metrics.onset(gate, 1, 0.5)).all()


def read(path, key):
    """Load a small synthetic report."""
    return pd.read_csv(path / f"{key}.tsv", sep="\t")


def test_paired_windows(tmp_path):
    """Both Gates share the duration axis including reads with no low window."""
    job, *_ = example(tmp_path)
    rows = job.refs["d4"]
    job.refs["d4"] = rows.assign(s_used=6.0, alpha=1.0)
    job.refs["d10"] = rows.assign(s_used=6.0, alpha=1.0)
    gates = dict(d4=np.ones(365), d10=np.r_[np.ones(100), np.zeros(65), np.ones(200)])
    metrics.spatial(job, gates)
    bins = read(tmp_path, "p0_reads")
    assert bins.frames.sum() == 365 and bins.end_sample.iloc[9] == 989
    events = read(tmp_path, "p1_reads")
    assert (
        events.event.sum() == 1
        and events.loc[events.event, "accumulated_nt"].item() == 93
    )
    assert events.loc[~events.event, "accumulated_nt"].isna().all()
    deltas = read(tmp_path, "p1_matched_windows")
    controls = deltas[deltas[NT].eq(60)]
    assert controls.delta_change.tolist() == [0, -1, 0]
    for frame in job.refs.values():
        frame["s_used"] = 20
    job.stages = ("p1",)
    job.out = tmp_path / "short"
    job.out.mkdir()
    metrics.spatial(job, gates)
    assert read(job.out, "p1_windows").empty
    assert read(job.out, "p1_matched_windows").empty


def test_gate_swaps_and_guards(tmp_path):
    """Retain alpha, status, failure and speed of the recipient on a Gate swap."""
    job, *_ = example(tmp_path)
    job.refs["d4"] = job.refs["d4"].assign(
        alpha=1.25,
        status=["zero_nt", "failure"],
        shared_status=["poly_present", "failure"],
        s_used=10.0,
        combined_nt=[0, np.nan],
    )
    job.refs["d10"]["gate_sum"] = [10.0, 100.0]
    metrics.swaps(job)
    df = read(tmp_path, "p2_reads")
    swapped = df[df.model.eq("d4_gate_from_d10")]
    assert swapped.predicted_nt.tolist() == [7.5, 75]
    assert swapped.combined_nt.iloc[0] == 0 and np.isnan(swapped.combined_nt.iloc[1])
    assert swapped.status.tolist() == ["zero_nt", "failure"]
    job.refs["d10"] = job.refs["d10"].iloc[::-1]
    with pytest.raises(ValueError, match="unpaired"):
        metrics.swaps(job)
    with pytest.raises(ValueError, match="invalid Gate"):
        metrics.validate_frames(job.full, {"d4": np.zeros(366)})


def test_zero_cost(tmp_path):
    """Opening background Gates can cost a raw hit while early zero stays fixed."""
    job, *_ = example(tmp_path)
    for base, frame in job.refs.items():
        job.refs[base] = frame.assign(
            nominal_length_nt=[0, 150],
            label_status=["zero_nt", "poly_present"],
            shared_status="poly_present",
            early_status=["zero_nt", "poly_present"],
            status=["zero_nt", "poly_present"],
            predicted_nt=[4.125, 50.0],
            constant_rate_nt=[4.125, 50.0],
            combined_nt=[0.0, 50.0],
            gate_sum=[8.25, 100.0],
            alpha=1.0,
            s_used=12.0,
        )
    gate = np.repeat([0.05, 0.5], [165, 200])
    metrics.soften(job, dict(d4=gate, d10=gate))
    stats = read(tmp_path, "p3_overview")
    zero = stats[stats.group.eq("nt_0") & stats.model.eq("d4_floor_20")]
    assert zero.lost10.tolist() == [1, 0]
    assert zero.nominal_bias.tolist() == pytest.approx([16.5, 0])
    blend = stats[stats.group.eq("nt_0") & stats.model.eq("d4_blend_20")]
    assert blend.nominal_bias.tolist() == pytest.approx([19.8, 0])


def test_same_budget_control(tmp_path):
    """Compare the 10 percent reference directly only when step counts match."""
    job, *_ = example(tmp_path)
    job.smoke = False
    job.steps = job.meta["steps"]
    scores = {"d4": job.refs["d4"]}
    for tag, spec in job.arms.items():
        scores[tag] = job.nearest.assign(
            model=tag,
            rate_beta=spec["rate_beta"],
            predicted_nt=job.nearest.predicted_nt + [0, 0.03],
        )
    metrics.rate_report(job, scores)
    control = read(tmp_path, "p4_control_replay").iloc[0]
    assert control.above_001_nt == 1 and control.max_delta_nt == pytest.approx(0.03)
    stats = read(tmp_path, "p4_summary")
    assert set(stats[stats.reference.eq(metrics.BEST)].model) == set(job.arms) - {
        metrics.BEST
    }


def test_ceiling(tmp_path):
    """Quantify only grid deficit, with missing boundary evidence kept separate."""
    job, *_ = example(tmp_path)
    job.refs["d4"] = job.refs["d4"].assign(
        alpha=1.0, s_used=12.0, constant_rate_nt=90.0
    )
    metrics.audit_long(job)
    row = read(tmp_path, "p5_focus").iloc[0]
    assert row.deficit == "short_even_at_median"
    assert row.open_max_used_nt == pytest.approx(110.0)
    assert row.extra_grid_samples == 55 * 6
    assert row.extra_grid_ms == pytest.approx(66)
    stats = read(tmp_path, "p5_summary").iloc[0]
    assert stats.right_edge_unknown_missing == stats.insufficient_right_room == 1
    assert stats.internal_interruption_yes == stats.right_edge_unknown_yes == 0
    job.audit["cohort"] = "other_150"
    with pytest.raises(ValueError, match="historical short"):
        metrics.audit_long(job)


def test_without_training(tmp_path, monkeypatch):
    """Replay both endpoints with only synthetic validation chunks."""
    job, model, batch, *_ = example(tmp_path)
    job.arms = {}
    job.entries = []
    job.src = tmp_path
    monkeypatch.setattr(
        replay, "cached_chunks", lambda *a: batch.signal[:, 0, :].numpy()
    )
    monkeypatch.setattr(replay, "restore", lambda *a: model)
    gates, scores = replay.replay(job, CPU)
    assert not scores and np.array_equal(gates["d4"], gates["d10"])
    assert not model.length_head._forward_hooks
    job.refs["d10"]["gate_sum"] += 1.0
    with pytest.raises(ValueError, match="Gate sum drift"):
        replay.replay(job, CPU)


def test_full_pipeline(tmp_path, monkeypatch):
    """Exercise a shared replay and six reports using one toy gradient per arm."""
    job, model, batch, shared, stream, reader, near = example(tmp_path)
    job.out = tmp_path / "new"
    job.root = job.source = tmp_path
    (tmp_path / "complete.json").write_text("{}")
    args = SimpleNamespace(config=tmp_path / "complete.json")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(cli, "setup", lambda *a: CPU)
    monkeypatch.setattr(replay, "train_inputs", lambda j: (reader, stream, near))
    monkeypatch.setattr(replay, "restore", lambda *a: model)
    trained = []

    def fit(j, base, m, s, arms, *unused):
        """Update only the four D4 projections without external inputs."""
        trained.append(base)
        assert m is model and not m.length_head._forward_hooks
        criterion = PolyAuxiliaryLoss(PolyLossWeights(**j.endpoints[base]["loss"]))
        for arm in arms.values():
            training.fit_step(
                arm, shared, batch, criterion, 2.0, torch.tensor(0.2), 0.1
            )
        training.save_rates(j, base, s, arms)

    monkeypatch.setattr(replay, "fit", fit)
    cli.execute(job, args)
    assert trained == ["d4"] and all(p.grad is None for p in model.parameters())
    assert not model.length_head._forward_hooks
    assert len(list(job.out.glob("*/rate.pt"))) == 4
    assert {s["rate_beta"] for s in job.arms.values()} == {0.1, 0.125, 0.15, 0.20}
    assert read_json(job.out / "d10_replay.json")["reads"] == 2
    with np.load(job.out / "gates.npz", allow_pickle=False) as f:
        assert f["offsets"].tolist() == [0, 165, 365]
        assert np.array_equal(f["d4"], f["d10"]) and len(f["d4"]) == 365
    assert len(read(job.out, "p3_reads")) == 28
    assert len(read(job.out, "p4_reads")) == 10
    assert len(read(job.out, "p4_vs_b100")) == 9
    assert not (job.out / "p4_control_replay.tsv").exists()
    receipt = read_json(job.out / "complete.json")
    assert receipt["stages"] == list(cli.PRIORITIES)
    for name, digest in receipt["sha256"].items():
        assert sha(job.out / name) == digest
    with pytest.raises(FileExistsError):
        cli.execute(job, args)

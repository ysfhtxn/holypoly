"""V5-P synthetic controls without external signals, weights or GPU access."""

import json
import sys
from types import SimpleNamespace

import experiment_p as cli
import n_training as training
import numpy as np
import p_metrics as m
import p_replay as replay
import pandas as pd
import pytest
import torch
from cohort import LABEL, NT, read_json, sha
from test_frozen_n import CPU, fixture


def panel(tmp_path):
    """Two files, both with eligible positives and odd-length validation chunks."""
    ids = pd.Index(["a", "b", "c", "d", "e", "f"], name="read_id")
    counts = np.array([3, 4, 5, 4, 4, 4])
    odd_pattern = np.asarray(
        [1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0],
        np.float32,
    )
    gates = {"d10": odd_pattern, "d4": np.ones(len(odd_pattern), np.float32)}
    refs = {}
    for base, gate in gates.items():
        mass = np.add.reduceat(gate, np.r_[0, counts.cumsum()[:-1]])
        data = pd.DataFrame(
            dict(
                nominal_length_nt=[20, 0, 150, 100, 150, 40],
                model=base,
                pod5_file_id=["x"] * 3 + ["y"] * 3,
                label_source=LABEL,
                label_status=["poly_present", "zero_nt"] + ["poly_present"] * 4,
                chunk_start_sample=0,
                chunk_end_sample=counts * 6,
                quality_tier="tier_2",
                speed_reliability="stable",
                focus=[False, False, True, False, False, False],
                status=[
                    "poly_present",
                    "zero_nt",
                    "poly_present",
                    "poly_present",
                    "poly_present",
                    "failure",
                ],
                shared_status=["poly_present"] * 5 + ["failure"],
                failure_reason=[""] * 5 + ["toy"],
                alpha=1.0,
                gate_sum=mass,
                gate_coverage=mass / counts,
                valid_frames=counts,
                s_used=6.0,
                predicted_nt=mass,
            ),
            index=ids,
        )
        data["combined_nt"] = data.predicted_nt.mask(data.status.eq("zero_nt"), 0).mask(
            data.status.eq("failure")
        )
        refs[base] = data
    audit = (
        refs["d4"]
        .loc[["c", "e"]]
        .assign(
            cohort=["short_at_both_speeds", "other_150"],
            open_max_used_nt=[120.0, 150.0],
            open_max_original_nt=[130.0, 135.0],
            open_max_median_nt=[125.0, 160.0],
            open_max_nearest_nt=[130.0, 155.0],
            required_max_samples_per_nt=5.0,
            available_right_samples=0,
            extra_grid_samples=[6, 0],
            speed_reliability="stable",
            deficit=["short_even_at_median", "within_rate_range"],
            nearest_hit=[False, True],
            extra_grid_ms=[1.2, 0],
            candidate_ms=100.0,
            right_edge_unknown=[np.nan, 1],
            internal_interruption=[0, np.nan],
        )
    )
    rate = refs["d10"].assign(
        model=m.GLOBAL,
        predicted_nt=refs["d10"].predicted_nt * 1.05,
        combined_nt=refs["d10"].combined_nt * 1.05,
    )
    return SimpleNamespace(
        refs=refs,
        full=refs["d10"],
        gates=gates,
        rates={m.GLOBAL: rate},
        audit=audit,
        stride=6,
        stages=cli.PRIORITIES,
        source=tmp_path,
        source_hash="toy",
        smoke=True,
        nearest=False,
        out=tmp_path / "new",
        endpoints={},
        meta=dict(
            source_steps=512, source="n", source_sha256="n", d_receipt_sha256="d"
        ),
        plan=dict(gate_cut=0.5, training_seed=5),
    )


def test_options(monkeypatch):
    """Only P4 has the optional nearest projection and no command implicitly runs."""
    base = ["diag", "all", "--name", "new", "--source", "old"]
    for stage in ("all", *cli.PRIORITIES):
        monkeypatch.setattr(sys, "argv", [base[0], stage, *base[2:]])
        args, stages = cli.options()
        assert not args.run and not args.nearest
        assert stages == (cli.PRIORITIES if stage == "all" else (stage,))
    for more in (["--name", ".."], ["--source", "a/b"], ["--dry-run", "--run"]):
        monkeypatch.setattr(sys, "argv", base + more)
        with pytest.raises(SystemExit):
            cli.options()
    monkeypatch.setattr(sys, "argv", ["diag", "p1", *base[2:], "--nearest"])
    with pytest.raises(SystemExit):
        cli.options()


def test_alignment(tmp_path):
    """A tail frame belongs to its read and must never form a cross-read pair."""
    j = panel(tmp_path)
    frame = m.phase_features(j.full, j.gates["d10"], 0.5, 6)
    assert frame.loc[
        "a", ["flip1", "flip2", "odd_gate", "even_gate", "tail_nt"]
    ].tolist() == [1.0, 0.0, 0.0, 1.0, 1.0]
    assert frame.loc["b", "flip1"] == 1.0 and frame.loc["b", "odd_only"] == 1.0
    assert frame.loc["a", "add_odd"] == 1.0
    assert np.allclose(frame.pair_nt + frame.tail_nt, j.full.predicted_nt)
    edges = np.r_[0, j.full.valid_frames.cumsum()]
    archive = tmp_path / "test.npz"
    ids = np.asarray(j.full.index, dtype=str)
    np.savez(archive, read_ids=ids, offsets=edges, **j.gates)
    assert cli.gate_archive(archive, j.refs).keys() == j.gates.keys()
    np.savez(archive, read_ids=ids[::-1], offsets=edges, **j.gates)
    with pytest.raises(ValueError, match="IDs"):
        cli.gate_archive(archive, j.refs)
    j.gates["d10"][0] = 0
    np.savez(archive, read_ids=ids, offsets=edges, **j.gates)
    with pytest.raises(ValueError, match="changed d10"):
        cli.gate_archive(archive, j.refs)


def test_no_calibration_leak(tmp_path):
    """Mutate long targets, zero/failure predictions and the held file independently."""
    j = panel(tmp_path)
    df = j.full.copy()
    gain = pd.Series(40.0, index=df.index)
    original, trace = m.calibrate(df, gain)
    assert trace.n_fit.eq(1).all() and trace.selected.sum() == 2
    assert trace.fit_max_nt.max() == 100
    df.loc[df[NT].eq(150), NT] = 999
    df.loc[["b", "c", "e", "f"], "predicted_nt"] = 10000
    assert m.calibrate(df, gain)[0].equals(original)
    df.loc["a", "predicted_nt"] = 20
    new, _ = m.calibrate(df, gain)
    assert new["a"] == original["a"] and new["d"] != original["d"]
    with pytest.raises(ValueError, match="calibration split"):
        m.calibrate(df.assign(nominal_length_nt=150), gain)
    with pytest.raises(ValueError, match="two POD5"):
        m.calibrate(df.assign(pod5_file_id="x"), gain)


def test_execution(tmp_path):
    """Exercise all six writers and distinguish zero, failure and readout modes."""
    job = panel(tmp_path)
    args = SimpleNamespace(config=cli.HERE / "run.sh")
    cli.execute(job, args)

    def read(name):
        """Read synthetic results only."""
        return pd.read_csv(job.out / (name + ".tsv"), sep="\t")

    data = read("p1_reads")
    copy = data[data.model.eq("d10_copy_even")].set_index("read_id")
    assert copy.at["a", "gate_sum"] == 3 and copy.at["b", "combined_nt"] == 0
    assert np.isnan(copy.at["f", "combined_nt"])
    both = read("p4_reads")
    corrected = both[both.model.eq("gate_" + m.GLOBAL)]
    assert np.allclose(corrected.predicted_nt, 1.05 * corrected.gate_sum)
    with np.load(job.out / "p2_pairs.npz", allow_pickle=False) as file:
        assert file["offsets"].tolist() == [0, 1, 3, 5, 7, 9, 11]
    focus = read("p5_summary").set_index("cohort").loc["short_at_both_speeds"]
    assert focus.short_all == focus.edge_missing == 1 and focus.edge_unknown == 0
    done = read_json(job.out / "complete.json")
    assert not done["training"] and not done["test_evaluated"]
    assert all(sha(job.out / k) == v for k, v in done["sha256"].items())
    with pytest.raises(FileExistsError):
        cli.execute(job, args)


def test_exact_rate(tmp_path, monkeypatch):
    """Compare the local nearest adjustment to an explicit masked T1 re-integration."""
    job, model, batch, shared, stream, _, near = fixture(tmp_path)
    job.nroot = job.src = tmp_path
    job.entries = []
    job.spec = job.arms[m.NEAREST]
    job.plan.update(
        settings=dict(chunk_size_samples=2400, rules=dict(speed_log_sd_limit=job.limit))
    )
    job.rate_steps = job.steps
    job.stride = job.head["poly_stride"]
    stream["audit"] = {"length_train": {"counts": {60: 1}}}
    job.rate_sampling = json.loads(json.dumps(stream["audit"]))
    arm = training.projections(job, "d10", model, CPU)[m.NEAREST]
    with torch.no_grad():
        arm.rate.weight.normal_(0, 0.2)
        arm.rate.speed_weight.fill_(0.2)
        estimate, rate = training.project(arm, shared)
    torch.save(
        dict(
            version="v5n-rate-only-v1",
            base="d10",
            endpoint=job.endpoints["d10"],
            head=job.head,
            rate_width=arm.rate.weight.numel(),
            spec=job.spec,
            global_step=job.steps,
            sampling=stream["audit"],
            scale=job.limit,
            model_state_dict=arm.rate.state_dict(),
        ),
        tmp_path / "toy.pt",
    )
    path = tmp_path / m.NEAREST / "rate.pt"
    path.parent.mkdir()
    (tmp_path / "toy.pt").rename(path)
    job.nreceipt = {"sha256": {m.NEAREST + "/rate.pt": sha(path)}}
    job.rates = {
        m.NEAREST: job.refs["d10"].assign(
            s_nearest2=pd.Series(near), predicted_nt=estimate.numpy()
        )
    }
    y = shared.output.length
    gate = y.frame_poly_prob
    job.gates = {"d10": gate[y.valid_mask].numpy()}
    monkeypatch.setattr(
        replay, "cached_chunks", lambda *args: batch.signal[:, 0, :].numpy()
    )
    monkeypatch.setattr(replay, "restore", lambda *args: model)
    delta = replay.nearest_increment(job, CPU)
    updated = gate.double().clone()
    updated[:, 1::2] = torch.maximum(updated[:, 1::2], updated[:, ::2])
    expected = ((updated - gate) * rate * y.valid_mask).sum(1) * shared.unit
    assert np.allclose(delta, expected.numpy(), rtol=1e-6)
    assert not any(param.grad is not None for param in model.parameters())
    assert read_json(tmp_path / "nearest_replay.json")["n"] == 2

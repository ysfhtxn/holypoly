"""CPU-only synthetic checks for Gate training cap, splicing and weight controls."""

import copy
import sys
from types import SimpleNamespace

import cap
import cap_replay
import numpy as np
import pandas as pd
import pytest
import torch
from backgrounds import PREFIX, arrange, backgrounds, extend_signal, extension_plan
from cap_compare import compare, slope, verify_training
from cohort import sha
from interventions import streams
from layer_patch import measure
from perturb import forward
from plateau_replay import extend
from replay import status
from run import write_json
from test_plateau import PLAN, examples, model_pair, read


def test_layout():
    """Keep every candidate sample and the exact raw duration at all positions."""
    rng = np.random.default_rng(8)
    x = rng.normal(size=(2, 1000)).astype(np.float32)
    n = np.array([501, 512])
    history = rng.normal(size=(2, PREFIX)).astype(np.float32)
    for k in (0, 96, 192, 288, 384):
        y, valid = arrange(x, n, history, k)
        assert np.array_equal(valid, n + PREFIX)
        for i, length in enumerate(n):
            assert np.array_equal(y[i, k : k + length], x[i, :length])
            assert np.array_equal(
                np.r_[y[i, k + length : valid[i]], y[i, :k]], history[i]
            )
            assert not y[i, valid[i] :].any()
    a = backgrounds(history, np.random.default_rng(77))
    b = backgrounds(history, np.random.default_rng(77))
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert np.array_equal(a["other_read"][0], history[1])
    assert np.array_equal(np.sort(a["shuffled"]), np.sort(history))
    assert np.allclose(a["gaussian"].mean(1), history.mean(1), atol=1.0e-6)
    assert np.allclose(a["gaussian"].std(1), history.std(1))


def test_extension():
    """No clipping, lost suffix, invented support or relabelling of synthetic reads."""
    rows = examples().iloc[:2].assign(matching_spans=["[[600,2400]]", "[]"])
    plan = dict(PLAN, settings=dict(PLAN["settings"], chunk_size_samples=6000))
    data = extension_plan(rows, plan)
    assert not data.common.any()
    assert data.query("read_id=='two'").reason.eq("no_interior_donor").all()
    assert data.iloc[0].reason == "already_at_or_above_target"
    spec = data[data.target_equiv_nt == 500]
    x = np.arange(12000).reshape(2, -1)
    new, n = extend_signal(x, spec, 6)
    end = int(spec.donor_end_sample.iloc[0])
    assert n.tolist() == [6000, 1811]
    assert np.array_equal(x[1], new[1])
    assert np.array_equal(x[0, :end], new[0, :end])
    assert np.array_equal(x[0, end - 288 : end], new[0, end : end + 288])
    assert np.array_equal(x[0, end:1800], new[0, end + 4200 :])
    assert (
        extension_plan(rows, PLAN)
        .query("read_id=='one' and target_equiv_nt==500")
        .reason.iloc[0]
        == "insufficient_padding"
    )


def test_archive(tmp_path):
    """Validate both draw streams and reject a hidden 150 nt sequence draw."""
    receipt = {"sha256": {}}
    plan = dict(global_step=9, order="toy")

    def put(key, data):
        """Create a new tiny receipt target."""
        path = tmp_path / key
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, data)
        receipt["sha256"][key] = sha(path)

    for arm, limit in [("original", 150), ("holdout100", 100)]:
        key = "training/" + arm + "/"
        receipt["sha256"][key + "final.pt"] = "test"
        put(
            key + "complete.json",
            dict(
                global_step=9,
                checkpoint_sha256="test",
                initial_parameters_sha256="start",
                frozen_verified=True,
            ),
        )
        stream = dict(counts={str(limit): 2}, n=2)
        cfg = dict(
            variant=arm,
            max_training_nt=limit,
            validation=dict(length_validation="toy"),
            draws=[dict(length=stream, sequence=stream)],
            inputs={},
            head_rates=[0.001],
            sampling="C",
            variable_weight=0.5,
            alpha_trainable=True,
        )
        put(key + "schedule.json", cfg)
    verify_training(tmp_path, receipt, plan)
    cfg["draws"][0]["sequence"] = dict(counts={"150": 2}, n=2)
    bad = tmp_path / "bad"
    path = tmp_path / key / "schedule.json"
    write_json(bad, cfg)
    bad.replace(path)
    receipt["sha256"][key + "schedule.json"] = sha(path)
    with pytest.raises(ValueError, match="training lengths"):
        verify_training(tmp_path, receipt, plan)


def test_cpu_tables(tmp_path):
    """Test flat responses and an explicit output receipt without any model."""
    df = examples().assign(
        nominal_length_nt=150,
        duration_ms=[450, 500, 550, 600],
        original_ms=420.0,
        holdout_ms=280.0,
        delta_ms=-140.0,
        original_gate=0.8,
        holdout_gate=0.6,
        original_nt=150.0,
        holdout_nt=100.0,
        delta_nt=-50.0,
        status_changed=False,
        original_zero=False,
        holdout_zero=False,
        original_failure=False,
        holdout_failure=False,
    )
    compare(df, tmp_path)
    tail = read(tmp_path, "p5_tail")
    assert tail.iloc[0].mean_ratio == pytest.approx(2 / 3)
    assert tail.iloc[0].original_slope == 0
    assert np.isnan(slope(df.duration_ms[:2], df.holdout_ms[:2]))
    args = SimpleNamespace(config=tmp_path / "p5_tail.tsv", seed=42, smoke=False)
    out = tmp_path / "new"
    (tmp_path / "complete.json").write_text("{}")
    old = dict(input_plan={}, original_sha256="toy")
    cap.execute(
        args, ("p5",), (out, tmp_path, old, {"sha256": {}}, df, None, None, {}, None)
    )
    assert (out / "complete.json").is_file()


@pytest.mark.parametrize(
    "stages", [cap.ALL, ("p0",), ("p1",), ("p2",), ("p3",), ("p4",)]
)
@torch.no_grad()
def test_frozen(tmp_path, monkeypatch, stages):
    """Run a tiny 18-block fixture on CPU and require unchanged model parameters."""
    model, _ = model_pair()
    stack = torch.nn.Sequential(
        *[torch.nn.Identity() for _ in range(17)], torch.nn.Linear(8, 8)
    )
    model.basecaller.encoder.transformer_encoder = stack
    model.requires_grad_(False).eval()
    other = copy.deepcopy(model)
    other.basecaller.encoder.transformer_encoder[-1].weight.add_(0.11)
    original = stack[-1].weight.clone()
    rows = (
        examples()
        .iloc[:2]
        .assign(
            chunk_end_sample=[1800, 1811],
            duration_ms=[240.0, 242.2],
            valid_frames=[200, 202],
            matching_spans=["[[600,1800]]", "[[600,1811]]"],
        )
    )
    plan = dict(PLAN, settings=dict(PLAN["settings"], chunk_size_samples=6012))
    raw = np.random.default_rng(9).normal(size=3611).astype(np.float32)
    path = tmp_path / "cache" / "toy.npz"
    path.parent.mkdir()
    np.savez(path, read_ids=["one", "two"], offsets=[0, 1800, 3611], signal=raw)
    entries = [dict(path="fake.pod5", name=path.name, count=2, sha256=sha(path))]
    x = np.zeros((2, 6012), np.float32)
    x[0, :1200] = raw[600:1800]
    x[1, :1211] = raw[2400:]
    history = np.stack([raw[216:600], raw[2016:2400]])
    speed = torch.tensor([12.0, 12.0])
    controls = {}
    for arm, m in [("tuned", model), ("pretrained", other)]:
        native = forward(m, x, np.array([1200, 1211]), speed)
        shifted, _ = extend(m, rows, x, history, 384, plan, speed, native)
        base = measure(rows, native, plan)
        controls[arm] = pd.DataFrame(
            dict(
                native_nt=base["nt"],
                native_status=base["status"],
                nt=shifted["nt"],
                status=shifted["status"],
            ),
            index=rows.index,
        )
        if arm == "tuned":
            gates = streams(native.length, rows.valid_frames.to_numpy())
            ref = rows.assign(
                predicted_nt=base["nt"],
                shared_status=status(native),
                gate_sum=[g.sum() for g, _ in gates],
            )
    controls["layer14"] = controls["tuned"]
    spec = extension_plan(rows, plan)
    monkeypatch.setattr(cap_replay, "restore", lambda *args: model)
    monkeypatch.setattr(cap_replay, "pretrained_model", lambda *args: other)
    cap_replay.replay(
        (tmp_path, {}, entries, ref, rows),
        controls,
        {},
        spec,
        plan,
        stages,
        9,
        tmp_path,
        "cpu",
    )
    for k, count in enumerate([10, 5, 6, 5, 6]):
        if f"p{k}" in stages:
            assert len(read(tmp_path, f"p{k}_reads")) == 2 * count
            assert (tmp_path / f"p{k}_summary.tsv").is_file()
    if "p3" in stages:
        data = read(tmp_path, "p3_reads")
        assert data.tuned_fraction.nunique() == 5
        assert torch.equal(stack[-1].weight, original)
    if "p4" in stages:
        assert read(tmp_path, "p4_reads").common.all()
    assert not any(m._forward_hooks for m in model.modules())


def test_cli(monkeypatch):
    """Default to preflight and allow selecting P5 without the GPU stages."""
    argv = ["cap.py", "cpu", "--name", "toy", "--source", "plateau"]
    monkeypatch.setattr(sys, "argv", argv)
    args, stages = cap.options()
    assert not args.run and stages == ("p5",)
    for extra in [["--name", "../bad"], ["--seed", "-1"], ["--run", "--dry-run"]]:
        monkeypatch.setattr(sys, "argv", argv + extra)
        with pytest.raises(SystemExit):
            cap.options()

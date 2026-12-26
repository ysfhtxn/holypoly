"""Synthetic CPU tests of aligned extension, TCN replay and the P5 path."""

import sys
from dataclasses import asdict
from types import SimpleNamespace

import isolate
import numpy as np
import pandas as pd
import prefix_study
import pytest
import response_trace
import torch
from cohort import LABEL
from insertions import (
    BLOCK,
    DOSES,
    PREFIX,
    comparison,
    edit,
    observe,
    positions,
    surrogate,
)
from repeat_probe import repeat_plan
from test_limits import HEAD

from holypoly.models.joint_model import JointHolypolyModel
from holypoly.training.losses import PolyLossWeights
from tests.isolated.helpers import tiny_v5_basecaller


def test_cli(monkeypatch):
    """Do not accidentally start training from probe or allow source traversal."""
    cmd = ["prefix_study.py", "probe", "--name", "test", "--source", "prev"]
    monkeypatch.setattr(sys, "argv", cmd)
    assert not prefix_study.options().run
    for extra in (
        ["--name", "../prev"],
        ["--run", "--dry-run"],
        ["--frozen-control"],
        ["--models", "c2", "c2"],
    ):
        monkeypatch.setattr(sys, "argv", cmd + extra)
        with pytest.raises(SystemExit):
            prefix_study.options()


def inputs():
    """Create opposite frame parities with clipped final samples."""
    panel = pd.DataFrame(
        dict(
            nominal_length_nt=[100, 150],
            label_source=LABEL,
            valid_frames=[160, 181],
            s_local=12.0,
            nt_per_unit=0.5,
            chunk_start_sample=30,
            chunk_end_sample=[989, 1115],
            matching_spans=["[[30,989]]", "[[30,1115]]"],
        ),
        index=pd.Index(["abc", "xyz"], name="read_id"),
    )
    plan = dict(
        training_seed=20,
        batch=2,
        model_config=HEAD,
        settings=dict(chunk_size_samples=3600),
        loss=asdict(PolyLossWeights(length_loss="huber", lambda_location=0.0)),
    )
    spec = positions(panel, repeat_plan(panel, plan))
    raw = np.zeros((2, 3600), dtype="float32")
    rng = np.random.default_rng(20)
    for i, n in enumerate(spec.original_samples):
        raw[i, :n] = rng.normal(size=n)
    return plan, panel, spec, raw


def test_edits():
    """Check exact suffix recovery, original prefix, phase alignment and spectra."""
    _, _, spec, raw = inputs()
    assert spec.position_ok.all() and spec.natural_ok.all()
    rng = np.random.default_rng(3)
    for mode in ("early", "center", "late", "randomized"):
        x, n, cuts = edit(raw, spec, 8, mode, rng)
        assert np.array_equal(x[:, : 6 * PREFIX], raw[:, : 6 * PREFIX])
        for i, c in enumerate(cuts):
            assert c % 12 == 0
            assert np.array_equal(
                x[i, c + 8 * BLOCK : n[i]], raw[i, c : spec.original_samples.iloc[i]]
            )
            assert not x[i, n[i] :].any()
            if mode != "randomized":
                end = spec.center.iloc[i]
                assert np.array_equal(x[i, c : c + BLOCK], raw[i, end - BLOCK : end])
    short, n, cuts = edit(raw, spec, 1, "remove")
    for i, c in enumerate(cuts):
        reconstructed = np.r_[short[i, :c], raw[i, c : c + BLOCK], short[i, c : n[i]]]
        assert np.array_equal(reconstructed, raw[i, : n[i] + BLOCK])
    block = raw[0, :BLOCK]
    randomized = surrogate(block, rng)
    assert not np.array_equal(block, randomized)
    assert np.allclose(abs(np.fft.rfft(block)), abs(np.fft.rfft(randomized)), atol=1e-5)


def model():
    """Return an initialized tiny test caller with the native four-block head."""
    torch.manual_seed(42)
    caller = tiny_v5_basecaller()
    caller.encoder.transformer_encoder = torch.nn.Sequential(torch.nn.Linear(8, 8))
    return JointHolypolyModel(
        caller, unfreeze_last_layers=1, **dict(HEAD, rate_beta=0.0)
    ).eval()


@torch.no_grad()
def fixture(tmp_path):
    """Record native frames and prior extension outputs independently of the runner."""
    plan, panel, spec, raw = inputs()
    net = model()
    speed = torch.tensor([12.0, 12.0])
    base = observe(net, raw, spec.original_samples.to_numpy(), speed)
    scores = panel.reset_index().assign(
        model="c2",
        predicted_nt=base.values,
        shared_status=base.calls,
        gate_sum=[g.sum() for g, _ in base.frames],
    )
    parts = []
    for copies in DOSES:
        x, n, cuts = edit(raw, spec, copies)
        parts.append(
            comparison(panel, base, observe(net, x, n, speed), cuts, copies).assign(
                model="c2"
            )
        )
    ref = pd.concat(parts).set_index(["model", "copies", "read_id"]).sort_index()
    history = (
        pd.concat([scores.assign(step=k) for k in (0, 2048)])
        .set_index(["model", "step", "read_id"])
        .sort_index()
    )
    job = SimpleNamespace(
        panel=panel,
        positions=spec,
        plan=plan,
        scores=scores,
        reference=ref,
        history=history,
        tags=("c2",),
        stages=isolate.PROBE,
        files={},
        out=tmp_path,
    )
    return net, job, raw


def test_all_probes(tmp_path, monkeypatch):
    """Verify all frozen interventions, hook removal, table integrity and HTML."""
    net, job, raw = fixture(tmp_path)
    monkeypatch.setattr(isolate, "restore", lambda *a: net)

    def reference(files, trained, plan, device):
        """Check that an encoder swap does not silently change beta."""
        assert plan["model_config"]["rate_beta"] == 0
        return model()

    monkeypatch.setattr(isolate, "pretrained_model", reference)
    isolate.run_probes(job, raw, "cpu")
    for stage, n in zip(job.stages, [4, 6, 4, 18, 10], strict=True):
        df = pd.read_csv(tmp_path / f"{stage}_reads.tsv", sep="\t")
        assert len(df) == n
        if stage == "p1":
            assert df[df.position == "early"].middle_moved.eq(1).all()
            assert df[df.position == "late"].middle_moved.eq(0).all()
        if stage == "p2":
            assert df.prefix_change_vs_trained.abs().max() < 1e-5
        if stage == "p3":
            assert (
                df[(df.layer == "block4") & (df.patch == "state")]
                .prefix_delta_nt.abs()
                .max()
                < 1e-5
            )
    assert all(not module._forward_hooks for module in net.length_head.modules())
    assert "__DATA__" not in (tmp_path / "p0_heatmap.html").read_text()
    frames = pd.read_csv(tmp_path / "p0_frames.tsv", sep="\t")
    assert len(frames) == 682 and frames.end_sample.max() == 1115
    job.reference["predicted_nt"] += 1
    with pytest.raises(ValueError, match="replay drift"):
        isolate.run_probes(job, raw, "cpu")


def test_response_trace(tmp_path, monkeypatch):
    """Exercise matched training control plumbing with stub updates and no backward."""
    net, job, raw = fixture(tmp_path)
    df = response_trace.sample_curve(job, net, raw, "c2", "tuned", 2048, "cpu")
    assert df.native_abs_drift_nt.eq(0).all() and df.extended_abs_drift_nt.eq(0).all()
    job.parent = dict(
        joint_config=dict(
            head_learning_rate=0.001, encoder_learning_rate=1e-5, weight_decay=0.0
        )
    )
    job.initial = "init"
    job.observations = (0, 2)
    job.controls = ("tuned", "frozen")
    job.raw = job.data = job.src = tmp_path
    job.entries = []
    job.smoke = True
    job.orders = job.prefix = {}
    study = SimpleNamespace(seed=20, batch=2, verify_weights=lambda: None)
    monkeypatch.setattr(response_trace, "replay_inputs", lambda *args: study)
    monkeypatch.setattr(response_trace, "cache_reader", lambda *args: None)
    schedule = dict(length_train=list(range(4)), sequence_train=list(range(2)))
    monkeypatch.setattr(
        response_trace,
        "streams",
        lambda *args: ({"original": schedule}, {"original": {}}, {}, {}),
    )
    monkeypatch.setattr(response_trace, "initialize", lambda *args: (model(), None))
    seen = []

    def update(net, opt, reader, part, *args):
        """Verify the actual trainable parameter set at the scheduled update."""
        tail = net.unfreeze_last_layers
        assert any(p.requires_grad for p in net.basecaller.parameters()) == bool(tail)
        assert net.length_head.log_alpha.requires_grad
        assert len(part["length_train"]) == 4
        seen.append(tail)
        return SimpleNamespace(global_step=2, losses={}), {}

    monkeypatch.setattr(response_trace, "update", update)
    monkeypatch.setattr(response_trace, "save_final", lambda *a: None)
    response_trace.train_curves(job, raw, "cpu")
    assert seen == [1, 0]
    assert len(pd.read_csv(tmp_path / "p5_summary.tsv", sep="\t")) == 8
    matched = pd.read_csv(tmp_path / "p5_paired.tsv", sep="\t")
    assert len(matched) == 4 and matched.delta_marginal_response.eq(0).all()


def test_frozen_pairing():
    """Pair despite ordering, ignore +4 and reject a missing +8 control."""
    rows = pd.DataFrame(
        {
            "model": "c5",
            "step": 128,
            "nominal_length_nt": 150,
            "read_id": ["b", "a", "a", "b", "a"],
            "encoder": ["tuned", "tuned", "frozen", "frozen", "frozen"],
            "copies": [8, 8, 8, 8, 4],
            "marginal_response": [2, 3, 5, 3, 200],
            "step_delta_nt": 1.0,
            "prefix_delta_nt": 0.0,
            "inserted_nt": 1.5,
        }
    )
    paired = response_trace.paired_control(rows).iloc[0]
    assert paired.n == 2 and paired.delta_marginal_response == 1.5
    assert paired.higher_response == 1
    with pytest.raises(ValueError, match="unmatched"):
        response_trace.paired_control(rows.iloc[1:])

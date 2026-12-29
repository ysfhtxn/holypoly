"""Deterministic synthetic tests. No external signals, native CRF training or GPU."""

import sys
from dataclasses import asdict, replace
from types import SimpleNamespace

import experiment_n as cli
import n_metrics as metrics
import n_training as training
import numpy as np
import pandas as pd
import pytest
import torch
from cohort import CLASSES, FILE, LABEL, NT
from test_limits import toy_records
from test_rate_m import HEAD_ZERO, caller

from holypoly.models.joint_model import JointHolypolyModel
from holypoly.models.t1_rate import install_t1_rate, rate_batch
from holypoly.training.losses import PolyAuxiliaryLoss, PolyLossWeights

CPU = torch.device("cpu")


@pytest.mark.parametrize("name", ["length_train", "sequence_train"])
def test_holdout(name):
    """Fail even when only the sequence side includes a 150 nt draw."""
    audit = dict(
        length_train=dict(n=2, counts={"0": 1, "100": 1}),
        sequence_train=dict(n=1, counts={100: 1}),
    )
    metrics.check_sampling(audit, 100, 1, 2)
    audit[name]["counts"] = {150: audit[name]["n"]}
    with pytest.raises(ValueError, match=name):
        metrics.check_sampling(audit, 100, 1, 2)


def test_arguments(monkeypatch):
    """Check all six defaults and reject ambiguous budgets or source paths."""
    for stage in (*cli.PRIORITIES, "all"):
        argv = ["run", stage, "--source", "m", "--name", "n"]
        monkeypatch.setattr(sys, "argv", argv)
        args, stages = cli.options()
        groups, arms = metrics.design(stages)
        assert not args.run and set(stages) == set(groups)
        if stage == "p0":
            assert not arms
        if stage == "p5":
            assert len(arms) == 9 and all(
                a["stream"] == "holdout100" and a["cap_nt"] == 100
                for a in arms.values()
            )
    assert len(arms) == 18
    assert set(groups["p3"]).issubset(groups["p4"])
    assert {s["rate_beta"] for s in arms.values()} == {0.025, 0.05, 0.1}
    for extra in [
        ["--name", ".."],
        ["--source", "a/b"],
        ["--run", "--dry-run"],
        ["--smoke", "--steps", "128"],
        ["--steps", "2048"],
    ]:
        monkeypatch.setattr(sys, "argv", argv + extra)
        with pytest.raises(SystemExit):
            cli.options()


def fixture(tmp_path):
    """Build two synthetic D endpoints and their exact reference integrals."""
    torch.manual_seed(418)
    records = [
        replace(r, nominal_length_nt=v, true_length_nt=v)
        for r, v in zip(toy_records(tmp_path), (60, 150), strict=True)
    ]
    ids = [r.read_id for r in records]
    signals = {r.read_id: torch.randn(r.raw_signal_length) for r in records}

    def reader(path, uid):
        """Serve only the selected, synthetic signals."""
        return signals[uid]

    full = pd.DataFrame(
        {
            FILE: "toy",
            NT: [60, 150],
            "label_status": "poly_present",
            "label_source": LABEL,
            "s_local": 12.0,
            "original_s_local": 12.0,
            "chunk_start_sample": 0,
            "chunk_end_sample": [989, 1200],
            "quality_tier": "tier_2",
            "speed_reliability": "stable",
            "valid_frames": [165, 200],
            "focus": [False, True],
            "failure_reason": "",
            "early_status": "poly_present",
        },
        index=pd.Index(ids, name="read_id"),
    )
    calls = full[[FILE, NT, "early_status"]]
    groups, arms = metrics.design(cli.PRIORITIES)
    weights = PolyLossWeights(
        length_loss="huber", lambda_location=0.0, zero_nt_length_weight=0.5
    )
    cfg = dict(head_learning_rate=0.001, weight_decay=0.0, lambda_basecall=0.1)
    job = SimpleNamespace(
        groups=groups,
        arms=arms,
        full=full,
        steps=1,
        smoke=True,
        out=tmp_path,
        limit=0.15,
        head=HEAD_ZERO,
        plan=dict(
            model_config=HEAD_ZERO, batch=2, training_seed=1, manifest_schema="toy"
        ),
        parent=dict(joint_config=cfg),
        endpoints={},
        record=dict(git="toy", bonito="toy"),
        calls={150: calls, 100: calls},
        focus=[ids[-1]],
        refs={},
        source_hash="toy",
    )
    near = dict(zip(ids, [8.0, 15.0], strict=True))
    model = JointHolypolyModel(caller(), **HEAD_ZERO).eval().requires_grad_(False)
    batch = next(iter(training.loader(job, model, records, reader, CPU)))
    shared = training.frozen(model, batch, near)
    out = shared.output
    status = np.asarray(CLASSES)[
        (out.length.status_logits + out.location.status_logits).argmax(1).numpy()
    ]
    for base, cap in (("d4", 150), ("d10", 100)):
        job.endpoints[base] = dict(sha256="toy", loss=asdict(weights))
        y = out.length
        ref = full.assign(
            alpha=y.alpha.item(),
            model=base,
            cap_nt=cap,
            gate_sum=(y.frame_poly_prob.double() * y.valid_mask).sum(1).numpy(),
            status=status,
            shared_status=status,
            predicted_nt=y.length_nt.numpy(),
            combined_nt=y.length_nt.numpy(),
        )
        job.refs[base] = cli.baseline(ref, job.head)
    return job, model, batch, shared, dict(valid=records, audit={}), reader, near


@pytest.mark.parametrize("mode", ["global", "local", "nearest"])
def test_equivalent_to_native_rate(tmp_path, mode):
    """Replay cached features and compare full V5-M forwards including padding."""
    job, model, batch, shared, *_ = fixture(tmp_path)
    arm = training.projections(job, "d4", model, CPU)[metrics.key("d4", mode, 0.1)]
    before, _ = training.project(arm, shared)
    assert torch.equal(before, shared.output.length.length_nt)
    with torch.no_grad():
        arm.rate.weight.normal_(0, 0.1)
        if mode == "nearest":
            arm.rate.speed_weight.fill_(0.2)
    estimate, rate = training.project(arm, shared)
    install_t1_rate(model, arm.spec["mode"], 0.1, job.limit, fixed=True)
    model.length_head.rate_proj.load_state_dict(arm.rate.state_dict())
    with rate_batch(model, shared.ratio if mode == "nearest" else None):
        out = model.forward_poly(
            batch.signal, batch.raw_padding_mask, s_local=batch.s_local
        )
    assert torch.equal(rate, out.length.frame_rate)
    assert torch.equal(estimate, out.length.length_nt)
    assert torch.equal(shared.output.length.frame_poly_prob, out.length.frame_poly_prob)
    assert not model.basecaller.encoder.transformer_encoder[0]._forward_hooks


def test_all_writers(tmp_path):
    """Check one synthetic gradient per projection, serialization and all contrasts."""
    job, model, batch, shared, stream, reader, near = fixture(tmp_path)
    scores = {}
    for base in job.refs:
        arms = training.projections(job, base, model, CPU)
        loss = PolyAuxiliaryLoss(PolyLossWeights(**job.endpoints[base]["loss"]))
        for arm in arms.values():
            training.fit_step(arm, shared, batch, loss, 2.0, torch.tensor(0.2), 0.1)
            assert arm.rate.weight.grad.abs().sum() > 0
            if arm.rate.speed_weight is not None:
                assert arm.rate.speed_weight.grad.abs() > 0
        assert all(p.grad is None for p in model.parameters())
        training.save_rates(job, base, stream, arms)
        results = training.evaluate(job, base, model, stream, arms, reader, near, CPU)
        scores.update(results)
        for tag, arm in training.projections(job, base, model, CPU).items():
            saved = torch.load(
                tmp_path / tag / "rate.pt", map_location="cpu", weights_only=False
            )
            assert saved["base"] == base and saved["global_step"] == 1
            arm.rate.load_state_dict(saved["model_state_dict"], strict=True)
            arm.optimizer.load_state_dict(saved["optimizer_state_dict"])
            values, _ = training.project(arm, shared)
            assert np.array_equal(values.detach().numpy(), scores[tag].predicted_nt)
            assert scores[tag].gate_sum.equals(scores[base].gate_sum)
            if arm.spec["mode"] == "global":
                assert scores[tag].rate_span.eq(0).all()
    metrics.publish(job, scores)
    for stage in cli.PRIORITIES:
        for key in ("summary", "reads"):
            assert (tmp_path / f"{stage}_{key}.tsv").is_file()
    table = pd.read_csv(tmp_path / "comparison.tsv", sep="\t")
    assert table[table.stage.eq("p5")].cap_nt.eq(100).all()
    assert set(table.model) == set(job.arms) | {"d4", "d10"}
    assert (tmp_path / "transitions.tsv").is_file()


def test_guard(tmp_path):
    """Reject shared-Gate drift and a missing nearest input before reporting."""
    job, model, batch, shared, stream, reader, near = fixture(tmp_path)
    arms = training.projections(job, "d4", model, CPU)
    with pytest.raises(ValueError, match="missing nearest"):
        training.project(arms["d4_nearest_b100"], training.frozen(model, batch, None))
    job.refs["d4"]["gate_sum"] += 1
    with pytest.raises(ValueError, match="Gate sum drift"):
        training.evaluate(job, "d4", model, stream, arms, reader, near, CPU)


def test_transitions():
    """Separate the two directions of tolerance crossings and retain failures."""
    rows = pd.DataFrame(
        {
            NT: 150,
            "combined_nt": [141, 158, 130, 180, np.nan],
            "focus": True,
            "rate_correction_nt": 0.0,
            "rate_span": 0.0,
            "rate_beta": 0.1,
            "constant_rate_nt": 150.0,
        }
    )
    ref = rows.assign(combined_nt=[129, 161, 151, 159, np.nan])
    stats = metrics.transitions(rows, ref)
    for col in ("recovered_low", "recovered_high", "lost_low", "lost_high", "failures"):
        assert stats[col].eq(1).all()

"""Synthetic checks of the independent diagnostic. No real signals or GPU."""

from types import SimpleNamespace

import layers
import numpy as np
import pandas as pd
import pytest
import torch
import trajectory
from cohort import NT
from layers import LAYERS, SWAPS, batch, frozen, gradients, states
from paired import MODELS, cross_gate
from probe import report
from trajectory import arm, segment, summarize

from holypoly.models.model import HolypolyModel
from tests.isolated.helpers import tiny_v5_basecaller

HEAD = dict(
    head_type="tcn", length_head_type="gated_rate_integral", length_head_mode="sum"
)
PLAN = dict(
    batch=2,
    settings=dict(chunk_size_samples=120),
    model_config=HEAD,
    loss=dict(length_loss="huber", huber_delta_nt=10.0, lambda_length=1.0),
)


def synthetic():
    """Freeze two small networks and prepare paired outputs."""
    torch.manual_seed(19)
    models = [
        HolypolyModel(tiny_v5_basecaller(), **HEAD).eval().requires_grad_(False)
        for _ in MODELS
    ]
    rows = pd.DataFrame(
        {
            NT: [150, 150],
            "chunk_start_sample": [12, 7],
            "chunk_end_sample": [106, 126],
            "s_local": [12.0, 13.0],
            "valid_frames": [16, 20],
        },
        index=pd.Index(["toy0", "toy1"], name="read_id"),
    )
    pad = torch.arange(120)[None, :] >= torch.tensor([94, 119])[:, None]
    x = torch.randn(2, 120).masked_fill(pad, 0.0)
    outputs = [
        m.forward_poly(x[:, None, :], pad, s_local=torch.tensor([12.0, 13.0]))
        for m in models
    ]
    valid = outputs[0].length.valid_mask
    cross = pd.DataFrame(cross_gate(models, outputs, valid), index=rows.index)
    refs = {
        tag: rows.assign(
            predicted_nt=out.length.length_nt.numpy(),
            gate_sum=(out.length.frame_poly_prob * valid).sum(1).numpy(),
        )
        for tag, out in zip(MODELS, outputs, strict=True)
    }
    return models, rows, x.numpy(), refs, cross


def test_replay_and_verify(tmp_path, monkeypatch):
    """Run all frozen probes and check both native and fully swapped Gate means."""
    models, panel, x, refs, cross = synthetic()
    monkeypatch.setattr(
        layers, "restore", lambda src, k, *args: models[MODELS.index(k)]
    )
    monkeypatch.setattr(layers, "cached_chunks", lambda *args: x)
    panel.to_csv(tmp_path / "panel.tsv", sep="\t")
    frozen(tmp_path, {}, PLAN, panel, refs, cross, [], tmp_path, "cpu")
    assert "P2 not requested" in report(tmp_path, 0)
    swaps = pd.read_csv(tmp_path / "p0_reads.tsv", sep="\t")
    assert len(swaps) == len(panel) * 2 * len(SWAPS)
    for tag, key in zip(MODELS, ("gate_010", "gate_101"), strict=True):
        pair = swaps[(swaps.model == tag) & (swaps.swap == "all_tcn")]
        assert np.allclose(pair.gate, cross[key])
    assert all(p.grad is None for m in models for p in m.parameters())
    features = pd.read_csv(tmp_path / "p1_reads.tsv", sep="\t")
    assert len(features) == 2 * len(panel) * len(LAYERS) * 4
    assert set(features.third) == {-1, 0, 1, 2}
    df = panel.assign(
        predicted_nt=100.0,
        gate_sum=10.0,
        rate_correction_nt=2.0,
        shared_status="poly_present",
        alpha=0.83,
    )
    path = tmp_path / "p2_summary.tsv"
    toy = pd.concat(
        [summarize(df, tag, step) for step in (0, 32) for tag in MODELS],
        ignore_index=True,
    )
    toy.to_csv(path, sep="\t", index=False)
    assert "early observations" in report(tmp_path, 32)
    toy.loc[0, "gate"] = 0.0
    toy.to_csv(path, sep="\t", index=False)
    with pytest.raises(ValueError, match="initial outputs"):
        report(tmp_path, 32)
    cross["gate_010"] += 0.2
    with pytest.raises(ValueError, match="previous Gate"):
        batch(models, panel, x, refs, cross, PLAN, "cpu")


def test_block_and_gradient_paths():
    """Verify per-block swaps, padding and the chain rule for every hidden layer."""
    models, *_ = synthetic()
    head, donor = [m.length_head for m in models]
    x = torch.randn(2, 24, 8, requires_grad=True)
    valid = torch.arange(24)[None, :] < torch.tensor([18, 24])[:, None]
    clean = states(head, donor, x, valid, "native")
    for i, key in enumerate(LAYERS):
        changed = states(head, donor, x, valid, key)
        assert all(
            torch.equal(a, b) for a, b in zip(clean[:i], changed[:i], strict=True)
        )
        assert not torch.equal(changed[i], clean[i])
        assert not changed[-1][~valid].any()
    out = head.integrate_frames(
        clean[-1], valid, torch.tensor([12.0, 13.0]), torch.zeros(2, 3)
    )
    target = torch.tensor([60.0, 150.0])
    loss = torch.nn.functional.huber_loss(
        out["length_nt"], target, reduction="sum", delta=10.0
    )
    full = torch.autograd.grad(loss, clean, retain_graph=True)
    stats = gradients(clean, out, target, PLAN["loss"])
    for grad, row in zip(full, stats, strict=True):
        assert not grad[~valid].any()
        assert np.allclose(
            grad.double().square().sum((1, 2)).numpy(),
            row["gate_grad"] ** 2 + row["rate_grad"] ** 2 + 2 * row["dot"],
            rtol=1e-5,
        )
        assert (abs(row["cosine"]) <= 1.000001).all()


def test_zero_gradient():
    """A fully flat branch has undefined gradient direction."""
    models, *_ = synthetic()
    head = models[0].length_head
    head.rate_proj.weight.zero_()
    h = torch.randn(2, 10, 128, requires_grad=True)
    out = head.integrate_frames(
        h, torch.ones(2, 10, dtype=torch.bool), torch.ones(2) * 12, torch.zeros(2, 3)
    )
    obs = gradients([h], out, torch.tensor([80.0, 80.0]), PLAN["loss"])[0]
    assert np.isnan(obs["cosine"]).all() and not obs["both_nonzero"].any()
    assert (obs["rate_grad"] == 0).all() and (obs["gate_grad"] > 0).all()


def test_continuous_prefix(tmp_path, monkeypatch):
    """Stub real data and training. Keep one optimizer and ordered disjoint slices."""
    import scoring

    from holypoly.models import model as base
    from holypoly.training import data

    def loader(*args, **kwargs):
        """Add one trainable block to the test encoder."""
        net = tiny_v5_basecaller()
        net.encoder.transformer_encoder = torch.nn.Sequential(torch.nn.Linear(8, 8))
        return net

    calls = []

    def step(model, optim, reader, rows, start, *args):
        """Keep a reference to check that the optimizer survives all visits."""
        calls.append((optim, start, rows))
        return SimpleNamespace(
            global_step=start + len(rows["sequence_train"]), losses={}
        ), {}

    monkeypatch.setattr(base, "load_bonito_v5_model", loader)
    monkeypatch.setattr(data, "PolyTrainingDataset", lambda *a: object())
    monkeypatch.setattr(trajectory, "update", step)
    panel = pd.DataFrame({NT: [150], "valid_frames": [20]})
    monkeypatch.setattr(
        scoring,
        "evaluate",
        lambda *a: panel.assign(
            predicted_nt=133.0,
            gate_sum=18.0,
            shared_status="poly_present",
            rate_correction_nt=10.0,
            alpha=0.83,
        ),
    )
    train = dict(length_train=list(range(256)), sequence_train=list(range(128)))
    study = SimpleNamespace(
        seed=19,
        source=SimpleNamespace(model=None),
        batch=2,
        initialize=lambda model: "toy",
    )
    cfg = dict(head_learning_rate=0.001, encoder_learning_rate=1e-5, weight_decay=0.0)
    scores = arm(
        "original",
        study,
        "toy",
        cfg,
        train,
        None,
        None,
        panel,
        PLAN,
        "cpu",
        tmp_path,
        128,
    )
    assert scores.step.tolist() == [0, 32, 64, 128]
    assert [c[1] for c in calls] == [0, 32, 64] and all(
        c[0] is calls[0][0] for c in calls
    )
    for name, all_rows in train.items():
        assert [r for _, _, rows in calls for r in rows[name]] == all_rows
    with pytest.raises(ValueError, match="incomplete"):
        segment(train, 128, 256, 2)

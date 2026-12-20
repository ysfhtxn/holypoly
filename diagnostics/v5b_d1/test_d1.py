"""Synthetic checks for the two C2 branches. No model files or signal I/O."""

import json
from types import SimpleNamespace

import pytest
import torch
from train import Replay, freeze, restore_config, verify_optimizer

from holypoly.training.v5b_sampling import Member


def test_freeze_keeps_heads_and_moments():
    """Remove the tail parameters without clearing restored Poly optimizer state."""
    torch.manual_seed(17)
    base = torch.nn.Linear(2, 3)
    head = torch.nn.Linear(3, 1)
    model = SimpleNamespace(
        basecaller=base, unfreeze_last_layers=1, trainable_parameters=head.parameters
    )
    optimizer = torch.optim.AdamW(
        [
            dict(params=head.parameters(), group_name="poly_heads"),
            dict(params=base.parameters(), group_name="encoder_tail"),
        ]
    )
    optimizer.state[head.weight]["step"] = torch.tensor(7000)
    optimizer.state[base.weight]["step"] = torch.tensor(7000)
    freeze(model, optimizer)
    assert not any(p.requires_grad for p in base.parameters())
    assert model.unfreeze_last_layers == 0 and not base.training
    assert all(p.requires_grad for p in head.parameters())
    assert not optimizer.param_groups[1]["params"]
    assert base.weight not in optimizer.state
    assert int(optimizer.state[head.weight]["step"]) == 7000


def replay():
    """Build two identical tiny pools for a split-local synthetic schedule."""
    exp = Replay(None, ("C",), 9, 3, 2, 0.5, 0)
    exp.draws = {"length": 16, "sequence": 8}
    for key in exp.draws:
        rows = [
            Member(f"r{i}", 20 * (i % 2), "tier_2", "stable", "file", False)
            for i in range(24)
        ]
        exp.training[key] = rows[:16]
        exp.validation[key] = rows[16:]
        exp.valid_indices[key] = list(range(8))
        exp.raw_samples.update({r.read_id: 100 for r in rows})
    return exp


def test_c3_prefix_and_full_order():
    """Require the audited third epoch even when checking only three batches."""
    full = replay()
    archive = json.loads(json.dumps(full._generate("C", 3)))
    with pytest.raises(ValueError, match="sampling"):
        replay().select_epoch(json.loads(json.dumps(full._generate("C", 2))), False)
    stats = full.select_epoch(archive, False)
    short = replay()
    smoke = short.select_epoch(archive, True)
    for key in ("length", "sequence"):
        assert stats[key]["read_id_sha256"] == archive[key]["read_id_sha256"]
        assert stats[key]["validation"] == 8 and smoke[key]["validation"] == 2
        n = 6 if key == "length" else 3
        assert short.indices[key] == full.indices[key][:n]
        assert len(short.indices[key]) == n


def test_d3_changes_only_encoder_rate():
    """Retain the C2 configuration on restore except for the D3 encoder rate."""
    source = dict(
        encoder_learning_rate=1e-5,
        head_learning_rate=0.001,
        unfreeze_last_layers=1,
        v5b={"arm": "C"},
    )
    target = dict(source, encoder_learning_rate=1e-6, v5b={"ablation": "D3"})
    requested = restore_config(source, target)
    assert requested == dict(source, encoder_learning_rate=1e-6)
    assert source["encoder_learning_rate"] == 1e-5
    for override in [
        dict(encoder_learning_rate=1e-5),
        dict(head_learning_rate=0.01),
        dict(unfreeze_last_layers=0),
    ]:
        with pytest.raises(ValueError, match="D3"):
            restore_config(source, dict(target, **override))
    d1 = dict(source, unfreeze_last_layers=0, v5b={"ablation": "D1"})
    assert restore_config(source, d1) == source


def test_d3_checks_actual_optimizer():
    """Reject a stale checkpoint rate and an encoder optimizer reset."""
    base = torch.nn.Linear(2, 3)
    alpha = torch.nn.Parameter(torch.tensor(0.0))
    model = SimpleNamespace(
        basecaller=base,
        unfreeze_last_layers=1,
        length_head=SimpleNamespace(log_alpha=alpha),
    )
    optimizer = torch.optim.AdamW(
        [
            dict(params=[alpha], group_name="poly_heads", lr=1e-3),
            dict(params=base.parameters(), group_name="encoder_tail", lr=1e-6),
        ]
    )
    for p in [alpha, *base.parameters()]:
        optimizer.state[p]["step"] = torch.tensor(7000)
    config = dict(
        unfreeze_last_layers=1, encoder_learning_rate=1e-6, head_learning_rate=1e-3
    )
    verify_optimizer(model, optimizer, config, 7000)
    optimizer.param_groups[1]["lr"] = 1e-5
    with pytest.raises(ValueError, match="rates"):
        verify_optimizer(model, optimizer, config, 7000)
    optimizer.param_groups[1]["lr"] = 1e-6
    optimizer.state[base.weight]["step"] = torch.tensor(0)
    with pytest.raises(ValueError, match="encoder state"):
        verify_optimizer(model, optimizer, config, 7000)

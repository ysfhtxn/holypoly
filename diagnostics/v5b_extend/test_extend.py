"""Synthetic continuation checks. No external inputs, GPU, or training."""

import io
from types import SimpleNamespace

import pytest
import torch

from diagnostics.v5b_extend import extend
from holypoly.training.v5b_sampling import Member


def replay():
    """Create two synthetic C sampling pools."""
    study = extend.driver.Replay(None, ("C",), 111, 3, 2, 0.5, 0)
    study.draws = {"length": 16, "sequence": 8}
    for key in study.draws:
        pool = [
            Member(f"r{i}", 20 * (i % 2), "tier_2", "stable", "file", False)
            for i in range(24)
        ]
        study.training[key] = pool[:16]
        study.validation[key] = pool[16:]
        study.valid_indices[key] = list(range(8))
        study.raw_samples.update({m.read_id: 100 for m in pool})
    return study


def test_paired_orders():
    """Use two distinct epoch orders, identical between arms."""
    study = replay()
    study._generate("C", 3)
    third = study.audit()
    future = extend.schedules(study)
    assert list(future) == [4, 5] and future == extend.schedules(replay())
    for stream in ("length", "sequence"):
        audits = [v[stream] for v in [third, *future.values()]]
        assert len({v["read_id_sha256"] for v in audits}) == 3
        assert len({v["validation_sha256"] for v in audits}) == 1


@pytest.mark.parametrize("arm", ["C", "D3"])
def test_epoch_loop(monkeypatch, arm):
    """Mock GPU work and check offsets, output names and per-epoch reset."""
    study = replay()
    audits = extend.schedules(study)
    driver = extend.driver
    saved = []
    steps = []
    model = SimpleNamespace(parameter_counts=lambda: {})
    optimizer = SimpleNamespace(param_groups=[])
    fake_cuda = SimpleNamespace(
        device_count=lambda: 1, get_device_name=lambda _: "fake"
    )
    monkeypatch.setattr(driver, "require_single_cuda_device", lambda device: None)
    monkeypatch.setattr(driver, "set_random_seed", lambda seed: None)
    monkeypatch.setattr(
        driver,
        "torch",
        SimpleNamespace(
            cuda=fake_cuda,
            device=torch.device,
            __version__="test",
            version=torch.version,
        ),
    )
    monkeypatch.setattr(driver, "write_json", lambda p, obj: saved.append(p.name))
    monkeypatch.setattr(driver, "restore", lambda *args: (model, optimizer, 10500, {}))
    monkeypatch.setattr(driver.Path, "open", lambda *args, **kwargs: io.StringIO())

    def epoch_stub(
        data, summary, work, raw, handle, epoch, net, opt, step, config, device
    ):
        """Simulate advancing an epoch without updating any tensors."""
        assert net is model and opt is optimizer
        assert not data.predictions and data.audit() == audits[epoch]
        data.predictions.append("previous")
        steps.append((epoch, step))
        return step + 3500

    monkeypatch.setattr(driver, "run_epoch", epoch_stub)
    summary = dict(
        joint_config={"v5b": {"ablation": arm}},
        branch_origin=dict(epoch=3, checkpoint="synthetic.pt"),
        smoke=False,
        loss_config={},
    )
    folder = driver.Path("synthetic")
    driver.train(study, {}, summary, folder, folder, folder, folder, audits)
    assert steps == [(4, 10500), (5, 14000)]
    assert saved == [
        "plan.json",
        "sampling_0004.json",
        "sampling_0005.json",
        "run_summary.json",
    ]
    with pytest.raises(ValueError, match="nonconsecutive"):
        driver.train(study, {}, summary, folder, folder, folder, folder, {5: audits[5]})

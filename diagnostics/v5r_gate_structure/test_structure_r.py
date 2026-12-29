"""Synthetic CPU checks for V5-R. No real signal, CUDA, CRF training or weights."""

import sys
from dataclasses import asdict, replace
from types import SimpleNamespace

import experiment_r as cli
import m_training
import numpy as np
import pandas as pd
import pytest
import r_training as training
import torch
from cohort import FILE, LABEL, NT
from r_metrics import arms, mechanism, regression
from test_limits import HEAD, toy_records
from test_rate_m import HEAD_ZERO, caller

from holypoly.models import model as base
from holypoly.models.joint_model import JointHolypolyModel
from holypoly.models.paired_gate import SharedGate, gate_batch, install_gate
from holypoly.models.t1_rate import install_t1_rate, rate_batch
from holypoly.training.data import ManifestSplit
from holypoly.training.losses import PolyLossWeights
from holypoly.training.sequence_data import SequenceRecord


def test_cli(monkeypatch):
    """Require new simple names, opt-in execution and deduplicated controls."""
    for stage, n in zip((*cli.PRIORITIES, "all"), (2, 4, 6, 6, 8, 8, 8), strict=True):
        argv = ["run", stage, "--name", "new", "--source", "old"]
        monkeypatch.setattr(sys, "argv", argv)
        args, stages = cli.options()
        assert not args.run
        specs = arms(stages)
        assert len(specs) == n
        assert sum(s["cap_nt"] == 100 for s in specs.values()) == n // 2
    for tag, spec in specs.items():
        assert spec["zero_nt_length_weight"] == 0.5
        assert spec["rate_beta"] == (0.1 if tag.endswith("nearest") else 0)
    for extra in (
        ["--name", ".."],
        ["--source", "a/b"],
        ["--steps", "2048"],
        ["--smoke", "--steps", "512"],
        ["--run", "--dry-run"],
    ):
        monkeypatch.setattr(sys, "argv", argv + extra)
        with pytest.raises(SystemExit):
            cli.options()


def test_average_logits():
    """A lone valid frame keeps its value and padding cannot affect either score."""
    gate = SharedGate(torch.nn.Linear(1, 1), "pair")
    gate.weight.data.fill_(1)
    gate.bias.data.zero_()
    gate.padding = torch.tensor([[False, False, False, True, True, True]])
    values = torch.tensor([0.0, 6.0, 7.0, float("nan"), 3.0, 4.0]).reshape(1, 6, 1)
    result = gate(values).flatten()
    assert result.tolist() == [3.0, 3.0, 7.0, 0.0, 0.0, 0.0]
    assert result[0].sigmoid() != values[0, :2].sigmoid().mean()
    with pytest.raises(ValueError, match="missing Gate batch"):
        gate(values)


@pytest.mark.parametrize(
    "mode,nearest", [("pair", False), ("token", False), ("token", True)]
)
@pytest.mark.parametrize("lengths", [(61, 120), (73,)])
def test_gate(mode, nearest, lengths):
    """Check token origin, tail gradients, status, CRF, cleanup and restore."""
    torch.manual_seed(42)
    model = JointHolypolyModel(caller(), **HEAD_ZERO).eval()
    x = torch.randn(len(lengths), 1, 120)
    mask = torch.arange(120)[None, :] >= torch.tensor(lengths)[:, None]
    speed = torch.full((len(lengths),), 11.0)
    ratio = torch.full_like(speed, 0.2) if nearest else None
    before = model(x, mask, s_local=speed)
    weight = model.length_head.gate_proj.weight

    def configure(net):
        """Install the same Gate and Rate before strict loading."""
        install_gate(net, mode)
        if nearest:
            install_t1_rate(net, "local_nearest", 0.1, 0.15, fixed=False)

    configure(model)
    assert model.length_head.gate_proj.weight is weight
    encoder = model.basecaller.encoder
    with gate_batch(model), rate_batch(model, ratio):
        after = model(x, mask, s_local=speed)
        assert not encoder.upsample._forward_pre_hooks
        assert not model.length_head._forward_pre_hooks
        assert not encoder.transformer_encoder[0]._forward_hooks
    assert torch.equal(before.basecall_scores, after.basecall_scores)
    assert torch.equal(before.length.status_logits, after.length.status_logits)
    y = after.length
    for probs, valid in zip(y.frame_poly_prob, y.valid_mask, strict=True):
        pairs = probs[valid][: int(valid.sum()) // 2 * 2].reshape(-1, 2)
        assert torch.equal(pairs[:, 0], pairs[:, 1])
    y.length_nt.sum().backward()
    assert weight.grad.abs().sum() > 0
    assert encoder.transformer_encoder[-1].weight.grad.abs().sum() > 0
    assert encoder.transformer_encoder[0].weight.grad is None
    if nearest:
        assert model.length_head.rate_proj.speed_weight.grad.abs() > 0
    other = JointHolypolyModel(caller(), **HEAD_ZERO).eval()
    with pytest.raises(RuntimeError):
        other.load_state_dict(model.state_dict(), strict=True)
    configure(other)
    other.load_state_dict(model.state_dict(), strict=True)
    with gate_batch(other), rate_batch(other, ratio):
        restored = other.forward_poly(x, mask, s_local=speed)
    assert torch.equal(restored.length.length_nt, y.length_nt)
    # Changing upsampling weights must not change the pre-upsampling token Gate.
    with torch.no_grad():
        encoder.upsample.linear.weight.zero_()
        encoder.upsample.linear.bias.zero_()
    with gate_batch(model), rate_batch(model, ratio):
        changed = model.forward_poly(x, mask, s_local=speed)
    assert torch.equal(changed.length.frame_poly_prob, y.frame_poly_prob) == (
        mode == "token"
    )
    with pytest.raises(RuntimeError, match="cancel"), gate_batch(model):
        raise RuntimeError("cancel")
    assert not encoder.upsample._forward_pre_hooks
    assert not model.length_head._forward_pre_hooks


def test_background():
    """Separate continuous overcounts, early calls and failures at nominal zero."""
    rows = pd.DataFrame(
        {
            NT: [0, 0, 0, 150],
            FILE: "a",
            "quality_tier": "tier_3",
            "speed_reliability": "stable",
            "status": ["zero_nt", "failure", "poly_present", "poly_present"],
            "model": "test",
            "s_used": 11.0,
            "alpha": 1.0,
            "focus": [False] * 3 + [True],
            "constant_rate_nt": [11.0, 90.0, 9.0, 105.0],
            "rate_correction_nt": 1.0,
            "predicted_nt": [12.0, 91.0, 10.0, 106.0],
            "combined_nt": [0.0, np.nan, 10.0, 106.0],
            "gate_coverage": 0.6,
            "even_gate": 0.6,
            "odd_gate": 0.6,
            "absolute_gap": 0.0,
            "both_open": 0.5,
            "flip1": 0.1,
            "flip2": 0.2,
            "effective_samples": 60.0,
            "duration_equiv_nt": 150.0,
            "frequent_flips": False,
        }
    )
    old = rows.assign(
        alpha=0.8, constant_rate_nt=8.0, rate_correction_nt=0.0, predicted_nt=8.0
    )
    data = regression(rows, old)
    assert np.allclose(
        data.delta_gate_nt + data.delta_alpha_nt + data.delta_rate_nt, data.raw_delta_nt
    )
    zero = mechanism(data).set_index("group").loc["nt_0"]
    assert (
        zero.zero_n,
        zero.zero_usable,
        zero.zero_raw_gt10,
        zero.zero_combined_gt10,
    ) == (3, 2, 1, 0)
    assert np.isnan(data.combined_delta_nt.iloc[1])


def test_all_outputs(tmp_path, monkeypatch):
    """Exercise the entire report with synthetic batches and mocked training."""
    torch.manual_seed(11)
    records = [
        replace(row, pod5_file_id=str(i), nominal_length_nt=nt, true_length_nt=nt)
        for i, (row, nt) in enumerate(
            zip(toy_records(tmp_path), (60, 150), strict=True)
        )
    ]
    train = replace(records[0], read_id="train", split=ManifestSplit.TRAIN)
    seq = SequenceRecord(
        train.read_id,
        train.pod5_path,
        train.split,
        train.raw_signal_length,
        0,
        120,
        "ACT",
        "digest",
        "ref",
    )
    ids = [r.read_id for r in records]
    signals = {r.read_id: torch.randn(r.raw_signal_length) for r in [train, *records]}
    full = pd.DataFrame(
        {
            FILE: ["0", "1"],
            NT: [60, 150],
            "label_source": LABEL,
            "label_status": "poly_present",
            "valid_frames": [165, 200],
            "chunk_start_sample": 0,
            "chunk_end_sample": [989, 1200],
            "s_local": 12.0,
            "quality_tier": "tier_2",
            "speed_reliability": "stable",
        },
        index=pd.Index(ids, name="read_id"),
    )
    calls = full[[FILE, NT]].assign(early_status="poly_present")
    quality = tmp_path / "quality.tsv"
    pd.DataFrame(
        dict(
            read_id=list(signals),
            status="ok",
            start_sample=0,
            end_sample=1200,
            s_local=12.0,
            speed_log_sd=0.0,
        )
    ).to_csv(quality, index=False, sep="\t")
    config = tmp_path / "config.toml"
    config.write_text("[standardisation]\nmean=0\nstdev=1\n")
    plan = dict(
        batch=2,
        training_seed=1,
        model_config=HEAD,
        gate_cut=0.5,
        manifest_schema="toy",
        windows_sha256="fake",
        train_median=12.0,
        loss=asdict(PolyLossWeights(length_loss="huber", lambda_location=0.0)),
    )
    cfg = dict(
        head_learning_rate=0.001,
        encoder_learning_rate=1e-5,
        weight_decay=0.0,
        v5b={},
        lambda_basecall=0.1,
    )
    job = SimpleNamespace(
        parent=dict(joint_config=cfg),
        plan=plan,
        steps=2,
        limit=0.15,
        smoke=True,
        full=full,
        focus=[ids[1]],
        initial="common",
        arms=arms(cli.PRIORITIES),
        stages=cli.PRIORITIES,
        calls={150: calls, 100: calls},
        record=dict(seed=1, bonito="fake", git="fake"),
        source_hash="source",
        out=tmp_path / "out",
        raw=None,
        src=tmp_path,
        entries=[],
        orders={},
        prefix={},
        data=tmp_path / "data",
        work=tmp_path,
        windows=tmp_path / "windows.tsv",
        files=dict(model_config=config, quality=quality),
    )
    job.out.mkdir()
    study = SimpleNamespace(
        batch=2,
        seed=1,
        source=SimpleNamespace(model=None),
        records=[train],
        initialize=lambda model: "common",
        verify_weights=lambda: None,
    )
    draws = dict(length_train=[train] * 4, sequence_train=[seq] * 2)
    schedules = dict.fromkeys(["original", "holdout100"], draws)
    monkeypatch.setattr(training, "replay_inputs", lambda *a: study)
    monkeypatch.setattr(
        m_training,
        "streams",
        lambda *a: (
            schedules,
            dict.fromkeys(
                schedules,
                dict(
                    length_train=dict(n=4, counts={60: 4}),
                    sequence_train=dict(n=2, counts={60: 2}),
                ),
            ),
            {"length_validation": records},
            {},
        ),
    )
    monkeypatch.setattr(
        m_training, "cache_reader", lambda *a: lambda path, uid: signals[uid]
    )
    monkeypatch.setattr(
        m_training,
        "nearest_windows",
        lambda *a: pd.DataFrame(
            {"s_nearest2": [10.0, 9.0, 14.0], "head_fallback": False},
            index=pd.Index(list(signals), name="read_id"),
        ),
    )
    monkeypatch.setattr(base, "load_bonito_v5_model", caller)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "synthetic")
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: [])

    def forward(model, optimizer, batches, heads, start, cfg, weights, device, tag):
        """Inspect train-mode routing while substituting a synthetic optimizer step."""
        assert len(heads) == len(batches) == 2
        assert weights.zero_nt_length_weight == 0.5
        model.train()
        for batch in batches:
            assert model.training
            assert batch.read_ids == ("train", "train")
            if tag.endswith("nearest"):
                ratio = model.length_head.rate_proj.log_ratio
                assert torch.allclose(ratio, torch.full((2,), np.log(1.2)))
            out = model.forward_poly(
                batch.signal, batch.raw_padding_mask, s_local=batch.s_local
            )
            assert torch.isfinite(out.length.length_nt).all()
            assert not model.basecaller.encoder.transformer_encoder[0]._forward_hooks

        optimizer.state[model.length_head.gate_proj.weight]["step"] = 2
        if tag.endswith("nearest"):
            with torch.no_grad():
                model.length_head.rate_proj.speed_weight.fill_(0.2)
        return SimpleNamespace(global_step=2, losses={}), {}

    monkeypatch.setattr(training, "update", forward)
    training.train(job, torch.device("cpu"))
    for stage in job.stages:
        assert (job.out / f"{stage}_summary.tsv").is_file()
        assert (job.out / f"{stage}_reads.tsv").is_file()
    for tag, spec in job.arms.items():
        saved = torch.load(
            job.out / tag / "final.pt", map_location="cpu", weights_only=False
        )
        assert saved["head_config"]["rate_beta"] == spec["rate_beta"]
        assert saved["joint_config"]["v5r"]["gate_mode"] == spec["gate_mode"]
        assert saved["global_step"] == 2
    overview = pd.read_csv(job.out / "overview.tsv", sep="\t")
    assert set(overview.stage) == set(job.stages)
    assert set(overview["mode"]) == {"early_zero", "raw"}
    with np.load(job.out / "p5_gates.npz", allow_pickle=False) as data:
        assert data["offsets"].tolist() == [0, 165, 365]
        assert all(data[tag].shape == (365,) for tag in job.arms)
    p5 = pd.read_csv(job.out / "p5_reads.tsv", sep="\t")
    assert (
        p5.loc[p5.model.str.endswith("nearest"), "rate_correction_nt"].abs().max() > 0
    )
    assert p5.loc[p5.gate_mode.ne("frame"), "absolute_gap"].max() == 0

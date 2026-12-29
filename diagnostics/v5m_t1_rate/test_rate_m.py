"""CPU synthetic checks for V5-M. No real weights, signals or joint updates."""

import sys
from dataclasses import asdict, replace
from types import SimpleNamespace

import experiment_m as cli
import m_training as training
import numpy as np
import pandas as pd
import pytest
import torch
from cohort import FILE, LABEL, NT, sha
from m_batches import nearest_windows
from m_metrics import bias_control, compare_gate
from test_limits import HEAD, toy_records

from holypoly.models import model as base
from holypoly.models.joint_model import JointHolypolyModel
from holypoly.models.t1_rate import T1Rate, install_t1_rate, rate_batch
from holypoly.training.data import ManifestSplit
from holypoly.training.losses import PolyLossWeights
from holypoly.training.sequence_data import SequenceRecord
from tests.isolated.helpers import tiny_v5_basecaller

HEAD_ZERO = dict(HEAD, rate_beta=0.0)


def caller(*args, **kwargs):
    """Add two toy layers to separate the frozen first block from the trainable tail."""
    model = tiny_v5_basecaller()
    model.encoder.transformer_encoder = torch.nn.Sequential(
        torch.nn.Linear(8, 8), torch.nn.Linear(8, 8)
    )
    return model


def test_cli(monkeypatch):
    """Require explicit execution, simple names and a bounded step budget."""
    for stage in (*cli.PRIORITIES, "all"):
        base = ["run", stage, "--name", "new", "--source", "old"]
        monkeypatch.setattr(sys, "argv", base)
        args, stages = cli.options()
        assert not args.run
        arms = cli.arms(stages, args.beta)
        assert all(s["rate_beta"] in (0.0, 0.10) for s in arms.values())
        assert set(arms) == {name for key in stages for name in cli.GROUPS[key]}
    assert len(arms) == 8
    assert all(arms[x]["cap_nt"] == 100 for x in cli.GROUPS["p5"])
    for more in (
        ["--name", ".."],
        ["--source", "a/b"],
        ["--steps", "2048"],
        ["--run", "--dry-run"],
        ["--smoke", "--steps", "512"],
    ):
        monkeypatch.setattr(sys, "argv", base + more)
        with pytest.raises(SystemExit):
            cli.options()


@pytest.mark.parametrize(
    "mode,fixed",
    [("global", False), ("local", False), ("local_nearest", False), ("local", True)],
)
def test_rate(mode, fixed):
    """Check identity at initialization, gradient paths, CRF, masking and restore."""
    torch.manual_seed(13)
    model = JointHolypolyModel(caller(), **HEAD_ZERO).eval()
    signal = torch.randn(2, 1, 120)
    mask = torch.arange(120)[None, :] >= torch.tensor([61, 120])[:, None]
    speed = torch.tensor([12.0, 9.0])
    before = model(signal, mask, s_local=speed)
    install_t1_rate(model, mode, 0.10, 0.15, fixed=fixed)
    ratio = torch.tensor([0.1, -0.2]) if mode == "local_nearest" else None
    with rate_batch(model, ratio):
        after = model(signal, mask, s_local=speed)
        assert not model.basecaller.encoder.transformer_encoder[0]._forward_hooks
        assert not model.length_head._forward_pre_hooks
    assert torch.equal(before.basecall_scores, after.basecall_scores)
    assert torch.equal(before.length.length_nt, after.length.length_nt)
    after.length.length_nt.sum().backward()
    rate = model.length_head.rate_proj
    assert rate.weight.grad.abs().sum() > 0
    assert all(
        p.grad is None
        for p in model.basecaller.encoder.transformer_encoder[0].parameters()
    )
    assert (model.length_head.gate_proj.weight.grad is None) == fixed
    if fixed:
        assert {id(p) for p in model.trainable_parameters()} == {id(rate.weight)}
    with torch.no_grad():
        rate.weight[0] = 0.5
        if ratio is not None:
            assert rate.speed_weight.grad.abs() > 0
            rate.speed_weight.fill_(0.2)
    with rate_batch(model, ratio):
        now = model.forward_poly(signal, mask, s_local=speed).length
    assert torch.equal(now.frame_poly_prob, after.length.frame_poly_prob)
    for values, valid in zip(now.frame_rate, now.valid_mask, strict=True):
        rel = values[valid] / now.alpha
        assert (rel >= 0.89999).all() and (rel <= 1.10001).all()
        assert (rel.max() == rel.min()).item() == (mode == "global")
    other = JointHolypolyModel(caller(), **HEAD_ZERO).eval()
    install_t1_rate(other, mode, 0.10, 0.15, fixed=fixed)
    other.load_state_dict(model.state_dict(), strict=True)
    with rate_batch(other, ratio):
        restored = other.forward_poly(signal, mask, s_local=speed)
    assert torch.equal(restored.length.length_nt, now.length_nt)
    with pytest.raises(ValueError, match="missing T1"):
        model.forward_poly(signal, mask, s_local=speed)


def test_mask_and_speed():
    """Padded T1 tokens never enter global pooling. Window ratios align by row."""
    rate = T1Rate(2, "global", 0.15)
    rate.weight.data[0] = 1
    rate.tokens = torch.tensor([[[1.0, -1.0], [-1.0, 1.0], [float("nan"), 0.0]]])
    rate.padding = torch.tensor([[False, False, False, True, True, True]])
    assert torch.equal(rate(torch.zeros(1, 6, 3)), torch.zeros(1, 6, 1))
    rate = T1Rate(2, "local_nearest", 0.15)
    rate.speed_weight.data.fill_(1)
    rate.tokens = torch.zeros(2, 1, 2)
    rate.padding = torch.zeros(2, 2, dtype=torch.bool)
    rate.log_ratio = torch.tensor([0.15, -0.15])
    assert rate(torch.zeros(2, 2, 3)).squeeze(-1).tolist() == [[1, 1], [-1, -1]]


def test_bias_and_fixed():
    """Exclude held files, zeros, failures and out-of-cap lengths from the fit."""
    rows = pd.DataFrame(
        {
            FILE: list("aabbbbc"),
            NT: [20, 150, 20, 150, 0, 40, 20],
            "predicted_nt": [10, 80, 15, 0, 8, 99, 15],
            "model": "d10",
            "shared_status": ["poly_present"] * 5 + ["failure", "poly_present"],
            "status": ["poly_present"] * 4 + ["zero_nt", "failure", "poly_present"],
            "alpha": 1.0,
            "s_used": 8.0,
            "valid_frames": 2,
        }
    )
    result = bias_control(rows, 100)
    assert result.bias_offset_nt.iloc[0] == 5 and result.bias_fit_n.iloc[0] == 2
    assert result.combined_nt.iloc[4] == 0 and np.isnan(result.combined_nt.iloc[5])
    with pytest.raises(ValueError, match="Gate drift"):
        compare_gate(rows, rows, np.ones(14), np.zeros(14))


def test_windows(tmp_path):
    """Two preceding passing windows only. Repeated draws and fallback stay valid."""
    path = tmp_path / "timing.tsv"
    rows = [
        dict(
            read_id=uid,
            window_index=i,
            start_base=i * 96,
            end_base=(i + 1) * 96,
            start_sample=1000 * i,
            end_sample=1000 * (i + 1),
            selected=int(i in (0, 2)),
            samples_per_base=v,
            status="ok",
        )
        for uid in ["a", "b"]
        for i, v in enumerate([10, 8, 14, 50])
    ]
    pd.DataFrame(rows[::-1]).to_csv(path, sep="\t", index=False)
    plan = dict(
        settings=dict(
            timing_windows=dict(max_probe_windows=32, window_bases=96),
            rules=dict(speed_log_sd_limit=0.15),
        ),
        windows_sha256=sha(path),
        train_median=12,
    )
    job = SimpleNamespace(plan=plan, windows=path, s_expected=pd.Series({"a": 11.0}))
    quality = pd.DataFrame(
        dict(
            start_sample=[3000, 1000],
            end_sample=4500,
            status="ok",
            s_local=12,
            speed_log_sd=np.log([10, 14]).std(),
        ),
        index=["a", "b"],
    )
    records = [
        SimpleNamespace(
            read_id=uid,
            chunk_start_sample=row.start_sample,
            chunk_end_sample=4500,
            raw_signal_length=4600,
        )
        for uid, row in quality.iterrows()
    ]
    result = nearest_windows(job, records + records, quality)
    assert result.s_nearest2.tolist() == [11, 12]
    assert result.head_fallback.tolist() == [False, True]
    job.s_expected.iloc[0] = 13
    with pytest.raises(ValueError, match="V5-L drift"):
        nearest_windows(job, records, quality)


def test_all_outputs(tmp_path, monkeypatch):
    """Exercise all arm forwards, fixed Gate, training inputs and result writers."""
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
        arms=cli.arms(cli.PRIORITIES, 0.1),
        groups=cli.GROUPS,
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
        training,
        "streams",
        lambda *a: (
            schedules,
            dict.fromkeys(schedules, {}),
            {"length_validation": records},
            {},
        ),
    )
    monkeypatch.setattr(
        training, "cache_reader", lambda *a: lambda path, uid: signals[uid]
    )
    monkeypatch.setattr(
        training,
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
            assert model.training == (tag != "fixed_gate")
            assert batch.read_ids == ("train", "train")
            if tag.startswith("nearest"):
                ratio = model.length_head.rate_proj.log_ratio
                assert torch.allclose(ratio, torch.full((2,), np.log(1.2)))
            out = model.forward_poly(
                batch.signal, batch.raw_padding_mask, s_local=batch.s_local
            )
            assert torch.isfinite(out.length.length_nt).all()
            assert not model.basecaller.encoder.transformer_encoder[0]._forward_hooks
        if tag not in ("d4", "d10"):
            with torch.no_grad():
                model.length_head.rate_proj.weight[0] = 0.05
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
        assert saved["joint_config"]["v5m"]["mode"] == spec["mode"]
        assert saved["global_step"] == 2
    fixed = pd.read_csv(job.out / "fixed_gate" / "reads.tsv", sep="\t")
    assert (
        fixed.max_frame_gate_delta.max() == 0
        and fixed.rate_correction_nt.abs().max() > 0
    )
    overview = pd.read_csv(job.out / "overview.tsv", sep="\t")
    assert set(overview.stage) == set(job.stages)
    assert overview.loc[overview.stage.eq("p5")].cap_nt.eq(100).all()

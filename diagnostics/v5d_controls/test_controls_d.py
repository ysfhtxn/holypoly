"""CPU fixtures for V5-D. No real reads, weights, optimizer updates or CUDA."""

import sys
from collections import Counter
from dataclasses import asdict, replace
from types import SimpleNamespace

import d_metrics as metrics
import d_training as training
import experiment_d as cli
import numpy as np
import pandas as pd
import pytest
import torch
from cohort import FILE, LABEL, NT, read_json, sha
from test_limits import HEAD, toy_records

from holypoly.models import model as base
from holypoly.training.losses import PolyLossWeights
from tests.isolated.helpers import tiny_v5_basecaller


def test_cli(monkeypatch):
    """Preflight by default, one explicit budget and trusted run names."""
    base = ["run", "all", "--source", "x", "--name", "d"]
    for stage in ("all", "train", *cli.PRIORITIES):
        monkeypatch.setattr(
            sys, "argv", [base[0], stage, *base[2:], "--trajectory", "old"]
        )
        args, stages = cli.options()
        assert not args.run and (stage in stages or stage in ("all", "train"))
    for more in (
        [],
        ["--trajectory", ".."],
        ["--name", "/tmp", "--trajectory", "x"],
        ["--trajectory", "x", "--smoke", "--steps", "512"],
        ["--trajectory", "x", "--run", "--dry-run"],
    ):
        monkeypatch.setattr(sys, "argv", base + more)
        with pytest.raises(SystemExit):
            cli.options()


def test_factors():
    """Check complete factorial coverage and paired effects within each cap."""
    arms = metrics.ARMS
    assert len(arms) == 12
    assert (
        len(
            {
                (a["cap_nt"], a["timing"], a["zero_nt_length_weight"])
                for a in arms.values()
            }
        )
        == 12
    )
    assert Counter(k for _, _, k in metrics.pairings(arms)) == {
        "timing": 6,
        "zero_weight": 8,
        "cap": 6,
    }
    assert all(
        (a["cap_nt"] == 100) == (a["stream"] == "holdout100") for a in arms.values()
    )


def test_timing_and_med(tmp_path):
    """Compute training-only medians and correct repeated draws without mutation."""
    first, last = toy_records(tmp_path)
    a = replace(first, split="train", nominal_length_nt=100, s_local=8.0)
    b = replace(last, split="train", nominal_length_nt=150, s_local=16.0)
    c = replace(first, read_id="extra", nominal_length_nt=40, s_local=1000.0)
    assert training.train_median([a, b, c], 100) == 8
    assert training.train_median([a, b, c], 150) == 12
    qc = pd.DataFrame(
        {"s_local": [8.0, 16.0], "speed_log_sd": [0.0, 0.15]},
        index=[a.read_id, b.read_id],
    )
    adjusted = training.correction(qc, [b, a, b], 9, 0.15)
    changed = training.with_speed([b, a, b], adjusted.to_dict())
    assert [r.s_local for r in changed] == [12.0, 8.0, 12.0]
    assert b.s_local == 16.0
    qc.iloc[1, 1] = np.nan
    with pytest.raises(ValueError, match="dispersion"):
        training.correction(qc, [a, b], 9, 0.15)


def test_capped_detector_and_failure():
    """A held file and out-of-cap examples cannot affect the early threshold."""
    df = pd.DataFrame({NT: [0, 20, 150] * 3, FILE: list("aaabbbccc")})
    x = np.tile([[4.0, 3.0], [0.0, 0.0], [2.0, 1.0]], (3, 1))
    before = metrics.detector(df, x, 100)
    x[df[NT].eq(150) | df[FILE].eq("a")] = [-100.0, 50.0]
    after = metrics.detector(df, x, 100)
    assert before.max_fit_nt.eq(20).all() and before.calibration_n.eq(4).all()
    assert before.threshold.iloc[0] == after.threshold.iloc[0]
    scores = df.assign(
        shared_status=["failure", "zero_nt"] + ["poly_present"] * 7,
        predicted_nt=20.0,
        s_local=12.0,
        corrected_speed=8.0,
    )
    result = metrics.combine(scores, before, [2])
    assert np.isnan(result.combined_nt.iloc[0]) and result.status.iloc[0] == "failure"
    assert result.combined_nt.iloc[1] == 20.0 and result.combined_nt.iloc[3] == 0
    alt = training.posthoc(result, (4, 60))
    assert alt.predicted_nt.eq(30.0).all() and alt.combined_nt.iloc[3] == 0


def test_long_audit(tmp_path):
    """Audit missing flags and support without changing interval endpoints."""
    df = pd.DataFrame(
        {
            NT: [150, 150],
            FILE: ["a", "b"],
            "valid_frames": [200, 400],
            "samples": [1200, 2400],
            "predicted_nt": [99.0, 151.0],
            "s_used": [12.0, 12.0],
            "alpha": 1.0,
            "train_median_max_nt": [100.0, 200.0],
            "reliable_nt": [98.0, 154.0],
            "ceiling_short": [True, False],
            "gate_under": False,
            "mechanism": [metrics.FOCUS, "not_under"],
            "status": "poly_present",
            "quality_tier": "tier_3",
            "speed_reliability": "stable",
            "candidate_ms": [240.0, 480.0],
            "platform_coverage": [0.9, 0.7],
            "required_extra_ms": [96.0, 0.0],
            "internal_interruption": [np.nan, 0.0],
            "right_edge_unknown": 1.0,
        }
    ).rename_axis("read_id")
    extra = df.assign(
        has_platform=True,
        chunk_start_sample=100,
        chunk_end_sample=df.samples + 100,
        available_left_samples=100,
        available_right_samples=0,
        required_extra_samples=[480, 0],
        left_gap_samples=1,
        internal_gap_samples=0,
        right_gap_samples=1,
        uncertain_boundary=1,
        move_anomaly=0,
        multiple_platforms=0,
        cross_head_platform=0,
        endpoint="unknown",
    )
    data = metrics.enrich_long(df, extra, dict(model_config=HEAD))
    metrics.audit_long(data, tmp_path)
    assert data.required_open_alpha.tolist() == [1.4, 0.7]
    assert data.still_short_alpha_one.tolist() == [True, False]
    summary = pd.read_csv(tmp_path / "p5_summary.tsv", sep="\t")
    assert summary.n.sum() == 2 and summary.internal_interruption_missing.sum() == 1
    with pytest.raises(ValueError, match="cohort"):
        metrics.enrich_long(
            df.assign(mechanism="not_under"), extra, dict(model_config=HEAD)
        )


def test_full_writers(tmp_path, monkeypatch):
    """Exercise all 12 arms, actual miniature forwards, checkpoints and TSV writers."""

    def caller(*args, **kwargs):
        """Provide the minimal v5 interface used by previous trajectory tests."""
        model = tiny_v5_basecaller()
        model.encoder.transformer_encoder = torch.nn.Sequential(torch.nn.Linear(8, 8))
        return model

    def update(model, optimizer, reader, part, start, cfg, epoch, weights, device, tag):
        """Inspect the actual training records and coefficients without training."""
        spec = metrics.ARMS[tag]
        assert model.length_head.integral_config.rate_beta == 0
        assert model.length_head.log_alpha.requires_grad
        assert weights.zero_nt_length_weight == spec["zero_nt_length_weight"]
        target = 12 if spec["timing"] == "local" else np.sqrt(8 * 12)
        assert np.allclose([r.s_local for r in part["length_train"]], target)
        assert part["sequence_train"] == [1, 2]
        return SimpleNamespace(global_step=2, losses={}), {}

    monkeypatch.setattr(training, "update", update)
    monkeypatch.setattr(base, "load_bonito_v5_model", caller)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "synthetic")
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: [])
    records = [
        replace(r, nominal_length_nt=n, true_length_nt=n)
        for r, n in zip(toy_records(tmp_path), (60, 150), strict=True)
    ]
    ids = [r.read_id for r in records]
    signals = {r.read_id: torch.randn(r.raw_signal_length) for r in records}
    full = pd.DataFrame(
        {
            NT: [60, 150],
            FILE: "file",
            "label_source": LABEL,
            "label_status": "poly_present",
            "valid_frames": [165, 200],
            "s_local": 12.0,
            "quality_tier": "tier_2",
            "speed_reliability": "stable",
        },
        index=pd.Index(ids, name="read_id"),
    )
    calls = full[[NT, FILE]].assign(early_status="poly_present")
    cfg = tmp_path / "config.toml"
    cfg.write_text("[standardisation]\nmean=0\nstdev=1\n")
    quality = tmp_path / "quality.tsv"
    full.assign(speed_log_sd=0.15).to_csv(quality, sep="\t")
    plan = dict(
        batch=2,
        hashes={},
        train_median=8.0,
        model_config=HEAD,
        manifest_schema="toy",
        loss=asdict(PolyLossWeights(length_loss="huber", lambda_location=0.0)),
    )
    out = tmp_path / "out"
    out.mkdir()
    job = SimpleNamespace(
        plan=plan,
        steps=2,
        limit=0.15,
        smoke=True,
        full=full,
        focus=[ids[1]],
        parent=dict(
            joint_config=dict(
                head_learning_rate=0.001,
                encoder_learning_rate=1e-5,
                s_local_source="manifest_s_local",
                v5b={},
                weight_decay=0.0,
            )
        ),
        initial="start",
        arms=metrics.ARMS,
        calls={150: calls, 100: calls},
        record=dict(seed=1, bonito="test", git="test", source_sha256="test"),
        out=out,
        raw=None,
        src=tmp_path,
        entries=[],
        orders={},
        prefix={},
        data=tmp_path / "data",
        work=tmp_path,
        files=dict(model_config=cfg, quality=quality),
    )
    study = SimpleNamespace(
        batch=2,
        seed=1,
        source=SimpleNamespace(model=None),
        records=[replace(records[0], split="train", s_local=8.0)],
        initialize=lambda model: "start",
        verify_weights=lambda: None,
    )
    draws = dict(length_train=records * 2, sequence_train=[1, 2])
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
    training.train(job, "cpu")
    for tag, spec in metrics.ARMS.items():
        file = out / tag / "final.pt"
        assert sha(file) == read_json(file.parent / "complete.json")["sha256"]
        ckpt = torch.load(file, map_location="cpu", weights_only=False)
        assert ckpt["joint_config"]["v5d"]["tag"] == tag
        assert (
            ckpt["loss_config"]["zero_nt_length_weight"]
            == spec["zero_nt_length_weight"]
        )
    for stage in cli.PRIORITIES[:5]:
        assert (out / f"{stage}_summary.tsv").is_file()
    df = pd.read_csv(out / "paired_summary.tsv", sep="\t")
    assert set(df.factor) == {
        "timing",
        "cap",
        "zero_weight",
        "training_only",
        "inference_only",
    }

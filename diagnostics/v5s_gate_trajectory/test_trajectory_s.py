"""V5-S synthetic tests, including real V5-R checkpoint serialization on CPU."""

import json
import random
import sys
from dataclasses import asdict, replace
from types import SimpleNamespace

import experiment_s as cli
import numpy as np
import pandas as pd
import pytest
import r_training
import s_training as train
import torch
from cohort import FILE, LABEL, NT, sha
from controls import initialize, sampling
from r_training import GateBatches
from s_metrics import PREFIX, design, endpoint_drift, first_flips, select_panel
from test_limits import HEAD, toy_records
from test_rate_m import caller
from trajectory import segment

from holypoly.models import model as base
from holypoly.models.paired_gate import install_gate
from holypoly.training import engine
from holypoly.training.data import ManifestSplit
from holypoly.training.losses import PolyLossWeights
from holypoly.training.sequence_data import SequenceRecord


def test_cli(monkeypatch):
    """A single invocation shares arms and cannot silently run training."""
    for stage, n in zip((*cli.PRIORITIES, "all"), (1, 2, 2, 4, 6, 6, 6), strict=True):
        cmd = ["run", stage, "--name", "new", "--source", "old"]
        monkeypatch.setattr(sys, "argv", cmd)
        args, stages = cli.options()
        assert not args.run
        arms, budgets = design(stages, False, args.steps)
        assert len(arms) == n
        for tag, spec in arms.items():
            assert (spec["rate_beta"] == 0.1) == tag.endswith("nearest")
            assert budgets[tag]["observations"] == [
                512,
                640,
                768,
                896,
                1024,
                1280,
                1536,
                1792,
                2048,
            ]
            assert budgets[tag]["start"] == (0 if tag.endswith("nearest") else 512)
    assert sum(q["end"] - q["start"] for q in budgets.values()) == 10240
    for extra in [
        ["--source", ".."],
        ["--steps", "512"],
        ["--steps", "1024", "--smoke"],
        ["--name", "a/b"],
        ["--dry-run", "--run"],
    ]:
        monkeypatch.setattr(sys, "argv", cmd + extra)
        with pytest.raises(SystemExit):
            cli.options()


def test_panel_and_flips():
    """Retain complete batches and the final partial batch for all long reads."""
    data = pd.DataFrame({NT: [0] * 50 + [20] * 50 + [150] * 17})
    panel = select_panel(data, 8, False)
    assert panel[NT].eq(150).sum() == 17
    assert list(panel.index) == [
        i for i in data.index if i // 8 in set(panel.index // 8)
    ]
    assert len(panel) < len(data)
    x = pd.DataFrame(
        dict(
            model="d10",
            read_id=["a", "b"] * 3,
            step=[512, 512, 640, 640, 768, 768],
            nominal_length_nt=150,
            focus=False,
            flip1=[0, 0, 0.6, 0, 0.4, 0],
        )
    )
    x["frequent_flips"] = x.flip1.ge(0.5)
    onset = first_flips(x).set_index("read_id")
    assert onset.first_frequent_step["a"] == 640
    assert np.isnan(onset.first_frequent_step["b"])


def test_historical_drift():
    """Keep a genuine 2048-step difference visible after a valid resume."""
    old = pd.DataFrame(
        {
            NT: [0, 150],
            "predicted_nt": [24.0, 150.0],
            "combined_nt": [0.0, 150.0],
            "focus": [False, True],
            "shared_status": "poly_present",
        }
    )
    rows = old.assign(predicted_nt=[24.0, 105.0], combined_nt=[0.0, 105.0])
    stats = endpoint_drift({"d10": {2048: rows}}, {"d10": old}).set_index("group")
    assert stats.loc["all", "above_001_nt"] == 1
    assert stats.loc["nt_150", "historical_hits10"] == 1
    assert stats.loc["prior_short", "current_hits10"] == 0


def test_resume_rejection():
    """A different status or length is never silently accepted at resume."""
    old = pd.DataFrame(
        {
            NT: [150],
            "s_used": [12.0],
            "valid_frames": [220],
            "predicted_nt": [104.0],
            "gate_coverage": [0.9],
            "shared_status": ["poly_present"],
            "alpha": [0.9],
        }
    )
    for changes in [
        dict(predicted_nt=103.0),
        dict(shared_status="failure"),
        dict(s_used=11.0),
        dict(gate_coverage=0.85),
    ]:
        with pytest.raises(ValueError, match="resume"):
            train.verify_replay("d10", old.assign(**changes), old)


def test_all_outputs(tmp_path, monkeypatch):
    """Resume toy R branches, mock updates, and check every smoke artifact."""
    torch.manual_seed(3)
    valid = [
        replace(rec, nominal_length_nt=nt, true_length_nt=nt)
        for rec, nt in zip(toy_records(tmp_path), (60, 150), strict=True)
    ]
    record = replace(valid[0], read_id="train", split=ManifestSplit.TRAIN)
    seq = SequenceRecord(
        record.read_id,
        record.pod5_path,
        record.split,
        record.raw_signal_length,
        0,
        120,
        "ACT",
        "digest",
        "ref",
    )
    signals = {r.read_id: torch.randn(r.raw_signal_length) for r in [record, *valid]}
    ids = [r.read_id for r in valid]
    full = pd.DataFrame(
        {
            FILE: "a",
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
    cfg = dict(
        head_learning_rate=0.001,
        encoder_learning_rate=1e-5,
        weight_decay=0.0,
        v5b={},
        lambda_basecall=0.1,
        unfreeze_last_layers=1,
    )
    config = tmp_path / "config.toml"
    config.write_text("[standardisation]\nmean=0\nstdev=1\n")
    weights = PolyLossWeights(
        length_loss="huber", lambda_location=0.0, zero_nt_length_weight=0.5
    )
    plan = dict(
        batch=2,
        training_seed=1,
        model_config=HEAD,
        gate_cut=0.5,
        manifest_schema="toy",
        windows_sha256="fake",
        loss=asdict(weights),
    )
    arms, budgets = design(cli.PRIORITIES, True, 2048)
    job = SimpleNamespace(
        source=tmp_path / "r",
        out=tmp_path / "s",
        parent=dict(joint_config=cfg),
        source_hash="r",
        meta={"source_sha256": "q"},
        receipt={"sha256": {}},
        refs={},
        endpoints={},
        record=dict(seed=1, bonito="test", git="test"),
        data=tmp_path / "data",
        work=tmp_path,
        files={"model_config": config},
        raw=None,
        steps=514,
        plan=plan,
        arms=arms,
        budgets=budgets,
        smoke=True,
        stages=cli.PRIORITIES,
        limit=0.15,
        full=full,
        panel=full,
        focus=[ids[1]],
        initial="common",
        calls={100: calls, 150: calls},
    )
    job.out.mkdir()
    study = SimpleNamespace(
        batch=2,
        seed=1,
        source=SimpleNamespace(model=None),
        verify_weights=lambda: None,
        initialize=lambda model: "common",
        members={"train": SimpleNamespace(nt=60)},
    )
    draws = dict(length_train=[record] * 1028, sequence_train=[seq] * 514)
    stream = dict(rows=draws, valid=valid, median=12.0, corrected=full.s_local)
    prepared = dict.fromkeys(["holdout100", "original"], stream)
    audit = sampling(study, segment(draws, 0, PREFIX, 2), 100)
    job.prefix = dict.fromkeys(prepared, json.loads(json.dumps(audit)))
    timing = pd.DataFrame(
        {"s_nearest2": 10.0}, index=pd.Index(["train", *ids], name="read_id")
    )
    cpu = torch.device("cpu")

    def reader(path, uid):
        """Supply a synthetic signal only for an expected ID."""
        return signals[uid]

    monkeypatch.setattr(train, "replay_inputs", lambda *args: study)
    monkeypatch.setattr(train, "inputs", lambda *args: (reader, prepared, timing))
    monkeypatch.setattr(base, "load_bonito_v5_model", caller)
    monkeypatch.setattr(engine, "require_single_cuda_device", lambda device: None)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "synthetic")
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: [])
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    previous = SimpleNamespace(
        **dict(vars(job), out=job.source, source_hash="q", steps=512)
    )
    for tag, spec in arms.items():
        if not budgets[tag]["start"]:
            continue
        (job.source / tag).mkdir(parents=True)
        model, opt = initialize(study, "common", dict(HEAD, rate_beta=0.0), cfg, cpu)
        install_gate(model, spec["gate_mode"])
        with torch.no_grad():
            model.length_head.gate_proj.weight.add_(0.05)
        for param in [model.length_head.gate_proj.weight, model.length_head.log_alpha]:
            opt.state[param].update(
                step=torch.tensor(512.0),
                exp_avg=torch.ones_like(param),
                exp_avg_sq=torch.ones_like(param),
            )
        r_training.checkpoint(previous, tag, model, opt, weights, audit, 12.0)
        key = tag + "/final.pt"
        job.receipt["sha256"][key] = sha(job.source / key)
        job.refs[tag], _ = train.evaluate(
            previous,
            tag,
            GateBatches(model, valid, reader, plan, spec, None, cpu),
            full.s_local,
            None,
        )
    seen = []

    def fake_update(model, opt, batches, heads, start, cfg, weights, device, tag):
        """Exercise both head paths without running the production training loop."""
        assert len(heads) == len(batches) == 2
        assert start == (0 if tag.endswith("nearest") else PREFIX)
        gate = model.length_head.gate_proj.weight
        if start:
            assert opt.state[gate]["exp_avg"].eq(1).all()
        for batch in batches:
            out = model.forward_poly(
                batch.signal, batch.raw_padding_mask, s_local=batch.s_local
            )
            assert torch.isfinite(out.length.length_nt).all()
        opt.state[gate]["step"] = start + 2
        seen.append(start)
        return SimpleNamespace(global_step=start + 2, losses={}), {}

    monkeypatch.setattr(train, "update", fake_update)
    train.train(job, cpu)
    assert sorted(seen) == [0, 0, 512, 512, 512, 512]
    for stage in job.stages:
        assert (job.out / f"{stage}_reads.tsv").exists()
        assert (job.out / f"{stage}_summary.tsv").exists()
    overview = pd.read_csv(job.out / "overview.tsv", sep="\t")
    assert set(overview.stage) == set(job.stages)
    assert (
        overview.loc[overview.stage.eq("p3"), "reference"].str.endswith("nearest")
    ).all()
    assert len(pd.read_csv(job.out / "resume_check.tsv", sep="\t")) == 4
    assert len(pd.read_csv(job.out / "p5_focus.tsv", sep="\t")) == 6
    for tag, b in budgets.items():
        saved = torch.load(
            job.out / tag / "final.pt", map_location="cpu", weights_only=False
        )
        assert saved["global_step"] == b["end"]
        assert (
            saved["joint_config"]["v5s"]["sampling"]["sequence_train"]["n"] == b["end"]
        )
        assert saved["branch_origin"]["global_step"] == b["start"]


def test_observation_rng(monkeypatch):
    """Restore all CPU random states and training mode even on evaluation error."""

    def stop(*args):
        """Draw from each generator, then cancel the forward."""
        torch.rand(1)
        np.random.random()
        random.random()
        model.eval()
        raise ValueError("interrupted")

    model = torch.nn.Linear(2, 2).train()
    frame = pd.DataFrame({NT: [150]})
    job = SimpleNamespace(
        full=frame,
        budgets={"x": {"end": 2}},
        arms={"x": {"cap_nt": 100}},
        calls={100: frame},
    )
    monkeypatch.setattr(train, "evaluate", stop)
    state = torch.get_rng_state(), np.random.get_state(), random.getstate()
    with pytest.raises(ValueError, match="interrupted"):
        train.observe(
            job,
            "x",
            2,
            model,
            lambda x: None,
            dict(valid=[], corrected=None),
            None,
            torch.device("cpu"),
        )
    assert model.training and torch.equal(state[0], torch.get_rng_state())
    assert np.array_equal(state[1][1], np.random.get_state()[1])
    assert state[1][2:] == np.random.get_state()[2:] and state[2] == random.getstate()

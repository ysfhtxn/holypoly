"""Synthetic CPU tests of trajectory inputs, endpoint checkpoints and interventions."""

import sys
from dataclasses import asdict, replace
from types import SimpleNamespace

import bonito.util
import frozen
import numpy as np
import pandas as pd
import pytest
import stages
import torch
import tracking
from backgrounds import extension_plan
from cohort import LABEL, NT, read_json, sha
from controls import ARMS, sampling, specs
from quick import FIELDS
from test_limits import HEAD, toy_records
from tracking import TAGS, annotate, cache_reader, streams

from holypoly.models import model as base
from holypoly.models.model import HolypolyModel
from holypoly.training.losses import PolyLossWeights
from holypoly.training.v5b_sampling import fingerprint
from tests.isolated.helpers import tiny_v5_basecaller


def test_cli(monkeypatch):
    """Require explicit execution, simple names and a valid stage."""
    args = ["stages.py", "train", "--source", "prev", "--name", "example"]
    monkeypatch.setattr(sys, "argv", args)
    assert not stages.options().run
    for more in (["--name", "../x"], ["--run", "--dry-run"], ["--steps", "12"]):
        monkeypatch.setattr(sys, "argv", args + more)
        with pytest.raises(SystemExit):
            stages.options()


def test_cached_subset(tmp_path):
    """Allow unrequested rows and reject missing IDs, duplicate files and tampering."""
    root = tmp_path / "raw"
    root.mkdir()
    path = root / "fixture"
    path.touch()
    row = SimpleNamespace(
        read_id="b", split="train", pod5_path=path, raw_signal_length=4
    )
    sets = dict(length_train=[row], sequence_train=[row])
    cache = tmp_path / "cache"
    cache.mkdir()
    file = cache / "selected.npz"
    np.savez(
        file,
        read_ids=["a", "b"],
        offsets=[0, 6, 10],
        signal=np.arange(10, dtype=np.float32),
    )
    entry = dict(path=str(path), count=2, name=file.name, sha256=sha(file))
    read = cache_reader(sets, root, tmp_path, [entry])
    assert torch.equal(read(path, "b"), torch.arange(6, 10, dtype=torch.float32))
    with pytest.raises(KeyError):
        read(path, "a")
    for entries in ([entry, entry], [dict(entry, sha256="bad")], []):
        with pytest.raises(ValueError):
            cache_reader(sets, root, tmp_path, entries)
    row.read_id = "missing"
    with pytest.raises(ValueError, match="absent"):
        cache_reader(sets, root, tmp_path, [entry])


def test_train_prefix(monkeypatch):
    """Reject a different 512-step prefix even if the endpoint budget matches."""
    study = SimpleNamespace(batch=1, members={}, records=[])
    outputs = {}
    prior = {}
    orders = {}
    for name, length in (("original", 150), ("holdout100", 100)):
        records = [
            SimpleNamespace(read_id=f"{name}_{i}", split="train") for i in range(2048)
        ]
        study.members.update({r.read_id: SimpleNamespace(nt=length) for r in records})
        keys = ["length_train", "sequence_train"]
        outputs[length] = (
            {k: records for k in keys},
            {k: dict(full_order=k) for k in ("sequence", "length")},
        )
        audit = sampling(study, {k: records[:512] for k in keys}, length)
        for s in audit.values():
            s["counts"] = {str(length): 512}
        prior[name] = audit
        orders[name] = {k: k.split("_")[0] for k in keys}
    monkeypatch.setattr(tracking, "schedule_for", lambda s, cap, budget: [outputs[cap]])
    plan = dict(order=fingerprint([]), orders=orders)
    args = study, pd.DataFrame(), plan, prior, 2048
    schedules, _, sets, _ = streams(*args)
    assert len(sets["sequence_train"]) == 4096
    assert len(schedules["holdout100"]["length_train"]) == 2048
    prior["holdout100"]["sequence_train"]["order"] = "wrong"
    with pytest.raises(ValueError, match="512-step order"):
        streams(*args)


def test_short():
    """Separate joint hits, regression hits, zeros and failures."""
    frame = pd.DataFrame(
        dict(
            nominal_length_nt=[0, 0, 20, 40, 60, 100],
            model="c0",
            predicted_nt=[0.0, 0.0, 20.0, 40.0, 60.0, 100.0],
            shared_status=[
                "poly_present",
                "failure",
                "zero_nt",
                "poly_present",
                "poly_present",
                "poly_present",
            ],
            label_status=["zero_nt"] * 2 + ["poly_present"] * 4,
            s_local=6.0,
            valid_frames=100,
            gate_sum=[0.0, 0.0, 20.0, 40.0, 60.0, 100.0],
            alpha=1.0,
            rate_correction_nt=0.0,
        )
    )
    plan = dict(model_config=HEAD, settings=dict(calibration=dict(sample_rate_hz=5000)))
    df = annotate(frame, plan, 2048)
    assert df.mean_rate.isna().sum() == 2
    result = frozen.short_calls(df)["p4_summary"].set_index(NT)
    assert result.loc[0, "false_positive"] == 1 and result.loc[0, "failures"] == 1
    assert (
        result.loc[20, "missed_positive"] == 1 and result.loc[20, "within10_pct"] == 100
    )
    assert result.loc[20, "joint_hit10_pct"] == 0 and 100 not in result.index


def test_pipeline(tmp_path, monkeypatch):
    """Check CPU forwards, checkpoint round trips and probes with stub updates."""

    def caller(*a, **kwargs):
        """Supply a tiny architecture with one block."""
        model = tiny_v5_basecaller()
        model.encoder.transformer_encoder = torch.nn.Sequential(torch.nn.Linear(8, 8))
        return model

    def update(model, optimizer, reader, part, start, cfg, epoch, weights, device, tag):
        """Verify the arm configuration without running training on the CPU."""
        assert model.length_head.integral_config.rate_beta == ARMS[tag]["rate_beta"]
        assert model.length_head.log_alpha.requires_grad
        assert len(part["sequence_train"]) == 2
        return SimpleNamespace(global_step=2, losses={}), {}

    monkeypatch.setattr(tracking, "update", update)
    monkeypatch.setattr(base, "load_bonito_v5_model", caller)
    monkeypatch.setattr(bonito.util, "load_symbol", lambda *a: caller)
    monkeypatch.setattr(bonito.util, "set_config_defaults", lambda cfg: cfg)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "synthetic")
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: [])
    src = tmp_path / "src"
    (src / "cache").mkdir(parents=True)
    train = tmp_path / "train"
    train.mkdir()
    records = [
        replace(
            rec,
            nominal_length_nt=nt,
            true_length_nt=nt,
            chunk_start_sample=600,
            chunk_end_sample=rec.chunk_end_sample + 600,
            raw_signal_length=rec.raw_signal_length + 600,
            model_input_samples=6012,
        )
        for nt, rec in zip((60, 150), toy_records(tmp_path), strict=True)
    ]
    ids = [r.read_id for r in records]
    lengths = [r.raw_signal_length for r in records]
    data = [
        np.random.default_rng(i).normal(size=n).astype("float32")
        for i, n in enumerate(lengths)
    ]
    cache = src / "cache" / "toy.npz"
    np.savez(
        cache,
        read_ids=ids,
        signal=np.concatenate(data),
        offsets=np.r_[0, np.cumsum(lengths)],
    )
    entries = [dict(name="toy.npz", path="file", count=2, sha256=sha(cache))]
    full = pd.DataFrame(
        dict(
            nominal_length_nt=[60, 150],
            pod5_file_id="file",
            label_source=LABEL,
            label_status="poly_present",
            quality_tier="tier_2",
            speed_reliability="stable",
            valid_frames=[165, 200],
            s_local=12.0,
            chunk_start_sample=600,
            chunk_end_sample=lengths,
        ),
        index=pd.Index(ids, name="read_id"),
    )[FIELDS]
    cfg = tmp_path / "config.toml"
    cfg.write_text("[standardisation]\nmean=0\nstdev=1\n")
    head = HolypolyModel(caller(), **HEAD).head_config
    head["s_local_clamp"] = list(head["s_local_clamp"])
    plan = dict(
        training_seed=1,
        settings=dict(chunk_size_samples=6012, calibration=dict(sample_rate_hz=5000)),
        batch=2,
        model_config=head,
        standardisation=dict(mean=0, stdev=1),
        manifest_schema="toy",
        loss=asdict(PolyLossWeights(length_loss="huber", lambda_location=0.0)),
    )
    record = dict(
        observations=(0, 2),
        seed=1,
        git="fixture",
        bonito="toy",
        source_sha256="prior",
        steps=2,
        smoke=True,
        panel_order=fingerprint(ids),
        validation_order=fingerprint(ids),
        controls=specs(TAGS),
    )
    parent = dict(
        joint_config=dict(
            head_learning_rate=0.001,
            encoder_learning_rate=1e-5,
            weight_decay=0.0,
            v5b={},
        )
    )
    j = SimpleNamespace(
        parent=parent,
        files=dict(model_config=cfg),
        initial="init",
        out=train,
        record=record,
        work=tmp_path,
        data=tmp_path / "raw",
        raw=None,
        steps=2,
        plan=plan,
        orders={},
        baseline=dict(sampling={}),
        panel=full,
        full=full,
        src=src,
        entries=entries,
    )
    study = SimpleNamespace(
        seed=1,
        batch=2,
        source=SimpleNamespace(model=None),
        verify_weights=lambda: None,
        initialize=lambda m: "init",
    )
    draws = dict(length_train=list(range(4)), sequence_train=list(range(2)))
    schedules = dict(original=draws, holdout100=draws)
    monkeypatch.setattr(tracking, "replay_inputs", lambda *a: study)
    monkeypatch.setattr(
        tracking,
        "streams",
        lambda *a: (
            schedules,
            dict.fromkeys(schedules, {}),
            {},
            dict(zip(ids, records, strict=True)),
        ),
    )
    monkeypatch.setattr(
        tracking,
        "cache_reader",
        lambda *a: lambda path, uid: torch.from_numpy(data[ids.index(uid)]),
    )
    tracking.train(j, "cpu")
    assert len(pd.read_csv(train / "p1_reads.tsv", sep="\t")) == 16
    receipt = dict(
        stages=stages.TRAIN,
        smoke=True,
        sha256={
            str(p.relative_to(train)): sha(p) for p in train.rglob("*") if p.is_file()
        },
    )
    j.out = tmp_path / "probe"
    j.out.mkdir()
    j.stages = stages.PROBE
    j.source = train
    j.receipt = receipt
    j.old = record
    j.seed = 15
    j.smoke = False
    with pytest.raises(ValueError, match="matching"):
        stages.probe_inputs(j)
    j.smoke = True
    stages.probe_inputs(j)
    j.probes = full.assign(
        nt_per_unit=0.5,
        matching_spans=["[[600,1589]]", "[[600,1800]]"],
        duration_ms=[197.8, 240.0],
        duration_band="toy",
    )
    j.spec = extension_plan(j.probes, j.plan)
    frozen.probe(j, "cpu")
    for name, count in (("p2", 24), ("p3", 40), ("p4", 4)):
        assert len(pd.read_csv(j.out / f"{name}_reads.tsv", sep="\t")) == count
        assert (j.out / f"{name}_summary.tsv").is_file()
    assert read_json(train / "c2" / "complete.json")["steps"] == 2

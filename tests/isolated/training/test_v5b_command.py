"""Synthetic archive preflight and paired V5-B data flow, without a training job."""

import csv
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader

from holypoly.datasets import prepare_sequence
from holypoly.datasets.prepare import write_table
from holypoly.datasets.prepare_sequence import sha256
from holypoly.training import joint_command, v5b_command
from holypoly.training.data import load_training_manifest
from holypoly.training.sequence_data import load_sequence_manifest
from holypoly.training.v5b_experiment import Experiment
from holypoly.training.v5b_inputs import resolve_inputs
from tests.isolated.datasets.test_prepare_sequence import sequence_setup


def table(path):
    """Read one synthetic TSV."""
    with path.open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


@pytest.fixture
def study(tmp_path):
    """Emulate a completed V5-A bundle with an independently ordered sequence stream."""
    options, _, data, work, manifest = sequence_setup(tmp_path)
    prepare_sequence.prepare(options)
    head = table(work / options.output_dir / "sequence_manifest.tsv")
    lengths = table(manifest)
    dataset = work / "v5a"
    archive = work / "valid"
    model = work / "basecaller"
    for folder in [
        dataset / "length",
        dataset / "sequence",
        dataset / "timing",
        archive,
        model,
    ]:
        folder.mkdir(parents=True)
    length_rows = []
    seq_rows = []
    quality = []
    audit = []
    by_id = {r["read_id"]: r for r in head}
    for old in lengths:
        seq = by_id[old["read_id"]]
        for nt in (0, 20):
            for i in range(8 if old["split"] == "train" else 2):
                uid = f"{old['read_id']}-{nt}-{i}"
                row = dict(
                    old,
                    read_id=uid,
                    model_input_samples=12000,
                    nominal_length_nt=nt,
                    training_length_nt=nt,
                    true_length_nt=nt,
                    poly_type="polyA" if nt else "none",
                    label_status="poly_present" if nt else "zero_nt",
                    s_local=12,
                )
                length_rows.append(row)
                if i != 2:
                    seq_rows.append(dict(seq, read_id=uid))
                tier = "tier_2" if i < 4 else "tier_3"
                quality.append(
                    dict(
                        read_id=uid,
                        quality_tier=tier,
                        speed_reliability="variable" if i > 5 else "stable",
                        s_local=12,
                        timing_failure_reason="",
                        start_sample=row["chunk_start_sample"],
                        end_sample=row["chunk_end_sample"],
                    )
                )
                audit.append(
                    dict(
                        read_id=uid,
                        split=row["split"],
                        quality_tier=tier,
                        label_status=row["label_status"],
                        label_source=row["label_source"],
                        nominal_length_nt=nt,
                        pod5_file_id=row["pod5_file_id"],
                        timing_failure_reason="",
                        zero_control="hard_negative" if not nt and i >= 4 else "",
                    )
                )
    quality.append(
        dict(
            quality[0],
            read_id="excluded",
            speed_reliability="missing",
            s_local="",
            timing_failure_reason="no_window",
            quality_tier="tier_3",
        )
    )
    audit.append(
        dict(
            audit[0],
            read_id="excluded",
            timing_failure_reason="no_window",
            quality_tier="tier_3",
        )
    )
    length = archive / "manifest.tsv"
    sequence = archive / "sequence_manifest.tsv"
    write_table(length, length_rows, list(length_rows[0]))
    for row in seq_rows:
        row["source_manifest_sha256"] = sha256(length)
    write_table(sequence, list(reversed(seq_rows)), list(seq_rows[0]))
    write_table(dataset / "quality.tsv", list(reversed(quality)), list(quality[0]))
    write_table(dataset / "read_audit.tsv", audit, list(audit[0]))
    files = {
        "length_manifest": "length/manifest.tsv",
        "sequence_manifest": "sequence/sequence_manifest.tsv",
        "quality": "quality.tsv",
        "read_audit": "read_audit.tsv",
        "timing_reference_manifest": "timing/timing_reference.tsv",
        "timing_reference_summary": "timing/summary.json",
    }
    artifacts = {}
    for key, rel in files.items():
        path = dataset / rel
        if not path.exists():
            path.write_text(key)
        artifacts[key] = {"path": str(path), "sha256": sha256(path)}
    (dataset / "v5_a_dataset.json").write_text(
        json.dumps(
            dict(
                workflow="head-poly-v5-a",
                status="complete",
                artifacts=artifacts,
                source_artifacts=artifacts,
                counts={"all": {"reads": len(quality)}},
                settings={"chunk_size_samples": 12000},
            )
        )
    )
    (archive / "summary.json").write_text(
        json.dumps(
            dict(
                source_length_sha256=artifacts["length_manifest"]["sha256"],
                source_sequence_sha256=artifacts["sequence_manifest"]["sha256"],
                timing_table_sha256=artifacts["timing_reference_manifest"]["sha256"],
                excluded_missing_s_local=1,
                length_split_counts={"train": 16, "validation": 4, "test": 4},
            )
        )
    )
    (model / "config.toml").write_text(
        "[model.seqdist]\nstate_len=1\n[model.encoder.transformer_encoder]\ndepth=2\n"
        "[standardisation]\nmean=0\nstdev=1\n"
    )
    (model / "weights_1.tar").write_text("synthetic")
    provenance = work / "provenance.json"
    run_summary = work / "run_summary.json"
    run_summary.write_text(json.dumps({"pod5_root": str(data)}))
    inputs = dict(
        length_manifest=length,
        sequence_manifest=sequence,
        model_config=model / "config.toml",
        bonito_weights=model / "weights_1.tar",
        run_summary=run_summary,
    )
    provenance.write_text(
        json.dumps(
            dict(
                split="validation",
                labels="construct_nominal_weak_supervision",
                joint_config=dict(s_local_source="manifest_s_local"),
                files={k: str(v) for k, v in inputs.items()},
                sha256={k: sha256(v) for k, v in inputs.items()},
            )
        )
    )
    args = [
        "--config",
        str(options.config),
        "--dataset-dir",
        "v5a",
        "--run-id",
        "unit",
        "--provenance",
        str(provenance),
        "--batch-size",
        "4",
    ]
    return args, work, data


def test_preflight_all(study, monkeypatch):
    """Neither model, signals, test prediction nor output directory are touched."""
    args, work, _ = study

    def forbidden(*args, **kwargs):
        raise AssertionError("preflight opened a runtime resource")

    monkeypatch.setattr(torch, "load", forbidden)
    monkeypatch.setattr(torch.cuda, "device_count", forbidden)
    monkeypatch.setattr(joint_command, "Pod5SignalReader", forbidden)
    monkeypatch.setattr(joint_command, "load_bonito_v5_model", forbidden)
    before = set(work.rglob("*"))
    report = v5b_command.run(v5b_command.build_parser().parse_args(args))
    assert set(work.rglob("*")) == before
    assert report["mode"] == "dry_run" and report["steps_per_arm"] == 12
    assert report["test_evaluated"] is False and report["excluded"] == {
        "train:no_window": 1
    }
    assert report["validation"] == {"length": 4, "sequence": 4}
    for stream in ["length", "sequence"]:
        for info in report["preflight"]["B"][stream]["strata"].values():
            assert "tier_3" not in info["tier"]
        assert (
            len({a[stream]["nominal_sha256"] for a in report["preflight"].values()})
            == 1
        )
    assert report["preflight"]["B"]["sequence"]["strata"]["20"]["eligible"] == 3
    assert report["preflight"]["C"]["length"]["strata"]["0"]["hard_negative"] == 4
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert v5b_command.main([*args, "--run"]) == 2
    assert not (work / "logs").exists()


def test_shell_smoke_preflight(study):
    """Verify the public shell entry and bounded smoke policy."""
    args, work, _ = study
    result = subprocess.run(
        ["bash", "scripts/run_v5b_training.sh", *args, "--smoke-steps", "2"],
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout.splitlines()[-1])
    assert report["epochs"] == 1 and report["steps_per_arm"] == 2
    assert report["validation"] == {"length": 2, "sequence": 2}
    assert not (work / "results").exists()


def test_external_signal_root(study, tmp_path):
    """Use the signed acquisition directory when data and POD5 roots differ."""
    args, work, data = study
    config = Path(args[1])
    raw = tmp_path / "other_data"
    raw.mkdir()
    config.write_text(config.read_text().replace(str(data), str(raw)))
    report = v5b_command.run(v5b_command.build_parser().parse_args(args))
    assert report["validation"]["length"] == 4
    (work / "run_summary.json").write_text("{}")
    with pytest.raises(ValueError, match="run summary hash mismatch"):
        v5b_command.run(v5b_command.build_parser().parse_args(args))


@pytest.mark.parametrize(
    "variant",
    ["bad_parent", "wrong_id", "wrong_split", "incomplete", "corrupt", "occupied"],
)
def test_reject_bad_archive(study, variant):
    """Fail closed before training when the cohort, bundle or output path changes."""
    args, work, _ = study
    bundle = work / "v5a/v5_a_dataset.json"
    meta = json.loads(bundle.read_text())
    if variant == "bad_parent":
        meta["source_artifacts"]["sequence_manifest"]["sha256"] = "0" * 64
    elif variant in ("wrong_id", "wrong_split"):
        path = work / "v5a/read_audit.tsv"
        rows = table(path)
        if variant == "wrong_id":
            rows[0]["read_id"] = rows[1]["read_id"]
        else:
            rows[0]["split"] = "test"
        write_table(path, rows, list(rows[0]))
        meta["artifacts"]["read_audit"]["sha256"] = sha256(path)
    elif variant == "incomplete":
        meta["status"] = "building"
    elif variant == "corrupt":
        (work / "v5a/quality.tsv").write_text("changed")
    else:
        (work / "models/unit-s20260923-C").mkdir(parents=True)
    bundle.write_text(json.dumps(meta))
    with pytest.raises((ValueError, FileExistsError)):
        v5b_command.run(v5b_command.build_parser().parse_args(args))


def test_epoch_orders_and_raw_results(study):
    """Replay actual DataLoader indices without reading a POD5 or training a model."""
    _, work, data = study
    src = resolve_inputs(work / "v5a", work / "provenance.json", work, data)
    records = load_training_manifest(src.length)
    seqs = load_sequence_manifest(
        src.sequence, records, source_manifest_sha256=sha256(src.length), data_root=data
    )
    exp = Experiment(src, ("A", "B", "C"), 42, 2, 4, 0.5, 0)
    joint = {
        k + "_sha256": src.hashes[k]
        for k in ("length_manifest", "sequence_manifest", "model_config")
    }
    joint["s_local_source"] = "manifest_s_local"
    exp.prepare(records, seqs, joint)
    for arm in exp.arms:
        exp.arm = arm
        path = work / arm
        path.mkdir()
        loaders = {
            k: DataLoader(
                range(len(v)),
                batch_size=4 if k == "length" else 1,
                sampler=exp.sampler(k, True),
            )
            for k, v in exp.training.items()
        }
        for epoch in (1, 2):
            exp.begin(epoch, path)
            for k, loader in loaders.items():
                order = torch.cat(list(loader)).tolist()
                assert order == exp.indices[k]
                if arm == "B":
                    assert all(exp.training[k][i].tier != "tier_3" for i in order)
            batch = SimpleNamespace(
                read_ids=[r.read_id for r in exp.validation["length"]]
            )
            logits = torch.tensor([[0.0, 1.0, 0.0]] * 4)
            output = SimpleNamespace(
                length=SimpleNamespace(
                    length_nt=torch.tensor([12.0, 0.0, 20.0, 15.0]),
                    status_logits=logits,
                ),
                location=SimpleNamespace(status_logits=logits),
            )
            exp.observe(batch, output)
            metrics = exp.finish(
                path,
                epoch,
                4 * epoch,
                16,
                dict(
                    sequence_examples=4,
                    sequence_unique_reads=len(set(exp.indices["sequence"])),
                ),
                dict(sequence_examples=4, reference_edit_rate=0.05),
            )
            assert metrics["mean_abs_nt"] == 2.5
            rows = table(path / f"validation_{epoch:04d}.tsv")
            assert (
                float(rows[0]["regression_length_nt"]) == 12
                and rows[0]["shared_status"] == "zero_nt"
            )
            assert all(r["split"] == "validation" for r in rows)
    assert set(exp.final) == set(exp.arms)


def test_comparison_uses_final_paired_outputs(study, monkeypatch):
    """Simulate returned validation summaries without a GPU or training loop."""
    args, work, _ = study
    calls = []

    def fake_joint(settings, *, experiment):
        """Return three distinct deterministic sets of raw weak-label differences."""
        arm = experiment.arm
        calls.append(arm)
        assert not settings.dry_run and not settings.resume
        assert settings.initialize_from is None and settings.unfreeze_last_layers == 1
        assert settings.batch_size == 4 and settings.sequence_batch_size == 1
        assert settings.lambda_status == settings.lambda_length == 1
        assert settings.lambda_basecall == 0.1
        settings.dry_run = True
        result = original(settings, experiment=experiment)
        directory = Path(result["result_dir"])
        directory.mkdir(parents=True)
        experiment.initialize(torch.nn.Identity())
        experiment.begin(3, directory)
        delta = {"A": 11, "B": 8, "C": 7}[arm]
        logits = torch.tensor([[1.0, 0.0, 0.0]] * 4)
        experiment.observe(
            SimpleNamespace(
                read_ids=[r.read_id for r in experiment.validation["length"]]
            ),
            SimpleNamespace(
                location=SimpleNamespace(status_logits=logits),
                length=SimpleNamespace(
                    status_logits=logits,
                    length_nt=torch.tensor([0.0, 0.0, 20.0 + delta, 20.0 + delta]),
                ),
            ),
        )
        experiment.finish(
            directory,
            3,
            12,
            16,
            dict(
                sequence_examples=4,
                sequence_unique_reads=len(set(experiment.indices["sequence"])),
            ),
            dict(sequence_examples=4, reference_edit_rate=0.02),
        )
        return result

    original = joint_command.run
    monkeypatch.setattr(joint_command, "run", fake_joint)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    report = v5b_command.run(v5b_command.build_parser().parse_args([*args, "--run"]))
    assert calls == ["A", "B", "C"]
    assert report["study_budget"]["total_steps"] == 36
    assert report["paired_equal_positive"]["C-A"]["mean_abs_nt"]["difference"] == -4.0
    assert report["paired_equal_positive"]["B-A"]["within_10"]["difference"] == 1.0
    assert Path(report["comparison_path"]).is_relative_to(work)
    assert not list(work.rglob("sequence_test_epoch*"))
    assert (
        json.loads(Path(report["comparison_path"]).read_text())["test_evaluated"]
        is False
    )


def test_seeded_initialization_guard(study):
    """Reject different starting parameters without ever loading a basecaller."""
    _, work, data = study
    src = resolve_inputs(work / "v5a", work / "provenance.json", work, data)
    ex = Experiment(src, ("A", "B", "C"), 42, 1, 4, 0.5, 0)
    model = torch.nn.Linear(2, 1)
    original = ex.initialize(model)
    assert ex.initialize(model) == original
    with torch.no_grad():
        model.bias.add_(1)
    with pytest.raises(ValueError, match="initial model parameters"):
        ex.initialize(model)

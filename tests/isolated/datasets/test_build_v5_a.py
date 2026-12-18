"""Synthetic V5-A round trips, original V4 compatibility and read guards."""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from pathlib import Path

import pod5
import pysam
import pytest

from holypoly.datasets import build, build_v5_a, prepare
from holypoly.datasets.prepare_sequence import sha256
from holypoly.training.data import load_training_manifest
from holypoly.training.dataset_bundle import resolve_dataset_bundle
from tests.isolated.datasets.test_build import bundle_setup
from tests.isolated.datasets.test_build_strict_poly_dataset import (
    strict_fixture as strict_fixture,
)
from tests.isolated.training.test_integral_data_flow import write_window_speed_table


def _rows(path: Path) -> list[dict[str, str]]:
    """Read one synthetic tabular artifact."""
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


@pytest.fixture
def forward(strict_fixture):
    """Pair an unchanged forward subset with its own reference-head windows."""
    old, data, work, lengths, sequences = strict_fixture
    lengths = [row for row in lengths if row["orientation"] == "forward"]
    sequences = [row for row in sequences if row["orientation"] == "forward"]
    lengths[0].update(
        nominal_length_nt=50,
        training_length_nt=50,
        true_length_nt=50,
        label_status="poly_present",
        poly_type="polyA",
    )
    # Swap weak labels only. The waveform with support must become a hard negative.
    lengths[3].update(
        nominal_length_nt=0,
        training_length_nt=0,
        true_length_nt=0,
        label_status="zero_nt",
        poly_type="none",
    )
    prepare.write_table(old.source_manifest, lengths, prepare.FIELDS)
    for row in sequences:
        row["source_manifest_sha256"] = sha256(old.source_manifest)
    # V4 sequence supervision may be a subset. Order need not match either.
    prepare.write_table(
        old.source_sequence_manifest, reversed(sequences[1:]), list(sequences[0])
    )
    calibration = work / "calibration.json"
    calibration.write_text(
        json.dumps(
            dict(
                acquisition_sha256=hashlib.sha256(b"synthetic").hexdigest(),
                sample_rate_hz=5000,
                level_center_pa=60,
                level_scale_pa=3,
            )
        )
    )
    args = build_v5_a.build_parser().parse_args(
        [
            "--data-root",
            str(data),
            "--work-root",
            str(work),
            "--source-manifest",
            str(old.source_manifest),
            "--source-sequence-manifest",
            str(old.source_sequence_manifest),
            "--calibration",
            str(calibration),
            "--no-progress",
            "--output-dir",
            "metadata/v5-a",
        ]
    )
    return args, data, work


def test_roundtrip_independent_evidence_and_zero_conflict(forward):
    """All IDs and bytes survive, even when weak targets contradict the signal."""
    args, data, work = forward
    before = {path: sha256(path) for path in [*data.iterdir(), *work.iterdir()]}
    args.run = True
    result = build_v5_a.run(args)
    output = work / args.output_dir
    for source, relative in [
        (args.source_manifest, "length/manifest.tsv"),
        (args.source_sequence_manifest, "sequence/sequence_manifest.tsv"),
    ]:
        assert source.read_bytes() == (output / relative).read_bytes()
    assert result["status"] == "complete" and result["sequence_reads"] == 5
    assert before == {path: sha256(path) for path in before}
    assert resolve_dataset_bundle(output, work_root=work, data_root=data) == (
        "head-poly-v5-a",
        ".",
        12000,
    )
    original = _rows(args.source_manifest)
    rows = _rows(output / "quality.tsv")
    audit = _rows(output / "read_audit.tsv")
    assert len(rows) == len(audit) == result["counts"]["all"]["reads"] == 6
    assert [row["read_id"] for row in rows] == [row["read_id"] for row in original]
    assert (
        not {"split", "label_status", "nominal_length_nt", "predicted_length_nt"}
        & rows[0].keys()
    )
    for source, quality, joined in zip(original, rows, audit, strict=True):
        assert quality["status"] == "ok"
        assert quality["start_sample"] == source["chunk_start_sample"]
        assert quality["end_sample"] == source["chunk_end_sample"]
        assert float(quality["s_local"]) == float(quality["speed_median"]) == 10
        assert quality["speed_reliability"] == "stable"
        assert json.loads(quality["speed_windows"]) == [10, 10, 10]
        assert joined["split"] == source["split"]
        assert joined["label_status"] == source["label_status"]
    assert audit[3]["zero_control"] == "hard_negative"
    assert audit[3]["zero_conflict"] == "True" and audit[3]["nominal_length_nt"] == "0"
    assert rows[3]["matching_spans"] == rows[4]["matching_spans"]
    assert rows[3]["platform_count"] == "1"
    assert rows[3]["excess_background"] == "True"
    assert json.loads(rows[3]["tier_reasons"]) and rows[3]["quality_tier"] == "tier_3"
    assert audit[0]["zero_control"] == "" and audit[0]["label_status"] == "poly_present"
    assert result["counts"]["nominal:0"]["zero:hard_negative"] == 1
    with pytest.raises(ValueError, match="new external"):
        build_v5_a.run(args)
    args.output_dir = Path("metadata/repeat")
    args.workers = 2
    build_v5_a.run(args)
    assert (output / "quality.tsv").read_bytes() == (
        work / args.output_dir / "quality.tsv"
    ).read_bytes()
    (output / "quality.tsv").write_text("tampered")
    with pytest.raises(ValueError, match="hash mismatch"):
        resolve_dataset_bundle(output, work_root=work, data_root=data)


def test_preflight_only_and_oversize_no_partial_selection(forward, monkeypatch):
    """Default and rejected plans do not open either raw input or create files."""
    args, data, work = forward

    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected raw data scan")

    monkeypatch.setattr(pysam, "AlignmentFile", forbidden)
    monkeypatch.setattr(pod5, "Reader", forbidden)
    plan = build_v5_a.run(args)
    assert plan["status"] == "planned" and plan["resources"]["pod5_reads"] == 6
    args.run, args.max_reads = True, 5
    with pytest.raises(ValueError, match="truncate"):
        build_v5_a.run(args)
    assert not (work / args.output_dir).exists()
    (work / "unsafe").symlink_to(data, target_is_directory=True)
    args.output_dir = Path("unsafe/out")
    with pytest.raises(ValueError, match="new external"):
        build_v5_a.run(args)


@pytest.mark.parametrize("source", ["inline", "table"])
def test_original_speed_and_explicit_missing_survive_new_measurement(forward, source):
    """A new 10 samples/base measurement cannot replace 12 or a missing value."""
    args, _, work = forward
    manifest = args.source_manifest
    if source == "inline":
        lengths = _rows(manifest)
        for row in lengths[1:]:
            row["s_local"] = 12
        prepare.write_table(manifest, lengths, [*prepare.FIELDS, "s_local"])
        sequences = _rows(args.source_sequence_manifest)
        for row in sequences:
            row["source_manifest_sha256"] = sha256(manifest)
        prepare.write_table(
            args.source_sequence_manifest, sequences, list(sequences[0])
        )
    else:
        table = work / "timing/timing_reference.tsv"
        args.s_local_manifest = table
        summary = write_window_speed_table(
            table, manifest, load_training_manifest(manifest)
        )
        references = _rows(table)
        references[0].update(
            reference_available=0,
            reference_status="missing_moves",
            reference_samples_per_base="",
            reference_log_rate_sd="",
        )
        prepare.write_table(table, reversed(references), list(references[0]))
        summary["timing_table_sha256"] = sha256(table)
        (table.parent / "summary.json").write_text(json.dumps(summary))
    args.run = True
    build_v5_a.run(args)
    first, second, *_ = _rows(work / args.output_dir / "quality.tsv")
    assert first["s_local"] == "" and first["speed_reliability"] == "missing"
    assert first["timing_failure_reason"] == (
        "missing_moves" if source == "table" else "missing_manifest_s_local"
    )
    assert float(second["s_local"]) == 12 and float(second["speed_median"]) == 10
    assert second["timing_failure_reason"] == "source_timing_disagreement"
    assert second["quality_tier"] == "tier_3"
    if source == "table":
        args.output_dir = Path("metadata/invalid-speed")
        table.write_text(table.read_text() + "\n")
        with pytest.raises(ValueError, match="hash mismatch"):
            build_v5_a.run(args)


def test_failed_audit_never_publishes_a_complete_bundle(forward, monkeypatch):
    """Record a partial failure and refuse it at the training preflight."""
    args, data, work = forward
    args.run = True

    def broken(*args):
        raise RuntimeError("synthetic read failure")

    monkeypatch.setattr(build_v5_a, "audit_timing", broken)
    with pytest.raises(RuntimeError, match="synthetic"):
        build_v5_a.run(args)
    output = work / args.output_dir
    summary = json.loads((output / build_v5_a.V5_A_SUMMARY).read_text())
    assert summary["status"] == "failed" and "artifacts" not in summary
    with pytest.raises(ValueError, match="incomplete"):
        resolve_dataset_bundle(output, work_root=work, data_root=data)


@pytest.mark.parametrize(
    "problem", ["split", "hash", "reverse", "truncated", "duplicate"]
)
def test_reject_unpaired_or_incompatible_v4(forward, problem):
    """Reject invalid inputs as a cohort, with no implicit filtering."""
    args, _, work = forward
    sequence = problem in {"split", "hash"}
    path = args.source_sequence_manifest if sequence else args.source_manifest
    rows = _rows(path)
    if problem == "split":
        rows[0]["split"] = "train"
    elif problem == "hash":
        rows[0]["source_manifest_sha256"] = "0" * 64
    elif problem == "reverse":
        rows[0]["orientation"] = "reverse"
    elif problem == "truncated":
        rows[0]["chunk_end_sample"] = "4999"
    else:
        rows[1]["read_id"] = rows[0]["read_id"]
    prepare.write_table(path, rows, list(rows[0]))
    args.run = True
    with pytest.raises(ValueError):
        build_v5_a.run(args)
    assert not (work / args.output_dir).exists()


def test_real_v4_builder_to_v5_missing_pod5_and_bounded_timing(tmp_path, monkeypatch):
    """A V4 directory and timing table stay usable, including when V5 QC fails."""
    old, data, work = bundle_setup(tmp_path, monkeypatch)
    old.poly_types = ["polyA"]
    old.run = True
    build.run(old)
    source = work / old.output_dir
    previous = {path: sha256(path) for path in source.rglob("*") if path.is_file()}
    args = build_v5_a.build_parser().parse_args(
        [
            "--data-root",
            str(data),
            "--work-root",
            str(work),
            "--source-dataset",
            str(old.output_dir),
            "--output-dir",
            "metadata/v5",
            "--max-records",
            "1",
            "--run",
            "--no-progress",
        ]
    )

    class EmptyReader:
        """Missing UUIDs are independent failures, never zero-length labels."""

        def __init__(self, path):
            assert path == data / "synthetic.pod5"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def reads(self, *, selection, missing_ok):
            assert len(selection) <= 2 and missing_ok
            return []

    monkeypatch.setattr(pod5, "Reader", EmptyReader)
    result = build_v5_a.run(args)
    assert result["records_scanned"] == 1
    assert result["counts"]["all"]["failure"] == 6
    output = work / args.output_dir
    quality = _rows(output / "quality.tsv")
    assert len(quality) == 6
    assert all(r["failure_reason"] == "missing_pod5_read" for r in quality)
    assert all(
        r["platform_count"] == "" and r["level_supported"] == "" for r in quality
    )
    assert all(
        r["speed_source"] == "timing_reference" and float(r["s_local"]) == 12
        for r in quality
    )
    assert (
        sum(r["timing_failure_reason"] == "read_not_seen_in_bam_scan" for r in quality)
        == 5
    )
    assert all(r["zero_conflict"] == "" for r in _rows(output / "read_audit.tsv"))
    assert previous == {path: sha256(path) for path in previous}
    timing = Path("timing/timing_reference.tsv")
    assert sha256(source / timing) == sha256(output / timing)
    assert (
        resolve_dataset_bundle(source, work_root=work, data_root=data)[0]
        == "head-poly-dataset"
    )

    config = work / "test.yaml"
    model = work / "synthetic-model"
    model.mkdir()
    (model / "config.toml").write_text(
        "[model.encoder.transformer_encoder]\ndepth=2\n[model.seqdist]\nstate_len=3\n"
    )
    config.write_text(
        f"paths:\n  data_root: {data}\n  work_root: {work}\n"
        f"training:\n  bonito_model: {model}\n"
    )
    monkeypatch.setenv("GPU_ID", "0")
    monkeypatch.setenv("S_LOCAL_MANIFEST", str(output / timing))
    command = [
        "bash",
        "scripts/run_joint_training.sh",
        "--dataset-dir",
        str(args.output_dir),
        str(config),
        "--dry-run",
    ]
    check = subprocess.run(command, capture_output=True, text=True, check=False)
    assert check.returncode == 0, check.stderr
    plan = json.loads(check.stdout)
    assert plan["joint_config"]["s_local_manifest_sha256"] == sha256(source / timing)
    assert plan["joint_config"]["chunk_size_samples"] == 12000
    assert not (work / "models").exists()

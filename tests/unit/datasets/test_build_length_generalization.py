"""Verify length-group splits and paired-manifest provenance without signals."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from holypoly.datasets.build_length_generalization import main
from holypoly.datasets.prepare import write_table
from holypoly.datasets.prepare_sequence import sha256
from holypoly.datasets.subset_manifest import HEAD_POLY_VERSION, SPLITS
from holypoly.training.dataset_bundle import (
    LENGTH_GENERALIZATION_SUMMARY,
    LENGTH_GENERALIZATION_WORKFLOW,
    resolve_dataset_bundle,
)


def _fixture(
    tmp_path: Path, *, problem: str = ""
) -> tuple[Path, Path, list[str], list[dict[str, str]], list[dict[str, str]]]:
    """Build minimal source metadata with one read per length and split."""
    data, work = tmp_path / "raw", tmp_path / "work"
    data.mkdir()
    source = work / "metadata/source"
    length_path = source / "length/manifest.tsv"
    sequence_path = source / "sequence/sequence_manifest.tsv"
    for path in (length_path, sequence_path):
        path.parent.mkdir(parents=True)
    lengths = [
        {
            "read_id": f"synthetic-{length}-{split}",
            "split": split,
            "nominal_length_nt": str(length),
            "training_length_nt": str(length),
            "manifest_version": HEAD_POLY_VERSION,
            "supervision_mode": "length_only",
            "label_source": "synthetic_nominal_weak_supervision",
            "chunk_start_sample": "40",
            "chunk_end_sample": "130",
        }
        for length in (0, 20, 40, 60, 80, 100, 150)
        for split in SPLITS
        if (problem, length, split) != ("missing_test_length", 150, "test")
    ]
    if problem == "wrong_target":
        lengths[0]["training_length_nt"] = "60"
    if problem == "duplicate_across_splits":
        lengths[1]["read_id"] = lengths[0]["read_id"]
    write_table(length_path, lengths, list(lengths[0]))
    source_digest = sha256(length_path)
    sequences = [
        {
            "read_id": row["read_id"],
            "split": row["split"],
            "sequence_target": "ACGTACGT",
            "source_manifest_sha256": source_digest,
        }
        for row in lengths
        if row["nominal_length_nt"] != "0"
    ]
    if problem == "wrong_sequence_split":
        sequences[0]["split"] = "test"
    if problem == "wrong_sequence_source":
        sequences[0]["source_manifest_sha256"] = "0" * 64
    write_table(sequence_path, sequences, list(sequences[0]))
    (source / "dataset.json").write_text(
        json.dumps(
            {
                "workflow": "head-poly-dataset",
                "status": "complete",
                "settings": {"chunk_size_samples": 12000},
                "artifacts": {
                    key: {"path": str(path), "sha256": sha256(path)}
                    for key, path in (
                        ("length_manifest", length_path),
                        ("sequence_manifest", sequence_path),
                    )
                },
            }
        )
    )
    config = tmp_path / "config.yaml"
    config.write_text("{}\n")
    arguments = [
        "--config",
        str(config),
        "--data-root",
        str(data),
        "--work-root",
        str(work),
        "--source-dataset",
        "metadata/source",
        "--output-dir",
        "metadata/length-generalization",
        "--train-lengths",
        "0",
        "20",
        "40",
        "80",
        "100",
        "--test-lengths",
        "60",
        "150",
    ]
    return data, work, arguments, lengths, sequences


def _read_tsv(path: Path) -> list[dict[str, str]]:
    """Read the fixture metadata as the launcher will consume it."""
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def test_preserves_splits_and_removes_held_out_heads(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data, work, arguments, source_lengths, source_sequences = _fixture(tmp_path)
    output = work / "metadata/length-generalization"
    assert main(arguments) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["dry_run"] is True
    assert not output.exists()
    assert preview["split_counts"] == {"train": 5, "validation": 5, "test": 2}
    assert preview["sequence_split_counts"] == {"train": 4, "validation": 4, "test": 2}
    assert preview["test_length_evaluation"] == {
        "60": "interpolation",
        "150": "extrapolation",
    }

    assert main([*arguments, "--run"]) == 0
    summary = json.loads((output / LENGTH_GENERALIZATION_SUMMARY).read_text())
    assert summary["status"] == "complete"
    assert resolve_dataset_bundle(output, data_root=data, work_root=work) == (
        LENGTH_GENERALIZATION_WORKFLOW,
        ".",
        12000,
    )
    length_path = output / "length/manifest.tsv"
    sequence_path = output / "sequence/sequence_manifest.tsv"
    lengths = _read_tsv(length_path)
    expected_lengths = {
        "train": {"0", "20", "40", "80", "100"},
        "validation": {"0", "20", "40", "80", "100"},
        "test": {"60", "150"},
    }
    assert lengths == [
        row
        for row in source_lengths
        if row["nominal_length_nt"] in expected_lengths[row["split"]]
    ]
    read_ids = {row["read_id"] for row in lengths}
    digest = sha256(length_path)
    assert _read_tsv(sequence_path) == [
        {**row, "source_manifest_sha256": digest}
        for row in source_sequences
        if row["read_id"] in read_ids
    ]
    source = work / "metadata/source"
    assert _read_tsv(source / "length/manifest.tsv") == source_lengths
    assert _read_tsv(source / "sequence/sequence_manifest.tsv") == source_sequences
    assert main([*arguments, "--run"]) == 2
    assert sha256(length_path) == digest


@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("duplicate_across_splits", "duplicate read ID"),
        ("missing_test_length", "absent from source splits"),
        ("wrong_target", "unchanged head-poly nominal targets"),
        ("wrong_sequence_split", "split or SHA256"),
        ("wrong_sequence_source", "split or SHA256"),
    ],
)
def test_rejects_invalid_source_before_writing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], problem: str, message: str
) -> None:
    _, work, arguments, _, _ = _fixture(tmp_path, problem=problem)
    assert main([*arguments, "--run"]) == 2
    assert message in capsys.readouterr().err
    assert not (work / "metadata/length-generalization").exists()


def test_rejects_a_nominal_length_shared_between_train_and_test(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, work, arguments, _, _ = _fixture(tmp_path)
    assert main([*arguments, "40", "--run"]) == 2
    assert "disjoint" in capsys.readouterr().err
    assert not (work / "metadata/length-generalization").exists()

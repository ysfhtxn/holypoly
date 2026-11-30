"""Reserve complete nominal length groups for a joint model's test split."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from holypoly.core.config import load_config
from holypoly.datasets.prepare import write_table
from holypoly.datasets.prepare_sequence import sha256
from holypoly.datasets.subset_manifest import HEAD_POLY_VERSION, SPLITS
from holypoly.training.dataset_bundle import (
    LENGTH_GENERALIZATION_SUMMARY,
    LENGTH_GENERALIZATION_WORKFLOW,
    resolve_dataset_bundle,
)


def _read_manifest(
    path: Path, required: set[str]
) -> tuple[list[str], dict[str, dict[str, str]]]:
    """Read a bundle TSV with one row per read and a valid source split."""
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        fields = reader.fieldnames
        if fields is None or not {"read_id", "split", *required}.issubset(fields):
            raise ValueError(f"missing required fields: {path}")
        rows: dict[str, dict[str, str]] = {}
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"malformed manifest row: {path}")
            read_id = row["read_id"]
            if not read_id or read_id in rows or row["split"] not in SPLITS:
                raise ValueError(
                    f"empty or duplicate read ID, or invalid split: {path}"
                )
            rows[read_id] = row
    if not rows:
        raise ValueError(f"empty manifest: {path}")
    return list(fields), rows


def _select_length_rows(
    rows: dict[str, dict[str, str]],
    allowed: dict[str, set[int]],
) -> tuple[list[dict[str, str]], dict[str, dict[int, int]]]:
    """Keep only the requested length/split pairs without moving or relabeling reads."""
    counts: dict[str, Counter[int]] = {split: Counter() for split in SPLITS}
    selected = []
    for row in rows.values():
        nominal = float(row["nominal_length_nt"])
        if not nominal.is_integer() or nominal < 0:
            raise ValueError("nominal_length_nt must be a nonnegative integer")
        length_nt, split = int(nominal), row["split"]
        if length_nt not in allowed[split]:
            continue
        if (
            row["manifest_version"] != HEAD_POLY_VERSION
            or row["supervision_mode"] != "length_only"
            or not row["label_source"]
            or float(row["training_length_nt"]) != nominal
        ):
            raise ValueError(
                "selected rows must use unchanged head-poly nominal targets"
            )
        selected.append(row)
        counts[split][length_nt] += 1
    missing = {
        split: sorted(allowed[split] - counts[split].keys())
        for split in SPLITS
        if allowed[split] - counts[split].keys()
    }
    if missing:
        raise ValueError(
            f"requested nominal lengths absent from source splits: {missing}"
        )
    return selected, {split: dict(sorted(counts[split].items())) for split in SPLITS}


def _select_sequence_rows(
    rows: dict[str, dict[str, str]],
    source_lengths: dict[str, dict[str, str]],
    selected_ids: set[str],
    source_sha256: str,
) -> tuple[list[dict[str, str]], Counter[str]]:
    """Use only reference-head targets paired with the retained UUIDs and splits."""
    selected = []
    for read_id, row in rows.items():
        length_row = source_lengths.get(read_id)
        if (
            length_row is None
            or row["split"] != length_row["split"]
            or row["source_manifest_sha256"] != source_sha256
        ):
            raise ValueError(
                "sequence read ID, split or SHA256 differs from source length table"
            )
        if read_id in selected_ids:
            selected.append(row)
    counts = Counter(row["split"] for row in selected)
    if not counts["train"] or not counts["validation"]:
        raise ValueError(
            "selection requires paired sequence train and validation reads"
        )
    return selected, counts


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Plan or write a joint-training bundle using only existing manifest metadata."""
    train_lengths, test_lengths = set(args.train_lengths), set(args.test_lengths)
    if (
        min(train_lengths | test_lengths) < 0
        or train_lengths & test_lengths
        or len(train_lengths) != len(args.train_lengths)
        or len(test_lengths) != len(args.test_lengths)
    ):
        raise ValueError(
            "training and test lengths must be unique, nonnegative and disjoint"
        )

    paths = load_config(
        args.config, cli_data_root=args.data_root, cli_work_root=args.work_root
    ).paths
    if paths.data_root is None or paths.work_root is None:
        raise ValueError("configure data_root and work_root")
    data, work = paths.data_root.resolve(), paths.work_root.resolve()
    workflow, subdirectory, chunk_size = resolve_dataset_bundle(
        args.source_dataset, work_root=work, data_root=data
    )
    source = (work / args.source_dataset).resolve()
    output_path = work / args.output_dir
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(f"choose a new output directory: {output_path}")
    output = output_path.resolve()
    project = Path(__file__).resolve().parents[3]
    if (
        output == work
        or not output.is_relative_to(work)
        or output.is_relative_to(data)
        or output.is_relative_to(project)
    ):
        raise ValueError(
            "output must be inside external work_root and outside raw data"
        )

    source_length = source / subdirectory / "length/manifest.tsv"
    source_sequence = source / subdirectory / "sequence/sequence_manifest.tsv"
    length_digest = sha256(source_length)
    length_fields, source_lengths = _read_manifest(
        source_length,
        {
            "manifest_version",
            "supervision_mode",
            "label_source",
            "nominal_length_nt",
            "training_length_nt",
        },
    )
    sequence_fields, source_sequences = _read_manifest(
        source_sequence, {"source_manifest_sha256"}
    )
    lengths, counts = _select_length_rows(
        source_lengths,
        {"train": train_lengths, "validation": train_lengths, "test": test_lengths},
    )
    sequences, sequence_counts = _select_sequence_rows(
        source_sequences,
        source_lengths,
        {row["read_id"] for row in lengths},
        length_digest,
    )
    summary: dict[str, Any] = {
        "workflow": LENGTH_GENERALIZATION_WORKFLOW,
        "status": "planned",
        "source_dataset": str(source),
        "source_workflow": workflow,
        "source_artifacts": {
            "length_manifest": {"path": str(source_length), "sha256": length_digest},
            "sequence_manifest": {
                "path": str(source_sequence),
                "sha256": sha256(source_sequence),
            },
        },
        "output_dir": str(output),
        "settings": {
            "chunk_size_samples": chunk_size,
            "train_lengths_nt": sorted(train_lengths),
            "test_lengths_nt": sorted(test_lengths),
            "split_policy": "preserve_source_splits",
        },
        "split_counts": {split: sum(counts[split].values()) for split in SPLITS},
        "counts_by_split_and_nominal_length": counts,
        "sequence_split_counts": {split: sequence_counts[split] for split in SPLITS},
        "test_length_evaluation": {
            length: (
                "interpolation"
                if min(train_lengths) < length < max(train_lengths)
                else "extrapolation"
            )
            for length in sorted(test_lengths)
        },
        "source_manifest_bytes": source_length.stat().st_size
        + source_sequence.stat().st_size,
        "dry_run": not args.run,
        "limitations": (
            "Construct nominal weak-label agreement with inherited source selection. "
            "Length-group transfer within the source cohort leaves read-level truth "
            "and cross-batch transfer unverified."
        ),
    }
    if not args.run:
        return summary

    output.mkdir(parents=True)
    length_path = output / "length/manifest.tsv"
    sequence_path = output / "sequence/sequence_manifest.tsv"
    for path in (length_path, sequence_path):
        path.parent.mkdir()
    write_table(length_path, lengths, length_fields)
    derived_sha256 = sha256(length_path)
    for row in sequences:
        row["source_manifest_sha256"] = derived_sha256
    write_table(sequence_path, sequences, sequence_fields)
    summary["artifacts"] = {
        "length_manifest": {"path": str(length_path), "sha256": derived_sha256},
        "sequence_manifest": {
            "path": str(sequence_path),
            "sha256": sha256(sequence_path),
        },
    }
    summary["status"] = "complete"
    (output / LENGTH_GENERALIZATION_SUMMARY).write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    """Preview the length-group split, or write it after an explicit --run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/local.yaml"))
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--work-root", type=Path)
    parser.add_argument("--source-dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-lengths", type=int, nargs="+", required=True)
    parser.add_argument("--test-lengths", type=int, nargs="+", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Preview only (default)")
    mode.add_argument(
        "--run", action="store_true", help="Write the new metadata bundle"
    )
    args = parser.parse_args(argv)
    try:
        print(json.dumps(run(args), indent=2))
    except (OSError, ValueError, KeyError) as error:
        print(f"Length-generalization dataset failed: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

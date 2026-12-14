"""Derive a whole-read timing dataset from a completed head-free QC dataset."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from shutil import copyfile
from typing import Any

from holypoly.core.config import load_config
from holypoly.datasets.prepare_sequence import sha256
from holypoly.datasets.prepare_timing_reference import scan_timing_references
from holypoly.inference.timing_reference import (
    WHOLE_READ_TIMING_SCHEMA,
    missing_whole_read_timing,
)
from holypoly.training.data import load_training_manifest
from holypoly.training.dataset_bundle import (
    WHOLE_READ_TIMING_SUMMARY,
    WHOLE_READ_TIMING_TABLE,
    WHOLE_READ_TIMING_WORKFLOW,
    resolve_dataset_bundle,
)
from holypoly.training.sequence_data import load_sequence_manifest
from holypoly.training.timing_reference import load_timing_references


def build_parser() -> argparse.ArgumentParser:
    """Plan by default. Open BAM records only when --run is specified."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--work-root", type=Path)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run", action="store_true")
    return parser


def _fingerprint(path: Path) -> dict[str, int]:
    """Record the same BAM size/mtime fingerprint as the parent builder."""
    stat = path.stat()
    return {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _write_json(path: Path, obj: dict[str, Any]) -> None:
    """Write a new dataset or timing summary."""
    with path.open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)
        stream.write("\n")


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Verify the parent, then publish label-free timing for its exact read set."""
    config = load_config(
        args.config, cli_data_root=args.data_root, cli_work_root=args.work_root
    )
    if config.paths.data_root is None or config.paths.work_root is None:
        raise ValueError("data_root and work_root are required")
    data, work = config.paths.data_root.resolve(), config.paths.work_root.resolve()
    pod5_root = config.paths.resolve_pod5_root()
    _, subdir, chunk_size = resolve_dataset_bundle(
        args.dataset_dir,
        work_root=work,
        data_root=data,
        expected_workflow="head-free-platform-qc-v1",
    )
    parent = (work / args.dataset_dir).resolve()
    source = parent / subdir
    source_summary = source / "head_free_qc_dataset.json"
    parent_metadata = json.loads(source_summary.read_text(encoding="utf-8"))
    bam = (data / parent_metadata["inputs"]["dorado_bam"]).resolve(strict=True)
    if not bam.is_file() or not bam.is_relative_to(data):
        raise ValueError("the parent Dorado BAM must be inside data_root")
    fingerprint = _fingerprint(bam)
    if fingerprint != parent_metadata["input_metadata"]["dorado_bam"]:
        raise ValueError("Dorado BAM fingerprint differs from the parent dataset")

    requested_output = work / args.output_dir
    output = requested_output.resolve()
    if (
        output == work
        or not output.is_relative_to(work)
        or output.is_relative_to(data)
        or output.is_relative_to(parent)
        or output.exists()
        or requested_output.is_symlink()
    ):
        raise ValueError("output must be a new work-root directory outside the parent")

    length = source / "length/manifest.tsv"
    sequence = source / "sequence/sequence_manifest.tsv"
    parent_artifacts = parent_metadata["artifacts"]
    length_digest = parent_artifacts["length_manifest"]["sha256"]
    sequence_digest = parent_artifacts["sequence_manifest"]["sha256"]
    records = load_training_manifest(length)
    wanted = {r.read_id: r for r in records}
    if len(wanted) != len(records):
        raise ValueError("whole-read timing requires one length row per read")
    sequence_records = load_sequence_manifest(
        sequence,
        records,
        source_manifest_sha256=length_digest,
        data_root=data,
        pod5_root=pod5_root,
    )
    summary: dict[str, Any] = {
        "workflow": WHOLE_READ_TIMING_WORKFLOW,
        "status": "planned",
        "output_dir": str(output),
        "parent_dataset": str(parent),
        "parent_summary": str(source_summary),
        "parent_summary_sha256": sha256(source_summary),
        "parent_artifacts": parent_artifacts,
        "settings": {"model_input_samples": chunk_size},
        "selected_reads": len(records),
        "sequence_reads": len(sequence_records),
        "split_counts": dict(Counter(r.split.value for r in records)),
        "sequence_split_counts": dict(Counter(r.split.value for r in sequence_records)),
        "dorado_bam": str(bam),
        "dorado_bam_fingerprint": fingerprint,
        "builder_sha256": sha256(Path(__file__)),
        "command": sys.argv,
        "started_utc": datetime.now(UTC).isoformat(),
        "resources": {
            "bam_passes": 1,
            "bam_bytes": fingerprint["bytes"],
            "bam_records_expected": parent_metadata.get("bam_records_scanned"),
            "pod5_signal_reads": 0,
            "cpu_processes": 1,
            "gpu": False,
            "runtime": "one sequential BAM pass; minutes for multi-GiB inputs",
            "output_estimate_bytes": (
                length.stat().st_size + sequence.stat().st_size + 192 * len(records)
            ),
        },
    }
    print(json.dumps(summary, indent=2), flush=True)
    if not args.run:
        return summary

    extracted, _, scanned, elapsed = scan_timing_references(
        bam, wanted, whole_read=True
    )
    if _fingerprint(bam) != fingerprint:
        raise ValueError("parent Dorado BAM changed during derivation")
    rows = [
        {
            "read_id": r.read_id,
            "split": r.split.value,
            "raw_signal_length": r.raw_signal_length,
            **extracted.get(r.read_id, missing_whole_read_timing("read_not_found")),
        }
        for r in records
    ]
    available = [
        r for r, row in zip(records, rows, strict=True) if row["reference_available"]
    ]
    if not available:
        raise ValueError("no parent read has usable whole-read timing")
    available_by_split = Counter(r.split.value for r in available)
    coverage = {
        split: {"reads": count, "available": available_by_split[split]}
        for split, count in summary["split_counts"].items()
    }

    output.mkdir(parents=True, exist_ok=False)
    output_length = output / "length/manifest.tsv"
    output_sequence = output / "sequence/sequence_manifest.tsv"
    for original, target, digest in (
        (length, output_length, length_digest),
        (sequence, output_sequence, sequence_digest),
    ):
        target.parent.mkdir()
        copyfile(original, target)
        if sha256(target) != digest:
            raise ValueError("parent manifest changed during derivation")
    table = output / WHOLE_READ_TIMING_TABLE
    table.parent.mkdir()
    with table.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    timing_summary = table.parent / "summary.json"
    timing_digest = sha256(table)
    status_counts = dict(Counter(row["reference_status"] for row in rows))
    _write_json(
        timing_summary,
        {
            "schema": WHOLE_READ_TIMING_SCHEMA,
            "source_manifest": str(output_length),
            "source_manifest_sha256": length_digest,
            "source_sequence_manifest_sha256": sequence_digest,
            "timing_table_sha256": timing_digest,
            "dorado_bam": str(bam),
            "dorado_bam_fingerprint": fingerprint,
            "records_scanned": scanned,
            "elapsed_seconds": elapsed,
            "reference_status_counts": status_counts,
            "coverage_by_split": coverage,
            "timing_definition": (
                "Dorado first called base to end of the move table in original "
                "raw samples, divided by the full called base count"
            ),
        },
    )
    load_timing_references(
        table,
        records,
        source_manifest=output_length,
        whole_read=True,
        sequence_manifest_sha256=sequence_digest,
    )
    summary.update(
        status="complete",
        records_scanned=scanned,
        elapsed_scan_seconds=elapsed,
        timing_coverage_by_split=coverage,
        timing_status_counts=status_counts,
        finished_utc=datetime.now(UTC).isoformat(),
        artifacts={
            name: {"path": str(path), "sha256": digest}
            for name, path, digest in (
                ("length_manifest", output_length, length_digest),
                ("sequence_manifest", output_sequence, sequence_digest),
                ("timing_reference_manifest", table, timing_digest),
                ("timing_reference_summary", timing_summary, sha256(timing_summary)),
            )
        },
    )
    _write_json(output / WHOLE_READ_TIMING_SUMMARY, summary)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    """Report a plan or complete a derived dataset."""
    try:
        result = run(build_parser().parse_args(argv))
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        print(f"Whole-read timing dataset failed: {error}", file=sys.stderr)
        return 2
    if result["status"] == "complete":
        print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

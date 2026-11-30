"""Strict manifest-bound timing-table loading, without fitting statistics."""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from holypoly.datasets.prepare_sequence import sha256
from holypoly.inference.timing_reference import (
    TIMING_REFERENCE_SCHEMA,
    WHOLE_READ_TIMING_SCHEMA,
    TimingWindowConfig,
    timing_vector,
)
from holypoly.training.data import PolyTrainingRecord, validate_local_speeds


def load_local_speeds(
    path: Path, records: Sequence[PolyTrainingRecord], *, source_manifest: Path
) -> dict[str, float]:
    """Recover samples/nt only from audited 96-base ordinary-window references.

    Whole-read means have a different definition and fail the existing schema
    check. Unavailable references remain errors for the integral head.
    """
    references = load_timing_references(path, records, source_manifest=source_manifest)
    speeds = {
        read_id: math.expm1(vector[0]) if vector[2] == 1 else math.nan
        for read_id, vector in references.items()
    }
    validate_local_speeds(records, speeds)
    return speeds


def load_timing_references(
    path: Path,
    records: Sequence[PolyTrainingRecord],
    *,
    source_manifest: Path,
    whole_read: bool = False,
    sequence_manifest_sha256: str | None = None,
) -> dict[str, tuple[float, float, float]]:
    """Require every source read, including explicit unavailable rows and splits.

    SHA256 ties this table to its source manifest and extraction summary. Old
    diagnostic tables are deliberately not interchangeable with this schema.
    """
    metadata = json.loads((path.parent / "summary.json").read_text())
    schema = WHOLE_READ_TIMING_SCHEMA if whole_read else TIMING_REFERENCE_SCHEMA
    if (
        metadata.get("schema") != schema
        or metadata.get("source_manifest_sha256") != sha256(source_manifest)
        or metadata.get("timing_table_sha256") != sha256(path)
        or (
            not whole_read
            and metadata.get("window_config") != asdict(TimingWindowConfig())
        )
        or (
            whole_read
            and sequence_manifest_sha256 is not None
            and metadata.get("source_sequence_manifest_sha256")
            != sequence_manifest_sha256
        )
    ):
        raise ValueError("timing reference provenance/config/hash mismatch")
    expected = {row.read_id: row for row in records}
    if len(expected) != len(records):
        raise ValueError("timing reference requires unique source read IDs")
    result: dict[str, tuple[float, float, float]] = {}
    with path.open() as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            read_id = row["read_id"]
            if read_id in result or read_id not in expected:
                raise ValueError("duplicate/unexpected read in timing reference table")
            record = expected[read_id]
            if (
                row["split"] != record.split.value
                or int(row["raw_signal_length"]) != record.raw_signal_length
            ):
                raise ValueError("timing reference read split/raw length mismatch")
            vector = timing_vector(dict(row), whole_read=whole_read)
            if whole_read:
                _validate_whole_read_row(row, record.raw_signal_length)
            result[read_id] = vector
    if result.keys() != expected.keys():
        raise ValueError(
            "timing table must retain every source read; use explicit missing rows"
        )
    return result


def _validate_whole_read_row(row: dict[str, str], raw_signal_length: int) -> None:
    """Check called-span coordinates and the rate's numerator and denominator."""
    fields = ("called_start_sample", "called_end_sample", "called_bases")
    if row["reference_available"] == "0":
        if (
            not row["reference_status"]
            or row["reference_samples_per_base"]
            or any(row[key] for key in fields)
        ):
            raise ValueError(
                "missing whole-read timing requires blank values and reason"
            )
        return
    start, end, bases = (int(row[key]) for key in fields)
    if (
        not 0 <= start < end <= raw_signal_length
        or bases <= 0
        or not math.isclose(
            float(row["reference_samples_per_base"]), (end - start) / bases
        )
    ):
        raise ValueError("invalid whole-read timing geometry or rate")

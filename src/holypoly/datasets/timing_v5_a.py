"""Audit ordinary timing and candidate move anchors without changing V4 s_local."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from holypoly.datasets.prepare import MoveTable, bam_records
from holypoly.datasets.quality_v5_a import AuditRules
from holypoly.datasets.signal_metadata import signal_lengths_agree
from holypoly.inference.timing_reference import timing_reference_from_record

if TYPE_CHECKING:
    from holypoly.training.data import PolyTrainingRecord


@dataclass(frozen=True)
class Timing:
    """Scalar audit values and unique real move starts in original raw samples."""

    fields: dict[str, Any]
    anchors: NDArray[np.int64] | None = None


def source_speeds(
    table: Path | None,
    records: tuple[PolyTrainingRecord, ...],
    manifest: Path,
) -> dict[str, dict[str, Any]]:
    """Read original values exactly, preserving explicit missing references."""
    original: dict[str, dict[str, Any]] = {}
    if table is not None:
        from holypoly.training.timing_reference import load_timing_references

        load_timing_references(table, records, source_manifest=manifest)
        with table.open(newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                available = row["reference_available"] == "1"
                saved = dict(
                    s_local=float(row["reference_samples_per_base"])
                    if available
                    else None,
                    speed_source="timing_reference",
                    timing_failure_reason=""
                    if available
                    else (row["reference_status"] or "missing_reference"),
                    source_log_sd=float(row["reference_log_rate_sd"])
                    if available
                    else None,
                )
                if row.get("window_valid_count"):
                    saved["source_window_count"] = int(row["window_valid_count"])
                original[row["read_id"]] = saved
    with manifest.open(newline="") as handle:
        has_inline = "s_local" in (
            csv.DictReader(handle, delimiter="\t").fieldnames or ()
        )
    for record in records:
        speed = record.s_local
        if speed is None:
            if has_inline and table is None:
                original[record.read_id] = dict(
                    s_local=None,
                    speed_source="manifest",
                    timing_failure_reason="missing_manifest_s_local",
                )
            continue
        if not math.isfinite(speed) or speed <= 0:
            raise ValueError("invalid original s_local")
        if record.read_id in original:
            if original[record.read_id]["s_local"] != speed:
                raise ValueError("conflicting V4 s_local sources")
        else:
            original[record.read_id] = dict(
                s_local=speed, speed_source="manifest", timing_failure_reason=""
            )
    return original


def _unavailable(reason: str, saved: dict[str, Any]) -> Timing:
    """Keep original speed if moves cannot be audited in this BAM prefix."""
    return Timing(
        dict(
            s_local=saved.get("s_local"),
            speed_source=saved.get("speed_source", "bam"),
            timing_failure_reason=saved.get("timing_failure_reason", "") or reason,
            speed_reliability="unknown" if saved.get("s_local") else "missing",
            move_failure_reason=reason,
            speed_window_count=saved.get("source_window_count"),
            speed_log_sd=saved.get("source_log_sd"),
        )
    )


def _audit_record(
    record: Any,
    start: int,
    end: int,
    filename: str,
    saved: dict[str, Any],
    rules: AuditRules,
) -> Timing:
    """Use the existing 96-base QC and exclude the synthetic move-table endpoint."""
    if (
        record.is_reverse
        or not record.has_tag("fn")
        or record.get_tag("fn") != filename
    ):
        return _unavailable("orientation_or_pod5_mismatch", saved)
    try:
        moves = MoveTable.from_record(record)
        if not signal_lengths_agree(end, moves.samples, moves.stride):
            return _unavailable("raw_signal_length_mismatch", saved)
        stats, windows = timing_reference_from_record(record)
    except (ValueError, KeyError, IndexError) as exc:
        return _unavailable(str(exc), saved)
    positions = moves.positions[:-1]
    anchors = np.unique(positions[(positions >= start) & (positions < end)])
    rates = [float(w["samples_per_base"]) for w in windows if w["selected"]]
    available = bool(stats["reference_available"])
    measured = float(stats["reference_samples_per_base"]) if available else None
    sd = float(stats["reference_log_rate_sd"]) if available else None
    median = float(np.median(rates)) if rates else None
    speed = saved.get("s_local", measured)
    failure = saved.get("timing_failure_reason", "")
    if measured is None or sd is None:
        failure = failure or stats["reference_status"]
    elif (
        saved
        and speed is not None
        and (
            not math.isclose(speed, measured)
            or len(rates) != saved.get("source_window_count", len(rates))
            or not math.isclose(saved.get("source_log_sd", sd), sd, abs_tol=1e-12)
        )
    ):
        failure = "source_timing_disagreement"
    fields: dict[str, Any] = dict(
        s_local=speed,
        speed_source=saved.get("speed_source", "bam"),
        speed_window_count=len(rates),
        speed_windows=rates,
        speed_median=median,
        speed_log_sd=sd,
        timing_failure_reason=failure,
        speed_reliability="unknown" if speed is not None else "missing",
    )
    if median is not None and sd is not None:
        outliers = sum(
            max(x / median, median / x) > rules.speed_outlier_factor for x in rates
        )
        fields.update(
            speed_iqr=float(np.ptp(np.quantile(rates, [0.25, 0.75]))),
            speed_outlier_fraction=outliers / len(rates),
        )
        if speed is not None:
            fields["speed_reliability"] = (
                "unknown"
                if failure
                else "variable"
                if sd > rules.speed_log_sd_limit or outliers
                else "stable"
            )
    return Timing(fields, anchors)


def audit_timing(
    bam: Path,
    records: tuple[PolyTrainingRecord, ...],
    saved: dict[str, dict[str, Any]],
    rules: AuditRules,
    max_records: int,
    progress: bool,
) -> tuple[dict[str, Timing], int]:
    """Scan one explicit BAM prefix. Preserve absent and duplicate primary reads."""
    wanted = {r.read_id: r for r in records}
    timings: dict[str, Timing] = {}
    scanned = 0
    for record in bam_records(bam, max_records, desc="V5-A moves", progress=progress):
        scanned += 1
        uid = record.query_name
        if record.is_secondary or record.is_supplementary or uid not in wanted:
            continue
        source = wanted[uid]
        original = saved.get(uid, {})
        if uid in timings:
            timings[uid] = _unavailable("duplicate_primary", original)
            continue
        timings[uid] = _audit_record(
            record,
            source.chunk_start_sample,
            source.raw_signal_length,
            source.pod5_path.name,
            original,
            rules,
        )
    for uid in wanted.keys() - timings.keys():
        timings[uid] = _unavailable("read_not_seen_in_bam_scan", saved.get(uid, {}))
    return timings, scanned

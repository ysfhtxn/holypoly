"""Bounded sequence/move/signal audit of the existing selected review cohort."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from itertools import groupby
from pathlib import Path

import numpy as np
import pod5
import pysam

from holypoly.inference.candidates import candidate_signal_bounds, terminal_candidates
from holypoly.inference.timing_reference import timing_reference_from_record

ROOT = Path(__file__).resolve().parent


def table(path: Path) -> list[dict]:
    """Read a small existing TSV without modifying it."""
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_table(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    """Create a new audit table, including headers for an empty candidate list."""
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fields or list(rows[0]), delimiter="\t"
        )
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    """Fingerprint bounded metadata inputs, not full BAM or POD5 files."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def longest(sequence: str, target: str) -> int:
    """Return the longest continuous called run; not a true Poly length."""
    return max(
        (len(list(run)) for base, run in groupby(sequence) if base == target), default=0
    )


def sequence_evidence(
    record, selected: dict, parameters: dict
) -> tuple[dict, list[dict]]:
    """Recompute the original provisional candidate and examine its context."""
    sequence = record.get_forward_sequence() or ""
    qualities = record.get_forward_qualities()
    start, end = int(selected["start_base"]), int(selected["end_base"])
    if not 0 <= start < end <= len(sequence):
        raise ValueError("selected base interval outside original sequence")
    candidate = sequence[start:end]
    called_qualities = list(qualities[start:end]) if qualities is not None else []
    candidates = terminal_candidates(sequence, **parameters)
    matches = [
        row
        for row in candidates
        if (row.start_base, row.end_base, row.poly_type)
        == (start, end, selected["poly_type"])
    ]
    bounds, mapping_error = None, ""
    try:
        if not all(record.has_tag(tag) for tag in ("mv", "ts", "ns")):
            raise ValueError("missing_move_tags")
        bounds = candidate_signal_bounds(
            record.get_tag("mv"),
            trim_samples=int(record.get_tag("ts")),
            raw_samples=int(record.get_tag("ns")),
            sequence_length=len(sequence),
            start_base=start,
            end_base=end,
        )
    except ValueError as error:
        mapping_error = str(error)
    same_bounds = bounds == (int(selected["start_sample"]), int(selected["end_sample"]))
    raw_matches = record.has_tag("ns") and int(record.get_tag("ns")) == int(
        selected["raw_signal_length"]
    )
    timing, windows = timing_reference_from_record(record)
    evidence = {
        "read_id": selected["read_id"],
        "bam_found": True,
        "sequence_length_bases": len(sequence),
        "bam_reverse": record.is_reverse,
        "bam_unmapped": record.is_unmapped,
        "candidate_reproduced": len(matches) == 1 and len(candidates) == 1,
        "candidate_count_recomputed": len(candidates),
        "move_bounds_match": same_bounds,
        "raw_length_matches": raw_matches,
        "mapping_error": mapping_error,
        "observed_target_count_matches": candidate.count("A")
        == int(selected["observed_target_bases"]),
        "candidate_start_base": start,
        "candidate_end_base": end,
        "candidate_span_bases": end - start,
        "called_a_count": candidate.count("A"),
        "called_a_fraction": candidate.count("A") / len(candidate),
        "called_longest_a_run": longest(candidate, "A"),
        "candidate_mean_q": statistics.mean(called_qualities)
        if called_qualities
        else "",
        "candidate_q_lt10_fraction": sum(q < 10 for q in called_qualities)
        / len(called_qualities)
        if called_qualities
        else "",
        "candidate_distance_left_bases": start,
        "candidate_distance_right_bases": len(sequence) - end,
        "touches_called_edge": start == 0 or end == len(sequence),
        "candidate_internal_to_called_sequence": start > 0 and end < len(sequence),
        "left_context_80bases": sequence[max(0, start - 80) : start],
        "candidate_sequence": candidate,
        "right_context_80bases": sequence[end : end + 80],
        "signal_status": "not_read",
        **timing,
    }
    if timing["reference_available"] == 1:
        evidence["duration_reference_proxy_nt"] = (
            int(selected["end_sample"]) - int(selected["start_sample"])
        ) / float(timing["reference_samples_per_base"])
    else:
        evidence["duration_reference_proxy_nt"] = ""
    return evidence, [{"read_id": selected["read_id"], **row} for row in windows]


def display_profile(signal: np.ndarray, start: int, end: int, bins: int) -> dict:
    """Export calibrated pA envelopes for display; no full-resolution signal copy."""
    edges = np.unique(np.linspace(start, end, min(bins, end - start) + 1).astype(int))
    spans = list(zip(edges[:-1], edges[1:], strict=True))
    return {
        "sample": [float((left + right - 1) / 2) for left, right in spans],
        "mean_pa": [float(signal[left:right].mean()) for left, right in spans],
        "min_pa": [float(signal[left:right].min()) for left, right in spans],
        "max_pa": [float(signal[left:right].max()) for left, right in spans],
    }


def block_sd(signal: np.ndarray) -> float | None:
    """Describe local 64-sample variability, without inferring nucleotide identity."""
    count = len(signal) // 64
    return (
        float(np.median(signal[: count * 64].reshape(count, 64).std(1)))
        if count
        else None
    )


def signal_evidence(
    read, selected: dict, reference_windows: list[dict]
) -> tuple[dict, dict]:
    """Read one explicitly selected signal and measure the original raw interval."""
    raw = read.signal
    if len(raw) != int(selected["raw_signal_length"]):
        raise ValueError("POD5/selected raw signal length mismatch")
    signal = (raw.astype(np.float32) + read.calibration.offset) * read.calibration.scale
    if not np.isfinite(signal).all():
        raise ValueError("nonfinite calibrated signal")
    start, end = int(selected["start_sample"]), int(selected["end_sample"])
    if not 0 <= start < end <= len(signal):
        raise ValueError("candidate outside raw signal")
    candidate = signal[start:end]
    ref_sds = [
        block_sd(signal[int(row["start_sample"]) : int(row["end_sample"])])
        for row in reference_windows
        if row["selected"] == 1
    ]
    ref_sds = [value for value in ref_sds if value is not None]
    summary = {
        "read_id": selected["read_id"],
        "signal_status": "ok",
        "pod5_raw_samples": len(raw),
        "candidate_samples": len(candidate),
        "sample_rate_hz": float(read.run_info.sample_rate),
        "candidate_duration_ms": len(candidate) / read.run_info.sample_rate * 1000,
        "candidate_mean_pa": float(candidate.mean()),
        "candidate_std_pa": float(candidate.std()),
        "candidate_p10_pa": float(np.quantile(candidate, 0.1)),
        "candidate_p90_pa": float(np.quantile(candidate, 0.9)),
        "candidate_64sample_sd_median_pa": block_sd(candidate),
        "reference_64sample_sd_median_pa": statistics.median(ref_sds)
        if ref_sds
        else None,
        "candidate_unique_adc_values": len(np.unique(raw[start:end])),
        "candidate_at_raw_edge": start == 0 or end == len(raw),
        "signal_failure_reason": "",
    }
    profile = {
        "read_id": selected["read_id"],
        "start_sample": start,
        "end_sample": end,
        "full": display_profile(signal, 0, len(signal), 600),
        "context": display_profile(
            signal, max(0, start - 600), min(len(raw), end + 600), 1200
        ),
        "candidate": display_profile(signal, start, end, 600),
    }
    return summary, profile


def decision(row: dict) -> tuple[str, str]:
    """Assign conservative review disposition, never using model length as truth.

    An observed sequence edge only raises an incompleteness concern; it does
    not prove truncation. The <20 called-A flag is descriptive triage, not a
    redefinition of Poly or training zero. No independent negative evidence
    is supplied by this audit, so no row is automatically a pseudo-negative.
    """
    if not row.get("bam_found") or row.get("signal_status") != "ok":
        return "unconfirmed", "missing_or_invalid_sequence_or_signal_evidence"
    flags = []
    if not all(
        row.get(key)
        for key in (
            "candidate_reproduced",
            "move_bounds_match",
            "raw_length_matches",
            "observed_target_count_matches",
        )
    ):
        flags.append("candidate_or_boundary_reproduction_problem")
    if row["called_a_count"] < 20:
        flags.append("short_called_A_candidate_not_true_length")
    if row["touches_called_edge"] or row.get("candidate_at_raw_edge"):
        flags.append("observed_edge_completeness_unresolved_not_proven_truncation")
    if flags:
        return "exclude_short_or_boundary_suspect", ";".join(flags)
    return "unconfirmed", "A_rich_candidate_present_no_independent_negative_evidence"


def run(run_dir: Path, execute: bool, max_primary: int) -> dict:
    """Bound the BAM prefix and POD5 selection; save every result in this run."""
    run_dir = run_dir.resolve(strict=True)
    if not run_dir.is_relative_to(ROOT / "outputs"):
        raise ValueError("run directory must remain inside diagnostic outputs")
    selected_path = run_dir / "selection/selected_reads.tsv"
    rows = table(selected_path)
    if len(rows) != 100 or len({row["read_id"] for row in rows}) != 100:
        raise ValueError("require the original 100 unique selected reads")
    if not 1 <= max_primary <= 50000:
        raise ValueError("BAM audit limited to at most 50000 primary records")
    args = json.loads((run_dir / "metadata/source_run_summary.json").read_text())[
        "arguments"
    ]
    bam = Path(args["bam"]).resolve(strict=True)
    pod5_dir = Path(args["pod5_dir"]).resolve(strict=True)
    files = defaultdict(dict)
    for row in rows:
        path = Path(row["pod5_path"]).resolve(strict=True)
        if not path.is_relative_to(pod5_dir):
            raise ValueError("selected POD5 outside recorded source directory")
        files[path][row["read_id"]] = row
    plan = {
        "selected_reads": 100,
        "max_primary_bam_records": max_primary,
        "source_bam_bytes": bam.stat().st_size,
        "selected_pod5_files": len(files),
        "selected_raw_samples": sum(int(row["raw_signal_length"]) for row in rows),
        "outputs_estimate_mb": "5-20",
        "runtime_estimate": "CPU minutes; no model/GPU",
        "execute": execute,
        "started_utc": datetime.now(UTC).isoformat(),
        "selection_sha256": sha256(selected_path),
        "script_sha256": sha256(Path(__file__)),
    }
    print(json.dumps(plan, indent=2), flush=True)
    if not execute:
        return plan
    result_file = run_dir / "reports/review_results.tsv"
    outputs = [
        result_file,
        run_dir / "bam_audit/read_evidence.tsv",
        run_dir / "signal_audit/profiles.json",
        run_dir / "metadata/audit_summary.json",
    ]
    if any(path.exists() for path in outputs):
        raise FileExistsError(
            "audit outputs exist; preserve them rather than overwrite"
        )
    parameters = {
        key: args[key]
        for key in (
            "min_target_bases",
            "max_interruption_bases",
            "min_target_fraction",
            "end_margin_bases",
        )
    }
    started = time.monotonic()
    wanted, evidence, windows = {row["read_id"]: row for row in rows}, {}, []
    before = bam.stat()
    primary = records = compressed_position = 0
    with pysam.AlignmentFile(str(bam), "rb", check_sq=False) as source:
        for record in source.fetch(until_eof=True):
            records += 1
            if record.is_secondary or record.is_supplementary:
                continue
            primary += 1
            read_id = str(record.query_name)
            if read_id in wanted:
                if read_id in evidence:
                    raise ValueError("duplicate selected primary record")
                values, details = sequence_evidence(record, wanted[read_id], parameters)
                evidence[read_id] = values
                windows.extend(details)
            if primary % 5000 == 0:
                print(
                    f"BAM prefix: {primary:,} primary; selected {len(evidence)}/100",
                    flush=True,
                )
            if len(evidence) == 100 or primary >= max_primary:
                compressed_position = source.tell() >> 16
                break
    after = bam.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("source BAM changed during audit")
    ordered = [evidence[row["read_id"]] for row in rows if row["read_id"] in evidence]
    write_table(run_dir / "bam_audit/read_evidence.tsv", ordered)
    write_table(
        run_dir / "bam_audit/window_evidence.tsv",
        windows,
        list(windows[0]) if windows else ["read_id", "status"],
    )
    windows_by_id = defaultdict(list)
    for window in windows:
        windows_by_id[window["read_id"]].append(window)
    profiles, signal_rows, signal_by_id, source_files = [], [], {}, []
    for path, selection in files.items():
        before = path.stat()
        seen = set()
        with pod5.Reader(path) as reader:
            for read in reader.reads(selection=list(selection), missing_ok=False):
                read_id = str(read.read_id)
                if read_id in seen or read_id not in selection:
                    raise ValueError("unexpected/duplicate selected POD5 read")
                seen.add(read_id)
                values, profile = signal_evidence(
                    read, selection[read_id], windows_by_id[read_id]
                )
                signal_rows.append(values)
                signal_by_id[read_id] = values
                profiles.append(profile)
                if len(profiles) % 20 == 0:
                    print(f"POD5 selected signals: {len(profiles)}/100", flush=True)
        if seen != set(selection):
            raise ValueError("missing selected POD5 reads")
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError("source POD5 changed during audit")
        source_files.append(
            {
                "path": str(path),
                "bytes": before.st_size,
                "mtime_ns": before.st_mtime_ns,
                "selected_reads": len(seen),
            }
        )
    write_table(run_dir / "signal_audit/read_signal_statistics.tsv", signal_rows)
    (run_dir / "signal_audit/profiles.json").write_text(
        json.dumps(profiles, allow_nan=False)
    )
    combined = []
    for index, row in enumerate(rows, 1):
        merged = {
            **row,
            "review_alias": f"R{index:03d}",
            **evidence.get(row["read_id"], {"bam_found": False}),
            **signal_by_id.get(row["read_id"], {}),
        }
        merged["review_outcome"], merged["review_reason"] = decision(merged)
        merged.update(
            negative_evidence_source="none_independently_verified",
            proposed_training_length_nt="",
            eligible_for_zero_training=False,
            visual_review_status="pending",
        )
        combined.append(merged)
    fields = list(dict.fromkeys(key for row in combined for key in row))
    combined = [{key: row.get(key, "") for key in fields} for row in combined]
    write_table(result_file, combined, fields)
    for name, outcome in (
        ("pseudo_negative_candidates", "candidate_pseudo_negative"),
        ("excluded_suspect", "exclude_short_or_boundary_suspect"),
        ("unconfirmed", "unconfirmed"),
    ):
        write_table(
            run_dir / f"reports/{name}.tsv",
            [row for row in combined if row["review_outcome"] == outcome],
            fields,
        )
    plan.update(
        finished_utc=datetime.now(UTC).isoformat(),
        elapsed_seconds=time.monotonic() - started,
        bam_primary_records_examined=primary,
        bam_records_examined=records,
        bam_compressed_position_approx_bytes=compressed_position,
        bam_stop_reason="all_selected_found"
        if len(evidence) == 100
        else "bounded_prefix_exhausted",
        selected_bam_found=len(evidence),
        pod5_signals_read=len(profiles),
        source_files=source_files,
        source_bam_unchanged=True,
        source_pod5_unchanged=True,
        gpu_used=False,
        model_loaded=False,
        outcome_counts=dict(Counter(row["review_outcome"] for row in combined)),
        sequence_edge_touches=sum(
            row.get("touches_called_edge") is True for row in combined
        ),
        short_called_a_lt20=sum(row.get("called_a_count", 0) < 20 for row in combined),
        generic_reference_available=sum(
            row.get("reference_available") == 1 for row in combined
        ),
        mapping_reproduced=sum(
            row.get("move_bounds_match") is True for row in combined
        ),
        visual_review="pending contact sheets",
        negative_training_labels_assigned=0,
    )
    (run_dir / "metadata/audit_summary.json").write_text(
        json.dumps(plan, indent=2) + "\n"
    )
    print(json.dumps(plan, indent=2), flush=True)
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--max-primary-records", type=int, default=50000)
    options = parser.parse_args()
    run(options.run_dir, options.execute, options.max_primary_records)

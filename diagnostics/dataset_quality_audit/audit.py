"""Bounded signal/evidence audit; no training labels are changed or invented."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict
from contextlib import ExitStack
from datetime import UTC, datetime
from itertools import groupby
from pathlib import Path
from typing import Any

import numpy as np

from holypoly.core.config import load_config
from holypoly.datasets.prepare import head_boundary, load_heads, move_bounds
from holypoly.datasets.signal_metadata import signal_lengths_agree

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
DEFAULTS = {
    "block_samples": 64,
    "spike_absolute_pa": 30.0,
    "spike_mad_multiplier": 12.0,
    "drift_absolute_pa": 20.0,
    "drift_robust_scale_multiplier": 3.0,
    "adc_limit_fraction": 0.001,
    "spike_fraction": 0.01,
    "level_shift_pa": 25.0,
    "minimum_candidate_samples": 12,
    "called_non_target_fraction": 0.5,
    "called_minimum_bases": 20,
}


def read_table(path: Path) -> list[dict]:
    """Read an explicitly supplied metadata table, never discover raw files."""
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def write_table(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    """Write a new audit table, preserving missing values as blank fields."""
    if fields is None:
        fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fields, delimiter="\t", extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def save_json(path: Path, value: Any) -> None:
    """Persist finite JSON only, never overwrite a historical artifact."""
    with path.open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def digest(path: Path) -> str:
    """Hash small metadata inputs, not BAMs/POD5s."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint(path: Path) -> dict:
    """Record source size/mtime for read-only checks."""
    stat = path.stat()
    return {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def stratum(row: dict) -> str:
    """Separate positive types and the two legitimate zero-nt orientations."""
    length = float(row["nominal_length_nt"])
    if not math.isfinite(length) or length < 0:
        raise ValueError("nominal length must be finite and nonnegative")
    kind = f"zero_nt:{row['orientation']}" if length == 0 else row["poly_type"]
    return f"{length:g}:{kind}"


def sample_rows(rows: list[dict], per_group: int, seed: int) -> list[dict]:
    """Randomly sample half train/half validation per stratum; never inspect test.

    This is a balanced audit design, not a population-prevalence sample. Keep
    source splits unchanged. Short strata are reported rather than duplicated.
    """
    if per_group < 2 or per_group % 2:
        raise ValueError("per-group must be a positive even number >= 2")
    if len({row["read_id"] for row in rows}) != len(rows):
        raise ValueError("duplicate read IDs within source manifest")
    groups = defaultdict(list)
    for row in rows:
        if row["split"] in {"train", "validation"}:
            groups[stratum(row), row["split"]].append(row)
    rng = random.Random(seed)
    selected = []
    for _key, group in sorted(groups.items()):
        group = sorted(group, key=lambda row: row["read_id"])
        selected.extend(rng.sample(group, min(per_group // 2, len(group))))
    return selected


def profile(signal: np.ndarray, start: int, end: int, bins: int = 500) -> dict:
    """Export display envelopes, not full signal, in absolute sample coordinates."""
    edges = np.unique(np.linspace(start, end, min(bins, end - start) + 1, dtype=int))
    pairs = list(zip(edges[:-1], edges[1:], strict=True))
    return {
        "sample": [float((a + b - 1) / 2) for a, b in pairs],
        "min_pa": [float(signal[a:b].min()) for a, b in pairs],
        "max_pa": [float(signal[a:b].max()) for a, b in pairs],
        "median_pa": [float(np.median(signal[a:b])) for a, b in pairs],
    }


def signal_metrics(
    adc: np.ndarray, signal: np.ndarray, start: int, end: int, cfg: dict
) -> tuple[dict, list[dict]]:
    """Measure pA anomalies with transparent heuristics, without a low-variance veto.

    ADC is original int16 [raw_samples]; calibrated signal is float64 pA in
    acquisition order. Suspected intervals are not Poly/adapter truth labels.
    """
    if not 0 <= start < end <= len(signal) or len(adc) != len(signal):
        raise ValueError("invalid signal/candidate coordinates")
    if not np.isfinite(signal).all():
        raise ValueError("nonfinite calibrated signal")
    candidate = signal[start:end]
    differences = np.diff(candidate)
    difference_center = float(np.median(differences)) if len(differences) else 0.0
    difference_mad = (
        float(np.median(np.abs(differences - difference_center)))
        if len(differences)
        else 0.0
    )
    spike_threshold = max(
        cfg["spike_absolute_pa"], cfg["spike_mad_multiplier"] * 1.4826 * difference_mad
    )
    spike_indices = (
        np.flatnonzero(np.abs(differences - difference_center) > spike_threshold)
        + start
    )
    bounds = np.iinfo(adc.dtype)
    adc_limits = (adc[start:end] == bounds.min) | (adc[start:end] == bounds.max)
    width = cfg["block_samples"]
    blocks = [(offset, min(end, offset + width)) for offset in range(start, end, width)]
    block_medians = np.asarray([np.median(signal[a:b]) for a, b in blocks])
    robust_sd = 1.4826 * float(np.median(np.abs(candidate - np.median(candidate))))
    edge_width = max(1, len(candidate) // 5)
    drift = float(
        np.median(candidate[-edge_width:]) - np.median(candidate[:edge_width])
    )
    within_block_sd = float(
        np.median(
            [
                1.4826 * np.median(np.abs(signal[a:b] - np.median(signal[a:b])))
                for a, b in blocks
            ]
        )
    )
    drift_flag = abs(drift) > max(
        cfg["drift_absolute_pa"], cfg["drift_robust_scale_multiplier"] * within_block_sd
    )
    shift_indices = np.flatnonzero(
        np.abs(np.diff(block_medians)) > cfg["level_shift_pa"]
    )
    intervals = [
        {
            "start_sample": int(i),
            "end_sample": int(i + 2),
            "kind": "large_adjacent_jump",
            "biological_identity": "unknown",
        }
        for i in spike_indices
    ]
    intervals += [
        {
            "start_sample": blocks[int(i)][0],
            "end_sample": blocks[int(i + 1)][1],
            "kind": "block_level_shift_possible_non_target",
            "biological_identity": "unknown",
        }
        for i in shift_indices
    ]
    if drift_flag:
        intervals.append(
            {
                "start_sample": start,
                "end_sample": end,
                "kind": "end_to_end_level_difference",
                "biological_identity": "unknown",
            }
        )
    flags = []
    spike_fraction = len(spike_indices) / max(1, len(differences))
    if spike_fraction > cfg["spike_fraction"]:
        flags.append("frequent_large_jumps")
    if float(adc_limits.mean()) > cfg["adc_limit_fraction"]:
        flags.append("adc_numeric_limit_samples")
    if drift_flag:
        flags.append("large_end_to_end_level_difference")
    if len(candidate) < cfg["minimum_candidate_samples"]:
        flags.append("candidate_below_technical_floor")
    return {
        "candidate_samples": len(candidate),
        "candidate_median_pa": float(np.median(candidate)),
        "candidate_p01_pa": float(np.quantile(candidate, 0.01)),
        "candidate_p99_pa": float(np.quantile(candidate, 0.99)),
        "candidate_robust_sd_pa": robust_sd,
        "within_block_robust_sd_pa": within_block_sd,
        "candidate_std_pa": float(candidate.std()),
        "adjacent_jump_threshold_pa": spike_threshold,
        "adjacent_jump_count": len(spike_indices),
        "adjacent_jump_fraction": spike_fraction,
        "adc_limit_fraction": float(adc_limits.mean()),
        "end_to_end_level_difference_pa": drift,
        "block_level_shift_count": len(shift_indices),
        "signal_flags": ";".join(flags),
        "low_variance_rejected": False,
        "edge_median_pa": float(np.median(candidate[-min(64, len(candidate)) :])),
    }, intervals


def bam_evidence(record: Any, source: dict, heads: dict[str, str], cfg: dict) -> dict:
    """Describe selected BAM evidence; never use called A counts as read truth."""
    name = str(record.reference_name or "")
    reasons = []
    output = {"bam_reference": name, "bam_mapping_quality": int(record.mapping_quality)}
    if name != source["reference_name"]:
        reasons.append("construct_disagreement")
    if ("reverse" if record.is_reverse else "forward") != source["orientation"]:
        reasons.append("orientation_disagreement")
    try:
        end = head_boundary(record, heads[name], 24, 0.1)
        boundary, _ = move_bounds(record, end, end)
        output["reproduced_head_boundary_sample"] = boundary
        output["head_boundary_delta_samples"] = boundary - int(
            source["head_boundary_sample"]
        )
        if output["head_boundary_delta_samples"]:
            reasons.append("head_boundary_not_reproduced")
        if not signal_lengths_agree(
            int(source["raw_signal_length"]),
            int(record.get_tag("ns")),
            int(record.get_tag("mv")[0]),
        ):
            reasons.append("raw_length_mismatch")
        tail = (record.query_sequence or "")[end:].upper()
        output["called_post_head_bases"] = len(tail)
        output["query_tail_start_base"] = end
        output["primary_query_length"] = record.query_length
        output["primary_is_reverse"] = bool(record.is_reverse)
        output["called_target_fraction"] = tail.count("A") / len(tail) if tail else ""
        longest = max(
            (len(list(group)) for base, group in groupby(tail) if base == "A"),
            default=0,
        )
        output["observed_sequence_length_nt"] = longest
        output["observed_length_definition"] = (
            "longest_exact_A_run_in_reference_oriented_post_head_basecall"
        )
        output["observed_length_source"] = "same_Dorado_BAM_not_independent"
        if (
            float(source["nominal_length_nt"]) > 0
            and len(tail) >= cfg["called_minimum_bases"]
            and 1 - tail.count("A") / len(tail) > cfg["called_non_target_fraction"]
        ):
            reasons.append("mostly_non_target_called_suffix")
        if source["orientation"] == "reverse":
            edge_query = (record.get_forward_sequence() or "")[:32]
        else:
            edge_query = (record.get_forward_sequence() or "")[-32:]
        output["called_raw_edge_gc_fraction"] = (
            (edge_query.count("C") + edge_query.count("G")) / len(edge_query)
            if edge_query
            else ""
        )
        nominal = float(source["nominal_length_nt"])
        output["called_nominal_discordance"] = bool(
            nominal > 0 and (longest < nominal * 0.25 or longest > nominal * 2)
        )
        output["dorado_pt_length_nt"] = (
            float(record.get_tag("pt"))
            if record.has_tag("pt") and float(record.get_tag("pt")) >= 0
            else ""
        )
    except (ValueError, KeyError, IndexError) as error:
        reasons.append("unresolved_bam_evidence:" + str(error))
    output["evidence_flags"] = ";".join(reasons)
    output["independent_length_status"] = "not_available"
    return output


def supplementary_span(
    cigar: list, reverse: bool, primary_reverse: bool, primary_length: int
) -> tuple[int, int] | None:
    """Project hard/soft clips to primary SEQ; incompatible lengths stay unknown."""
    if not cigar:
        return None
    total = sum(count for op, count in cigar if op in {0, 1, 4, 5, 7, 8})
    if total != primary_length:
        return None
    left = right = 0
    for op, count in cigar:
        if op not in {4, 5}:
            break
        left += count
    for op, count in reversed(cigar):
        if op not in {4, 5}:
            break
        right += count
    start, end = left, total - right
    if reverse != primary_reverse:
        start, end = total - end, total - start
    return (start, end) if 0 <= start < end <= total else None


def parser() -> argparse.ArgumentParser:
    """Expose explicit cohorts, local output boundaries and opt-in execution."""
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--config", type=Path)
    result.add_argument(
        "--cohort",
        nargs=2,
        action="append",
        required=True,
        metavar=("NAME", "MANIFEST"),
    )
    result.add_argument("--reference", type=Path, default=Path("fixed_len_ref.fa"))
    result.add_argument("--output-dir", type=Path, required=True)
    result.add_argument("--per-group", type=int, default=20)
    result.add_argument("--seed", type=int, default=20260923)
    result.add_argument("--thresholds", type=Path)
    result.add_argument("--run", action="store_true")
    return result


def prepare_plan(
    args: argparse.Namespace,
) -> tuple[dict, list[dict], list[dict], Path, dict]:
    """Read declared manifests/stat metadata only; no BAM or POD5 record access."""
    config = load_config(args.config)
    if config.paths.data_root is None or config.paths.work_root is None:
        raise ValueError("configure data_root and work_root")
    data, work = (
        config.paths.data_root.resolve(strict=True),
        config.paths.work_root.resolve(strict=True),
    )
    output = args.output_dir.resolve()
    boundary = ROOT / "outputs"
    if (
        boundary.resolve() != boundary
        or output == boundary
        or not output.is_relative_to(boundary)
        or output.is_relative_to(data)
        or output.exists()
    ):
        raise ValueError(
            "choose a new named directory inside this experiment's "
            "outputs, outside raw data"
        )
    cfg = dict(DEFAULTS)
    if args.thresholds:
        overrides = json.loads(args.thresholds.read_text())
        if set(overrides) - set(cfg):
            raise ValueError("unknown quality threshold")
        cfg.update(overrides)
    reference = (data / args.reference).resolve(strict=True)
    if not reference.is_relative_to(data):
        raise ValueError("reference must be inside data_root")
    selected, all_rows, sources = [], [], []
    names = set()
    for name, filename in args.cohort:
        if (
            name in names
            or not name
            or any(
                c
                not in (
                    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
                )
                for c in name
            )
        ):
            raise ValueError("unique simple cohort names required")
        names.add(name)
        path = (work / filename).resolve(strict=True)
        if not path.is_relative_to(work) or path.is_relative_to(data):
            raise ValueError("manifests must be inside work_root outside raw data")
        rows = read_table(path)
        chosen = sample_rows(rows, args.per_group, args.seed)
        sources.append(
            {
                "cohort": name,
                "path": str(path),
                "sha256": digest(path),
                "rows": len(rows),
                "strata": dict(Counter(stratum(row) for row in chosen)),
                "quota_deficits": {
                    key: max(
                        0, args.per_group - sum(stratum(row) == key for row in chosen)
                    )
                    for key in sorted({stratum(row) for row in rows})
                },
            }
        )
        for row in rows:
            all_rows.append({**row, "cohort": name})
        for row in chosen:
            row = {**row, "cohort": name}
            for field in ("pod5_path", "bam_path"):
                candidate = Path(row[field]).resolve(strict=True)
                if not candidate.is_relative_to(data):
                    raise ValueError(f"source outside data_root: {field}")
            row["audit_key"] = f"r{len(selected) + 1:04d}"
            selected.append(row)
    if not selected:
        raise ValueError("no train/validation reads to audit")
    unique = {
        (row["pod5_path"], row["read_id"]): int(row["raw_signal_length"])
        for row in selected
    }
    bam_paths = {row["bam_path"] for row in selected}
    plan = {
        "created_utc": datetime.now(UTC).isoformat(),
        "run": args.run,
        "cohorts": sources,
        "seed": args.seed,
        "per_group": args.per_group,
        "selected_rows": len(selected),
        "unique_raw_reads": len(unique),
        "estimated_signal_samples": sum(
            int(row["raw_signal_length"]) for row in selected
        ),
        "estimated_signal_int16_bytes": 2
        * sum(int(row["raw_signal_length"]) for row in selected),
        "bam_sources": {path: fingerprint(Path(path)) for path in sorted(bam_paths)},
        "full_bam_bytes": sum(Path(path).stat().st_size for path in bam_paths),
        "reference": str(reference),
        "reference_sha256": digest(reference),
        "output_dir": str(output),
        "thresholds": cfg,
        "resources": {
            "gpu": False,
            "model_weights": False,
            "runtime": (
                "one sequential pass per declared BAM, then bounded UUID "
                "signal reads; minutes"
            ),
            "output_estimate": (
                "20-100 MB of tables/envelopes/figures, plus local caches"
            ),
            "memory": "read-ID metadata plus one raw read at a time",
        },
        "limitations": [
            (
                "Balanced train/validation audit; never test; no "
                "whole-dataset prevalence claim."
            ),
            (
                "No independent length measurements available; "
                "nominal/called lengths stay distinct."
            ),
            (
                "Anomaly thresholds are diagnostic heuristics, not trained "
                "filters or biological endpoints."
            ),
            "Low variance alone never rejects a read.",
            "Cohort names do not establish independent sequencing batches.",
        ],
        "code_sha256": {p.name: digest(p) for p in sorted(ROOT.glob("*.py"))},
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
        ).strip(),
        "bonito_commit": subprocess.check_output(
            ["git", "-C", str(REPO / "src/bonito"), "rev-parse", "HEAD"], text=True
        ).strip(),
    }
    return plan, selected, all_rows, data, cfg


def extract_bams(
    selected: list[dict], heads: dict, cfg: dict, plan: dict
) -> tuple[dict, list[dict]]:
    """Scan declared BAMs once, retain selected IDs only, audit ambiguous primaries."""
    import pysam

    by_bam = defaultdict(dict)
    for row in selected:
        by_bam[row["bam_path"]][row["read_id"]] = row
    evidence, scans = {}, []
    for filename, wanted in sorted(by_bam.items()):
        path = Path(filename)
        before = fingerprint(path)
        if before != plan["bam_sources"][filename]:
            raise ValueError("BAM changed since preflight")
        primary = Counter()
        supplementary = defaultdict(list)
        start = last = time.monotonic()
        count = 0
        with pysam.AlignmentFile(path, "rb", check_sq=False) as bam:
            for record in bam.fetch(until_eof=True):
                count += 1
                if time.monotonic() - last > 20:
                    print(
                        (
                            f"BAM {path.name}: {count:,} records; "
                            f"{len(primary)}/{len(wanted)} selected IDs"
                        ),
                        flush=True,
                    )
                    last = time.monotonic()
                if record.query_name not in wanted:
                    continue
                key = filename, record.query_name
                if record.is_supplementary:
                    supplementary[record.query_name].append(
                        {
                            "cigar": record.cigartuples,
                            "reverse": bool(record.is_reverse),
                            "mapq": int(record.mapping_quality),
                        }
                    )
                    continue
                if record.is_secondary:
                    continue
                primary[record.query_name] += 1
                if primary[record.query_name] == 1:
                    evidence[key] = bam_evidence(
                        record, wanted[record.query_name], heads, cfg
                    )
        if fingerprint(path) != before:
            raise ValueError("BAM modified during read-only extraction")
        for read_id in wanted:
            key = filename, read_id
            value = evidence.setdefault(
                key,
                {
                    "evidence_flags": "primary_not_found",
                    "independent_length_status": "not_available",
                },
            )
            value["primary_count"] = primary[read_id]
            value["supplementary_count"] = len(supplementary[read_id])
            overlaps = []
            for alignment in supplementary[read_id]:
                if "primary_query_length" not in value:
                    continue
                span = supplementary_span(
                    alignment["cigar"],
                    alignment["reverse"],
                    value["primary_is_reverse"],
                    value["primary_query_length"],
                )
                if span is not None and alignment["mapq"] >= 20:
                    overlaps.append(
                        max(
                            0,
                            min(span[1], value["primary_query_length"])
                            - max(span[0], value["query_tail_start_base"]),
                        )
                    )
            value["supplementary_max_suffix_overlap_bases"] = max(overlaps, default=0)
            if (
                value["supplementary_max_suffix_overlap_bases"] > 0
                and float(wanted[read_id]["nominal_length_nt"]) > 0
            ):
                value["evidence_flags"] += (
                    ";supplementary_alignment_overlaps_called_suffix"
                )
            if primary[read_id] > 1:
                value["evidence_flags"] += ";duplicate_primary"
        scans.append(
            {
                "path": filename,
                "records_scanned": count,
                "selected_primary_ids": len(primary),
                "elapsed_seconds": time.monotonic() - start,
                "before": before,
                "after": fingerprint(path),
            }
        )
    return evidence, scans


def run(args: argparse.Namespace) -> dict:
    """Execute bounded audits and preserve a per-read failure row on access errors."""
    plan, selected, all_rows, data, cfg = prepare_plan(args)
    print(json.dumps(plan, indent=2, ensure_ascii=False), flush=True)
    if not args.run:
        return plan
    import pod5

    output = Path(plan["output_dir"])
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / "plan.json", plan)
    write_table(output / "selection.tsv", selected)
    # Baselines consume metadata only; no signal is read for unselected rows.
    fields = [
        "cohort",
        "read_id",
        "split",
        "nominal_length_nt",
        "poly_type",
        "orientation",
        "chunk_start_sample",
        "chunk_end_sample",
        "pod5_file_id",
        "reference_name",
    ]
    write_table(
        output / "baseline_metadata.tsv",
        [{key: row[key] for key in fields} for row in all_rows],
        fields,
    )
    evidence, scans = extract_bams(
        selected, load_heads(Path(plan["reference"])), cfg, plan
    )
    audits, waveforms, intervals, inputs = [], [], [], []
    by_file = defaultdict(list)
    for row in selected:
        by_file[row["pod5_path"]].append(row)
    for filename, group in sorted(by_file.items()):
        path = Path(filename).resolve(strict=True)
        if not path.is_relative_to(data):
            raise ValueError("POD5 escaped raw root")
        before = fingerprint(path)
        with ExitStack() as stack:
            reader = stack.enter_context(pod5.Reader(path))
            for row in group:
                item = {**row, **evidence[row["bam_path"], row["read_id"]]}
                try:
                    matches = list(
                        reader.reads(selection=[row["read_id"]], missing_ok=True)
                    )
                    if len(matches) != 1:
                        raise ValueError("missing_or_duplicate_POD5_read")
                    read = matches[0]
                    adc = read.signal
                    if len(adc) != int(row["raw_signal_length"]):
                        raise ValueError("raw_signal_length_mismatch")
                    signal = (
                        adc.astype(np.float64) + read.calibration.offset
                    ) * read.calibration.scale
                    a, b = int(row["chunk_start_sample"]), int(row["chunk_end_sample"])
                    metrics, spans = signal_metrics(adc, signal, a, b, cfg)
                    item.update(metrics)
                    edge = (
                        signal[a : min(b, a + 64)]
                        if row["orientation"] == "reverse"
                        else signal[max(a, b - 64) : b]
                    )
                    item["raw_edge_median_pa"] = float(np.median(edge))
                    item.update(
                        sample_rate_hz=float(read.run_info.sample_rate),
                        acquisition_id=str(read.run_info.acquisition_id),
                        protocol_run_id=str(read.run_info.protocol_run_id),
                        channel=int(read.pore.channel),
                        candidate_duration_ms=(b - a)
                        * 1000
                        / float(read.run_info.sample_rate),
                        signal_status="ok",
                        failure_reason="",
                    )
                    waveforms.append(
                        {
                            "audit_key": row["audit_key"],
                            "full": profile(signal, 0, len(signal)),
                            "candidate": profile(signal, a, b),
                            "boundary": profile(
                                signal, max(0, a - 256), min(len(signal), a + 512)
                            )
                            if row["orientation"] == "forward"
                            else profile(
                                signal, max(0, b - 512), min(len(signal), b + 256)
                            ),
                        }
                    )
                    intervals.extend(
                        {"audit_key": row["audit_key"], **span} for span in spans
                    )
                    flags = ";".join(
                        filter(
                            None, [item["signal_flags"], item.get("evidence_flags", "")]
                        )
                    )
                    item["automatic_flags"] = flags
                    item["automatic_assessment"] = "存疑" if flags else "无法判断"
                    item["assessment_reason"] = (
                        "automatic_risk_flags"
                        if flags
                        else (
                            "no_automatic_red_flag_but_boundary_and_comple"
                            "teness_unverified"
                        )
                    )
                except (OSError, ValueError, RuntimeError) as error:
                    item.update(
                        signal_status="failure",
                        failure_reason=str(error),
                        automatic_assessment="无法判断",
                        assessment_reason="signal_access_or_coordinate_failure",
                    )
                item.update(
                    review_verdict="",
                    reviewer="",
                    review_notes="",
                    independent_length_nt="",
                    independent_length_method="",
                    independent_length_status="not_available",
                )
                audits.append(item)
        if fingerprint(path) != before:
            raise ValueError("POD5 modified during read-only audit")
        inputs.append({"path": filename, "before": before, "after": fingerprint(path)})
    write_table(output / "read_audit.tsv", audits)
    write_table(
        output / "suspected_intervals.tsv",
        intervals,
        ["audit_key", "start_sample", "end_sample", "kind", "biological_identity"],
    )
    write_table(
        output / "review_annotations.tsv",
        [
            {
                key: item[key]
                for key in (
                    "audit_key",
                    "review_verdict",
                    "reviewer",
                    "review_notes",
                    "independent_length_nt",
                    "independent_length_method",
                )
            }
            for item in audits
        ],
    )
    save_json(output / "waveforms.json", waveforms)
    summary = {
        "status": "complete",
        "finished_utc": datetime.now(UTC).isoformat(),
        "rows": len(audits),
        "signal_status": dict(Counter(row["signal_status"] for row in audits)),
        "automatic_assessments": dict(
            Counter(row["automatic_assessment"] for row in audits)
        ),
        "independent_length_available": 0,
        "bam_scans": scans,
        "pod5_read_only_checks": inputs,
        "labels_modified": False,
    }
    save_json(output / "extraction_summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary


if __name__ == "__main__":
    try:
        run(parser().parse_args())
    except (OSError, ValueError, KeyError) as error:
        print(f"Audit failed: {error}", file=sys.stderr)
        raise SystemExit(2) from error

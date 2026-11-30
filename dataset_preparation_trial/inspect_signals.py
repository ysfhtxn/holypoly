"""Inspect sampled UUIDs without promoting nominal labels to read-level truth."""

from __future__ import annotations

import json
import sqlite3
from collections import Counter, defaultdict
from datetime import UTC, datetime
from itertools import groupby
from pathlib import Path

import numpy as np
from common import fingerprint, save_json, sha256, within, write_table
from signals import profile, signal_metrics, supplementary_span

from holypoly.datasets.prepare import head_boundary, head_poly_bounds, load_heads
from holypoly.datasets.prepare_sequence import select_head_window
from holypoly.datasets.signal_metadata import signal_lengths_agree

THRESHOLDS = {
    "block_samples": 64,
    "spike_absolute_pa": 30.0,
    "spike_mad_multiplier": 12.0,
    "drift_absolute_pa": 20.0,
    "drift_robust_scale_multiplier": 3.0,
    "adc_limit_fraction": 0.001,
    "spike_fraction": 0.01,
    "level_shift_pa": 25.0,
}


def provisional_pool(row: dict, settings: dict) -> str:
    """Route weak examples without inventing complete-Poly or read-truth labels."""
    if row["signal_status"] != "ok":
        return "technical_failure"
    if row["candidate_samples"] > settings["model_input_samples"]:
        return "long_candidate"
    if row["candidate_samples"] < settings["minimum_candidate_samples"]:
        return "challenge"
    return "challenge" if row["risk_flags"] else "main_weak"


def inspect_record(
    record,
    source: dict,
    adc: np.ndarray,
    signal: np.ndarray,
    heads: dict,
    settings: dict,
    supplementary: list,
) -> tuple:
    """Return evidence and head-only sequence; all sample intervals are raw [a,b)."""
    if not signal_lengths_agree(
        len(adc), int(record.get_tag("ns")), int(record.get_tag("mv")[0])
    ):
        raise ValueError("POD5_Dorado_signal_length_mismatch")
    name = source["reference_name"]
    if record.reference_name != name:
        raise ValueError("reference_changed_from_catalog")
    head_end = head_boundary(
        record, heads[name], settings["anchor_bases"], settings["anchor_error_rate"]
    )
    # Do not apply the training cap: retain the full long-read candidate.
    a, b, boundary = head_poly_bounds(
        record, head_end, len(adc), max(len(adc), settings["model_input_samples"]), 1
    )
    metrics, intervals = signal_metrics(
        adc,
        signal,
        a,
        b,
        {
            **THRESHOLDS,
            "minimum_candidate_samples": settings["minimum_candidate_samples"],
        },
    )
    flags = [v for v in metrics["signal_flags"].split(";") if v]
    if metrics["block_level_shift_count"]:
        flags.append("block_level_shift_possible_non_target")
    tail = (record.query_sequence or "")[head_end:].upper()
    longest = max((len(list(v)) for base, v in groupby(tail) if base == "A"), default=0)
    target_fraction = tail.count("A") / len(tail) if tail else None
    if source["nominal_length_nt"] > 0 and len(tail) >= 20 and target_fraction < 0.5:
        flags.append("mostly_non_target_called_suffix")
    overlap = 0
    for alignment in supplementary:
        span = supplementary_span(
            alignment["cigar"],
            alignment["reverse"],
            bool(record.is_reverse),
            record.query_length,
        )
        if span and alignment["mapq"] >= 20:
            overlap = max(
                overlap,
                max(0, min(span[1], record.query_length) - max(span[0], head_end)),
            )
    if overlap and source["nominal_length_nt"] > 0:
        flags.append("supplementary_overlaps_called_suffix")
    if b - a < settings["minimum_candidate_samples"]:
        flags.append("candidate_below_training_minimum")
    if b - a > settings["model_input_samples"]:
        flags.append("candidate_exceeds_training_window")
    evidence = {
        **source,
        **metrics,
        "raw_signal_length": len(adc),
        "head_end_base": head_end,
        "candidate_start_sample": a,
        "candidate_end_sample": b,
        "chunk_start_sample": a,
        "chunk_end_sample": b,
        "head_boundary_sample": boundary,
        "head_excluded": True,
        "poly_start_sample": "",
        "poly_end_sample": "",
        "poly_is_complete": "",
        "completeness_status": "unknown",
        "signal_status": "ok",
        "failure_reason": "",
        "nominal_status": "poly_present" if source["nominal_length_nt"] else "zero_nt",
        "label_source": "construct_nominal_weak_supervision",
        "training_length_nt": source["nominal_length_nt"],
        "observed_sequence_length_nt": longest,
        "observed_length_definition": (
            "longest_exact_A_in_reference_oriented_post_head_basecall"
        ),
        "observed_length_source": "same_Dorado_BAM_not_independent",
        "called_post_head_bases": len(tail),
        "called_target_fraction": target_fraction,
        "supplementary_suffix_overlap_bases": overlap,
        "pretrim_overlap_samples": max(0, min(b, int(record.get_tag("ts"))) - a),
        "independent_length_status": "not_available",
        "independent_length_nt": "",
        "independent_length_method": "",
        "location_supervision": False,
        "boundary_source": "Dorado_head_anchor_moves_provisional",
        "construct_design_status": "not_independently_verified",
        "risk_flags": ";".join(flags),
        "sequence_status": "unavailable",
        "sequence_failure_reason": "",
        "boundary_refinement_status": "manual_evidence_needed",
    }
    sequence = None
    try:
        window = select_head_window(
            record,
            heads[name],
            target_bases=settings["head_target_bases"],
            margin_bases=settings["head_margin_bases"],
            min_base_quality=settings["head_min_base_quality"],
            min_mapping_quality=settings["min_mapping_quality"],
            max_homopolymer=settings["head_max_homopolymer"],
        )
        start, end = window["chunk_start_sample"], window["chunk_end_sample"]
        if (
            not 0 <= start < end <= len(adc)
            or end - start > settings["head_max_signal_samples"]
        ):
            raise ValueError("head_sequence_window_out_of_range")
        if max(start, a) < min(end, b):
            raise ValueError("head_sequence_window_overlaps_length_input")
        sequence = {
            "read_id": source["read_id"],
            "source": source["source"],
            "pod5_path": source["pod5_path"],
            "split": source["split"],
            "orientation": source["orientation"],
            "raw_signal_length": len(adc),
            "reference_name": name,
            **window,
        }
        evidence["sequence_status"] = "accepted"
    except (ValueError, KeyError, IndexError) as error:
        evidence["sequence_failure_reason"] = str(error)
    evidence["pool"] = provisional_pool(evidence, settings)
    hypotheses = [
        {
            "kind": "provisional_head_side_boundary",
            "start_sample": boundary,
            "end_sample": boundary,
            "biological_identity": "head_anchor_provisional",
        },
        {
            "kind": "raw_edge_candidate_not_Poly_endpoint",
            "start_sample": a,
            "end_sample": b,
            "biological_identity": "unknown",
        },
    ]
    if evidence["pretrim_overlap_samples"]:
        hypotheses.append(
            {
                "kind": "Dorado_pretrim_overlap_not_confirmed_adapter",
                "start_sample": a,
                "end_sample": a + evidence["pretrim_overlap_samples"],
                "biological_identity": "unknown",
            }
        )
    return evidence, sequence, intervals + hypotheses


def inspect_selected(plan: dict, output: Path, reader_factory=None) -> dict:
    """Read bounded POD5 samples using retained SAMs; never rescan BAMs."""
    import pysam

    if reader_factory is None:
        import pod5

        reader_factory = pod5.Reader
    if (output / "signal_summary.json").exists():
        raise FileExistsError("signal audit already completed; choose a new run")
    settings = plan["settings"]
    data = Path(plan["data_root"]).resolve(strict=True)
    if sha256(Path(plan["reference"])) != plan["reference_sha256"]:
        raise ValueError("reference changed since catalog")
    heads = load_heads(Path(plan["reference"]))
    db = sqlite3.connect(output / "catalog.sqlite")
    db.row_factory = sqlite3.Row
    db.execute(
        "CREATE INDEX IF NOT EXISTS supplement_lookup ON supplementary(source,read_id)"
    )
    headers = {
        r["source"]: pysam.AlignmentHeader.from_dict(json.loads(r["header"]))
        for r in db.execute("SELECT * FROM source_headers")
    }
    sources = {s["name"]: s for s in plan["sources"]}
    samples = [
        dict(r)
        for r in db.execute(
            "SELECT reads.*,sample_records.sam FROM reads "
            "JOIN sample_records USING(source,read_id) ORD"
            "ER BY source,read_id"
        )
    ]
    groups = defaultdict(list)
    for row in samples:
        groups[row["pod5_path"]].append(row)
    audits, sequences, all_spans, waves, checks = [], [], [], [], []
    for filename, group in sorted(groups.items()):
        path = None
        try:
            path = within(Path(filename), data)
            # Confine selected files to the declared source POD5 subtree.
            for row in group:
                within(path, Path(sources[row["source"]]["pod5_dir"]))
            before = fingerprint(path)
            reader = reader_factory(path)
        except (OSError, ValueError, RuntimeError) as error:
            reader, before, opening_error = None, None, str(error)
        try:
            for row in group:
                source = {key: value for key, value in row.items() if key != "sam"}
                audit_key = f"r{len(audits) + 1:04d}"
                try:
                    if reader is None:
                        raise ValueError(opening_error)
                    matches = list(
                        reader.reads(selection=[row["read_id"]], missing_ok=True)
                    )
                    if len(matches) != 1:
                        raise ValueError("missing_or_duplicate_POD5_UUID")
                    read = matches[0]
                    adc = read.signal
                    signal = (
                        adc.astype(np.float64) + read.calibration.offset
                    ) * read.calibration.scale
                    record = pysam.AlignedSegment.fromstring(
                        row["sam"], headers[row["source"]]
                    )
                    supplementary = [
                        json.loads(r[0])
                        for r in db.execute(
                            (
                                "SELECT alignment FROM supplementary WHERE sou"
                                "rce=? AND read_id=?"
                            ),
                            (row["source"], row["read_id"]),
                        )
                    ]
                    evidence, sequence, spans = inspect_record(
                        record, source, adc, signal, heads, settings, supplementary
                    )
                    evidence.update(
                        sample_rate_hz=float(read.run_info.sample_rate),
                        acquisition_id=str(read.run_info.acquisition_id),
                        protocol_run_id=str(read.run_info.protocol_run_id),
                        channel=int(read.pore.channel),
                        candidate_duration_ms=evidence["candidate_samples"]
                        * 1000
                        / float(read.run_info.sample_rate),
                    )
                    a, b = (
                        evidence["candidate_start_sample"],
                        evidence["candidate_end_sample"],
                    )
                    boundary = evidence["head_boundary_sample"]
                    waves.append(
                        {
                            "audit_key": audit_key,
                            "full": profile(signal, 0, len(signal)),
                            "candidate": profile(signal, a, b),
                            "boundary": profile(
                                signal,
                                max(0, boundary - 384),
                                min(len(signal), boundary + 384),
                            ),
                        }
                    )
                    if sequence:
                        sequences.append(sequence)
                    all_spans.extend({"audit_key": audit_key, **span} for span in spans)
                except (
                    OSError,
                    ValueError,
                    RuntimeError,
                    KeyError,
                    IndexError,
                ) as error:
                    evidence = {
                        **source,
                        "signal_status": "failure",
                        "pool": "technical_failure",
                        "failure_reason": str(error),
                        "risk_flags": "",
                        "independent_length_status": "not_available",
                        "completeness_status": "unknown",
                        "label_source": "construct_nominal_weak_supervision",
                    }
                evidence["audit_key"] = audit_key
                evidence["review_verdict"] = ""
                evidence["reviewer"] = ""
                evidence["review_notes"] = ""
                audits.append(evidence)
                db.execute(
                    "INSERT INTO signal_evidence VALUES (?,?,?)",
                    (
                        row["source"],
                        row["read_id"],
                        json.dumps(evidence, ensure_ascii=False, allow_nan=False),
                    ),
                )
                db.execute(
                    (
                        "UPDATE reads SET signal_status=?,pool=?,candi"
                        "date_start_sample=?,candidate_end_sample=? WH"
                        "ERE source=? AND read_id=?"
                    ),
                    (
                        evidence["signal_status"],
                        evidence["pool"],
                        evidence.get("candidate_start_sample"),
                        evidence.get("candidate_end_sample"),
                        row["source"],
                        row["read_id"],
                    ),
                )
        finally:
            if reader is not None:
                reader.close()
            if path is not None and before is not None:
                after = fingerprint(path)
                if before != after:
                    raise ValueError("POD5 changed during read-only signal access")
                checks.append({"path": str(path), "before": before, "after": after})
        print(f"Signal audit: {len(audits)}/{len(samples)} selected reads", flush=True)
    db.commit()
    db.close()
    write_table(output / "read_evidence.tsv", audits)
    write_table(
        output / "head_sequence_evidence.tsv",
        sequences,
        list(dict.fromkeys(key for r in sequences for key in r))
        or ["read_id", "split"],
    )
    write_table(
        output / "boundary_hypotheses.tsv",
        all_spans,
        ["audit_key", "kind", "start_sample", "end_sample", "biological_identity"],
    )
    write_table(
        output / "review_template.tsv",
        audits,
        ["audit_key", "read_id", "review_verdict", "reviewer", "review_notes"],
    )
    save_json(output / "waveforms.json", waves)
    summary = {
        "completed_utc": datetime.now(UTC).isoformat(),
        "reads": len(audits),
        "signal_status": dict(Counter(r["signal_status"] for r in audits)),
        "pools": dict(Counter(r["pool"] for r in audits)),
        "head_sequence_reads": len(sequences),
        "thresholds": THRESHOLDS,
        "source_checks": checks,
        "low_variance_rejected": False,
        "independent_length_measurements": 0,
        "BAM_rescans": 0,
        "automatic_Poly_endpoint_certifications": 0,
        "risk_flags": dict(
            Counter(
                flag for row in audits for flag in row["risk_flags"].split(";") if flag
            )
        ),
        "failure_reasons": dict(
            Counter(
                row["failure_reason"] for row in audits if row["signal_status"] != "ok"
            )
        ),
        "strata": [
            {
                "source": key[0],
                "nominal_length_nt": key[1],
                "orientation": key[2],
                "pool": key[3],
                "reads": count,
            }
            for key, count in sorted(
                Counter(
                    (r["source"], r["nominal_length_nt"], r["orientation"], r["pool"])
                    for r in audits
                ).items()
            )
        ],
    }
    save_json(output / "signal_summary.json", summary)
    return summary

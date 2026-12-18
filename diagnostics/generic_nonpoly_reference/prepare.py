"""Plan or explicitly scan one BAM for a fixed-cohort, reference-free diagnostic."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from common import ROOT, cohort, digest, output_path, provenance, save_json, save_table
from generic_windows import WindowConfig, extract_windows, missing_features


def main() -> None:
    """Default to metadata-only preflight; --scan-bam performs the announced scan."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", required=True, type=Path)
    parser.add_argument("--bam", required=True, type=Path)
    parser.add_argument("--source-name", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--window-config", type=Path, default=ROOT / "window_config.json"
    )
    parser.add_argument("--scan-bam", action="store_true")
    args = parser.parse_args()
    output = output_path(args.output_dir)
    bam, source = args.bam.resolve(strict=True), args.cohort.resolve(strict=True)
    if output.is_relative_to(bam.parent) or output.is_relative_to(source.parent):
        raise ValueError("output cannot be inside an input directory")
    rows = cohort(source)
    if len(rows) > 5000 or sum(row["split"] == "train" for row in rows) > 1400:
        raise ValueError("bounded diagnostic permits <=5000 total and <=1400 train")
    config = WindowConfig(**json.loads(args.window_config.read_text()))
    before = bam.stat()
    plan = {
        "schema": "generic-nonpoly-reference-v1",
        "started_utc": datetime.now(UTC).isoformat(),
        "command": sys.argv,
        "cohort": str(source),
        "cohort_sha256": digest(source),
        "window_config_sha256": digest(args.window_config),
        "bam": str(bam),
        "bam_bytes": before.st_size,
        "bam_mtime_ns": before.st_mtime_ns,
        "basecaller_source": args.source_name,
        "split_counts": dict(Counter(row["split"] for row in rows)),
        "nominal_counts": dict(Counter(row["nominal_length_nt"] for row in rows)),
        "window_config": asdict(config),
        "scan_bam": args.scan_bam,
        "test_used": False,
        "label_source": "unchanged_construct_nominal_weak_supervision",
        "candidate_duration": "fixed_from_previous_cohort_not_redetected_interval",
        "reference_free_extraction": True,
        "cohort_limitation": "Previous cohort selected for known-head availability.",
        "expected_resources": {
            "bam_passes": 1 if args.scan_bam else 0,
            "cpu_minutes_estimate": "1-5 (disk speed dependent)",
            "output_mib_estimate": "5-20",
            "gpu": False,
            "pod5": False,
        },
        **provenance(),
    }
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / "plan.json", plan)
    save_table(output / "cohort.tsv", rows)
    print(json.dumps(plan, ensure_ascii=False), flush=True)
    if not args.scan_bam:
        print("Preflight only. BAM records were not read; no fits performed.")
        return
    import pysam

    wanted = {row["read_id"] for row in rows}
    extracted, windows = {}, []
    started = time.monotonic()
    records_scanned = 0
    last_progress = started
    with pysam.AlignmentFile(str(bam), "rb", check_sq=False) as records:
        for record in records.fetch(until_eof=True):
            records_scanned += 1
            if time.monotonic() - last_progress >= 15:
                print(
                    f"BAM records scanned: {records_scanned:,}; "
                    f"selected primary reads: {len(extracted):,}/{len(wanted):,}",
                    flush=True,
                )
                last_progress = time.monotonic()
            read_id = record.query_name
            if read_id not in wanted or record.is_secondary or record.is_supplementary:
                continue
            if read_id in extracted:
                raise ValueError(
                    "duplicate selected primary read; refusing ambiguous input"
                )
            if (
                record.has_tag("pi")
                or (record.has_tag("dx") and record.get_tag("dx") != 0)
                or any(op == 5 for op, _ in (record.cigartuples or []))
            ):
                extracted[read_id] = missing_features(
                    "unsupported_split_duplex_hardclip"
                )
                continue
            if not all(record.has_tag(tag) for tag in ("mv", "ts", "ns")):
                extracted[read_id] = missing_features("missing_move_tags")
                continue
            quality = record.get_forward_qualities()
            result, read_windows = extract_windows(
                record.get_forward_sequence() or "",
                None if quality is None else list(quality),
                list(record.get_tag("mv")),
                trim_samples=int(record.get_tag("ts")),
                raw_samples=int(record.get_tag("ns")),
                config=config,
            )
            extracted[read_id] = result
            windows.extend({"read_id": read_id, **window} for window in read_windows)
    after = bam.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("source BAM changed during scan")
    features = [
        {**row, **extracted.get(row["read_id"], missing_features("read_not_found"))}
        for row in rows
    ]
    save_table(output / "features.tsv", features)
    save_table(
        output / "window_metrics.tsv",
        windows,
        fields=[
            "read_id",
            "window_index",
            "start_base",
            "end_base",
            "start_sample",
            "end_sample",
            "mean_q",
            "samples_per_base",
            "status",
        ],
    )
    coverage = []
    for split in ("train", "validation"):
        for nominal in sorted({float(row["nominal_length_nt"]) for row in rows}):
            group = [
                row
                for row in features
                if row["split"] == split and float(row["nominal_length_nt"]) == nominal
            ]
            coverage.append(
                {
                    "split": split,
                    "nominal_length_nt": nominal,
                    "reads": len(group),
                    "reference_available": sum(
                        row["reference_available"] for row in group
                    ),
                    "status_counts": json.dumps(
                        dict(Counter(row["reference_status"] for row in group)),
                        sort_keys=True,
                    ),
                }
            )
    save_table(output / "coverage.tsv", coverage)
    save_json(
        output / "scan_summary.json",
        {
            "finished_utc": datetime.now(UTC).isoformat(),
            "elapsed_seconds": time.monotonic() - started,
            "records_scanned": records_scanned,
            "selected_primary_found": len(extracted),
            "cohort_rows_retained": len(features),
            "source_unchanged": True,
            "window_status_counts": dict(Counter(row["status"] for row in windows)),
            "read_status_counts": dict(
                Counter(row["reference_status"] for row in features)
            ),
            "pysam_version": pysam.__version__,
            "python_version": sys.version,
        },
    )
    print(f"Finished: {len(features)} cohort rows retained. Outputs: {output}")


if __name__ == "__main__":
    main()

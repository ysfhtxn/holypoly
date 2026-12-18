"""Extract existing 96-base timing for a bounded list of other-run test reads."""

import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from holypoly.datasets.prepare_timing_reference import scan_timing_references
from holypoly.training.data import _parse_manifest_row


def main():
    """Read only the test records and preserve a row even where timing fails."""
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--max-records", type=int, required=True)
    args = parser.parse_args()
    source = json.loads((args.manifest.parent / "summary.json").read_text())
    assert 0 < args.max_records < source["scan_counts"]["dorado_records"]
    selected = {}
    with args.manifest.open() as stream:
        for i, row in enumerate(csv.DictReader(stream, delimiter="\t"), start=2):
            if row["split"] == "test":
                rec = _parse_manifest_row(row, i, args.manifest)
                assert rec.read_id not in selected and rec.orientation == "forward"
                selected[rec.read_id] = rec
    assert len(selected) == 700
    (bam,) = {r.bam_path for r in selected.values()}
    assert bam.resolve().is_relative_to(
        Path(os.environ["HOLYPOLY_DATA_ROOT"]).resolve(strict=True)
    )
    begin = datetime.now(UTC).isoformat()
    details, _, scanned, elapsed = scan_timing_references(
        bam, selected, max_records=args.max_records
    )
    stats = Counter()
    with (args.out / "timing.tsv").open("x") as stream:
        columns = [
            "read_id",
            "reference_status",
            "reference_samples_per_base",
            "reference_log_rate_sd",
            "window_valid_count",
        ]
        writer = csv.DictWriter(
            stream, fieldnames=columns, delimiter="\t", extrasaction="ignore"
        )
        writer.writeheader()
        for uid in selected:
            data = details.get(uid, dict(reference_status="not_found_in_bounded_scan"))
            stats[data["reference_status"]] += 1
            writer.writerow(dict(read_id=uid, **data))
    evidence = dict(
        started=begin,
        finished=datetime.now(UTC).isoformat(),
        status=dict(stats),
        rows=scanned,
        seconds=elapsed,
        bam_size=bam.stat().st_size,
        bam_mtime_ns=bam.stat().st_mtime_ns,
        source_sha=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
    )
    print(evidence)
    (args.out / "timing.json").write_text(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()

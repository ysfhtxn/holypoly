"""Prepare small train/all-validation timing features in one authorized BAM pass."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from probe_head_windows import (
    aligned_head_map,
    move_positions,
    reference_windows,
    save_table,
    table,
    window_metrics,
)

ROOT = Path(__file__).resolve().parent


def select_train(rows: list[dict], per_group: int, seed: int) -> list[dict]:
    """Select a deterministic balanced train subset, without using signal features."""
    groups = defaultdict(list)
    for row in rows:
        if row["split"] == "train":
            groups[float(row["nominal_length_nt"])].append(row)
    result = []
    for nominal in sorted(groups):
        selected = sorted(
            groups[nominal],
            key=lambda row: hashlib.sha256(
                f"{seed}:{row['read_id']}".encode()
            ).digest(),
        )
        if len(selected) < per_group:
            raise ValueError("not enough eligible train reads")
        result.extend(selected[:per_group])
    return result


def aggregate_windows(rows: list[dict], width: int) -> dict:
    """Keep missingness and dispersion; do not impute using construct labels."""
    values = np.asarray(
        [
            float(r["samples_per_base"])
            for r in rows
            if r["status"] == "ok" and r["window_id"].startswith(f"fixed{width}_")
        ]
    )
    return {
        f"head{width}_count": len(values),
        f"head{width}_median_samples_per_base": (
            float(np.median(values)) if len(values) >= 2 else ""
        ),
        f"head{width}_log_rate_sd": (
            float(np.std(np.log(values))) if len(values) >= 2 else ""
        ),
    }


def main() -> None:
    """Export only selected timing metadata, never raw current or model outputs."""
    import pysam
    from tqdm import tqdm

    from holypoly.datasets.prepare import load_heads

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-dir", type=Path, required=True)
    parser.add_argument("--step2-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--per-group", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20260923)
    parser.add_argument("--scan-bam", action="store_true")
    args = parser.parse_args()
    metadata_dir, step2, output, data = (
        path.resolve()
        for path in (args.metadata_dir, args.step2_dir, args.output_dir, args.data_root)
    )
    if not all(
        p.is_relative_to(ROOT / "outputs") for p in (metadata_dir, step2, output)
    ):
        raise ValueError("diagnostic inputs/outputs must be local")
    if output.exists() or output.is_relative_to(data):
        raise ValueError("require new output outside raw data")
    if not 1 <= args.per_group <= 200:
        raise ValueError("bounded experiment requires 1..200 train reads per group")
    metadata = json.loads((metadata_dir / "metadata_summary.json").read_text())
    manifest = Path(metadata["inputs"]["manifest"])
    sequence_manifest = Path(metadata["inputs"]["sequence_manifest"])
    manifest_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
    lengths = {r["read_id"]: r for r in table(manifest)}
    sequences = {
        r["read_id"]: r
        for r in table(sequence_manifest)
        if r["split"] in ("train", "validation")
    }
    eligible = []
    for read_id, sequence in sequences.items():
        source = lengths[read_id]
        if (
            sequence["split"] != source["split"]
            or sequence["source_manifest_sha256"] != manifest_hash
        ):
            raise ValueError("sequence split/source mismatch")
        eligible.append(source)
    selected = select_train(eligible, args.per_group, args.seed) + [
        r for r in eligible if r["split"] == "validation"
    ]
    chosen = {r["read_id"]: r for r in selected}
    if len(chosen) != len(selected):
        raise ValueError("duplicate or cross-split read ID")
    cached_reads = {
        r["read_id"]: r
        for r in table(step2 / "read_metadata.tsv")
        if not r["failure_reason"]
    }
    cached = defaultdict(list)
    for row in table(step2 / "window_metrics.tsv"):
        read_id = row["read_id"]
        if read_id in chosen and read_id in cached_reads:
            if chosen[read_id]["split"] != "validation" or row["split"] != "validation":
                raise ValueError("cached validation split mismatch")
            cached[read_id].append(row)
    step2_plan = json.loads((step2 / "plan.json").read_text())
    dataset = json.loads((manifest.parent / "summary.json").read_text())
    bam_path, reference = (Path(p).resolve() for p in dataset["inputs"][1:3])
    if any(
        not p.is_relative_to(data) or not p.is_file() for p in (bam_path, reference)
    ):
        raise ValueError("source BAM/reference must exist inside data root")
    ref_hash = hashlib.sha256(reference.read_bytes()).hexdigest()
    if (
        step2_plan["manifest_sha256"] != manifest_hash
        or step2_plan["reference_sha256"] != ref_hash
    ):
        raise ValueError("cached provenance mismatch")
    if any(r["reference_sha256"] != ref_hash for r in sequences.values()):
        raise ValueError("sequence reference checksum mismatch")
    heads = load_heads(reference)
    windows = reference_windows(heads, [])
    needed = set(chosen) - set(cached)
    plan = {
        "schema": "small-timing-feature-ablation-v1",
        "seed": args.seed,
        "per_group_train": args.per_group,
        "split_counts": dict(Counter(r["split"] for r in selected)),
        "train_nominal_counts": dict(
            Counter(r["nominal_length_nt"] for r in selected if r["split"] == "train")
        ),
        "cached_validation_reads": len(cached),
        "new_reads_for_features": len(needed),
        "manifest_sha256": manifest_hash,
        "sequence_manifest_sha256": hashlib.sha256(
            sequence_manifest.read_bytes()
        ).hexdigest(),
        "reference_sha256": ref_hash,
        "bam": str(bam_path),
        "bam_bytes": bam_path.stat().st_size,
        "label_policy": "unchanged_construct_nominal_weak_supervision",
        "test_used": False,
        "scan_bam": args.scan_bam,
    }
    output.mkdir(parents=True)
    (output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    if not args.scan_bam:
        print(json.dumps(plan))
        return
    counts, supplementary, failures = Counter(), Counter(), {}
    new_windows = {}
    before, started = bam_path.stat(), time.monotonic()
    with (
        pysam.AlignmentFile(str(bam_path), "rb") as bam,
        tqdm(
            total=before.st_size,
            desc="Small feature experiment",
            unit="B",
            unit_scale=True,
        ) as progress,
    ):
        scanned = 0
        for scanned, record in enumerate(bam.fetch(until_eof=True), start=1):
            read_id = record.query_name.split(":", 1)[0]
            if read_id in needed:
                if record.is_supplementary:
                    supplementary[read_id] += 1
                elif not record.is_secondary:
                    counts[read_id] += 1
                    if counts[read_id] == 1:
                        source, sequence = chosen[read_id], sequences[read_id]
                        try:
                            if (
                                record.is_unmapped
                                or record.reference_name != source["reference_name"]
                            ):
                                raise ValueError("primary_reference_mismatch")
                            if record.mapping_quality < 20:
                                raise ValueError("mapping_quality_below_20")
                            if record.is_reverse != (
                                source["orientation"] == "reverse"
                            ):
                                raise ValueError("orientation_mismatch")
                            positions = move_positions(record)
                            mapping = aligned_head_map(
                                record, heads[source["reference_name"]]
                            )
                            read_windows = []
                            for window in windows[source["reference_name"]]:
                                row = {
                                    "read_id": read_id,
                                    "split": source["split"],
                                    "window_id": window["window_id"],
                                    "status": "ok",
                                    "failure_reason": "",
                                    "samples_per_base": "",
                                }
                                try:
                                    values = window_metrics(
                                        mapping,
                                        positions,
                                        record.is_reverse,
                                        window["start"],
                                        window["end"],
                                    )
                                    row["samples_per_base"] = values["samples_per_base"]
                                except ValueError as error:
                                    row.update(
                                        status="unusable", failure_reason=str(error)
                                    )
                                read_windows.append(row)
                            # Verify original timing using production-equivalent moves.
                            existing = window_metrics(
                                mapping,
                                positions,
                                record.is_reverse,
                                int(sequence["reference_start_base"]),
                                int(sequence["reference_end_base"]),
                            )
                            if (
                                existing["raw_start_sample"],
                                existing["raw_end_sample"],
                            ) != (
                                int(sequence["chunk_start_sample"]),
                                int(sequence["chunk_end_sample"]),
                            ):
                                raise ValueError("existing_head_coordinates_disagree")
                            new_windows[read_id] = read_windows
                        except (ValueError, TypeError, IndexError) as error:
                            failures[read_id] = str(error)
            if scanned % 10000 == 0:
                progress.update(
                    max(0, min(bam.tell() >> 16, before.st_size) - progress.n)
                )
                progress.set_postfix(found=len(counts), refresh=False)
        progress.update(before.st_size - progress.n)
    after = bam_path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("source BAM changed during read-only scan")
    features, exported_windows = [], []
    for source in selected:
        read_id = source["read_id"]
        sequence = sequences[read_id]
        if read_id in cached:
            read_windows = cached[read_id]
            reason, origin = "", "step2_validation_cache"
            supplements = int(cached_reads[read_id]["supplementary_count"])
        else:
            reason = failures.get(read_id, "")
            if counts[read_id] != 1:
                reason = "missing_or_multiple_primary_alignments"
            read_windows = new_windows.get(read_id, []) if not reason else []
            exported_windows.extend(read_windows)
            origin, supplements = "authorized_step3_scan", supplementary[read_id]
        start, end = (
            int(sequence["chunk_start_sample"]),
            int(sequence["chunk_end_sample"]),
        )
        bases = len(sequence["sequence_target"])
        features.append(
            {
                "read_id": read_id,
                "split": source["split"],
                "nominal_length_nt": float(source["nominal_length_nt"]),
                "reference_name_audit_only": source["reference_name"],
                "candidate_samples": int(source["chunk_end_sample"])
                - int(source["chunk_start_sample"]),
                "adaptive_head_samples_per_base": (end - start) / bases,
                **aggregate_windows(read_windows, 32),
                **aggregate_windows(read_windows, 96),
                "supplementary_count_audit_only": supplements,
                "feature_origin": origin,
                "new_window_failure_reason": reason,
            }
        )
    save_table(output / "features.tsv", features)
    save_table(output / "new_window_metrics.tsv", exported_windows)
    summary = {
        "records_scanned": scanned,
        "elapsed_seconds": time.monotonic() - started,
        "new_reads_found": len(counts),
        "new_reads_expected": len(needed),
        "feature_rows": len(features),
        "cached_reads": len(cached),
        "read_failures": dict(
            Counter(
                r["new_window_failure_reason"]
                for r in features
                if r["new_window_failure_reason"]
            )
        ),
        "source_before": {"bytes": before.st_size, "mtime_ns": before.st_mtime_ns},
        "source_after": {"bytes": after.st_size, "mtime_ns": after.st_mtime_ns},
    }
    (output / "scan_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()

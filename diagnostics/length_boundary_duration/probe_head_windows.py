"""Extract validation-only head timing evidence in one authorized BAM pass."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OFFSETS = (32, 160, 288, 416)
WINDOW_BASES = 96
CONTEXT_TRIM = 4


def table(path: Path) -> list[dict]:
    """Read existing bounded metadata only."""
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def save_table(path: Path, rows: list[dict]) -> None:
    """Create a new diagnostic table without overwriting prior evidence."""
    if not rows:
        raise ValueError("empty diagnostic table")
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def shared_motifs(heads: dict[str, str], minimum: int = 16) -> list[dict]:
    """Find maximal unique shared strings, based only on the reference sequences.

    Pairwise overlapping matches are reduced greedily by decreasing length;
    ties use reference positions. At most four nonoverlapping matches per pair
    are kept. This selection never uses observed timing or model predictions.
    """
    found = {}
    for first, second in itertools.combinations(sorted(heads), 2):
        left, right = heads[first], heads[second]
        matches = []
        for start in range(len(left) - minimum + 1):
            seed = left[start : start + minimum]
            other = right.find(seed)
            if (
                other < 0
                or left.find(seed) != left.rfind(seed)
                or other != right.rfind(seed)
            ):
                continue
            if start and other and left[start - 1] == right[other - 1]:
                continue
            size = minimum
            while (
                start + size < len(left)
                and other + size < len(right)
                and left[start + size] == right[other + size]
            ):
                size += 1
            matches.append((size, start, other))
        chosen = []
        for size, start, other in sorted(matches, key=lambda x: (-x[0], x[1:])):
            if any(
                max(start, a) < min(start + size, a + n)
                or max(other, b) < min(other + size, b + n)
                for n, a, b in chosen
            ):
                continue
            chosen.append((size, start, other))
            motif = left[start : start + size]
            found[motif] = {
                "sequence": motif,
                "full_bases": size,
                "core_bases": size - 2 * CONTEXT_TRIM,
                "positions": {
                    name: sequence.find(motif)
                    for name, sequence in heads.items()
                    if sequence.find(motif) >= 0
                    and sequence.find(motif) == sequence.rfind(motif)
                },
            }
            if len(chosen) == 4:
                break
    return [
        {"window_id": f"shared_{index:02d}", **found[motif]}
        for index, motif in enumerate(sorted(found, key=lambda m: (-len(m), m)))
    ]


def reference_windows(heads: dict[str, str], motifs: list[dict]) -> dict[str, list]:
    """Fix nonoverlapping interior windows and matched motif cores in advance."""
    result = {}
    for name, sequence in heads.items():
        windows = [
            {
                "window_id": f"fixed96_offset{offset}",
                "kind": "fixed_interior",
                "start": len(sequence) - offset - WINDOW_BASES,
                "end": len(sequence) - offset,
                "edge_context": False,
            }
            for offset in OFFSETS
        ]
        if any(w["start"] < 32 for w in windows):
            raise ValueError("reference too short for prespecified interior windows")
        # Prespecified nested cores improve exact-match coverage, not independent
        # replicates of their surrounding 96-base window.
        windows += [
            {
                "window_id": f"fixed32_offset{offset + 32}",
                "kind": "fixed_interior_core",
                "start": len(sequence) - offset - 64,
                "end": len(sequence) - offset - 32,
                "edge_context": False,
            }
            for offset in OFFSETS
        ]
        for motif in motifs:
            if name not in motif["positions"]:
                continue
            start = motif["positions"][name]
            end = start + motif["full_bases"]
            windows.append(
                {
                    "window_id": motif["window_id"],
                    "kind": "shared_motif_core",
                    "start": start + CONTEXT_TRIM,
                    "end": end - CONTEXT_TRIM,
                    "edge_context": start < 32 or end > len(sequence) - 32,
                }
            )
        result[name] = windows
    return result


def move_positions(record) -> np.ndarray:
    """Validate using production code, then expand acquisition-order moves once."""
    from holypoly.datasets.prepare import move_bounds

    move_bounds(record, 0, 0)
    moves = np.asarray(record.get_tag("mv"), dtype=np.int64)
    trim, samples = int(record.get_tag("ts")), int(record.get_tag("ns"))
    positions = np.repeat(trim + np.arange(len(moves) - 1) * moves[0], moves[1:])
    return np.r_[positions, min(samples, trim + (len(moves) - 1) * moves[0])].astype(
        np.int32
    )


def aligned_head_map(record, head: str) -> np.ndarray:
    """Return int32 [reference bases, 3]: query index, quality, exact-match flag.

    Unaligned/deleted positions retain -1. Reference and query coordinates are
    0-based in BAM SEQ orientation; raw moves remain in acquisition orientation.
    """
    result = np.full((len(head), 3), -1, dtype=np.int32)
    sequence, qualities = record.query_sequence, record.query_qualities
    if sequence is None or qualities is None:
        raise ValueError("missing sequence or qualities")
    for query, reference in record.get_aligned_pairs():
        if reference is not None and 0 <= reference < len(head) and query is not None:
            result[reference] = (
                query,
                int(qualities[query]),
                int(sequence[query] == head[reference]),
            )
    return result


def window_metrics(
    mapping: np.ndarray,
    positions: np.ndarray,
    reverse: bool,
    start: int,
    end: int,
    minimum_quality: int = 15,
) -> dict:
    """Measure a prespecified exact window; never search a replacement on failure.

    Dwell values are provisional move allocations, not independent local speeds.
    Consecutive bases emitted at one move can have zero allocated dwell.
    """
    block = mapping[start:end]
    if not 0 <= start < end <= len(mapping):
        raise ValueError("invalid reference window")
    if np.any(block[:, 0] < 0):
        raise ValueError("not_fully_aligned")
    if np.any(block[:, 2] != 1):
        raise ValueError("sequence_mismatch")
    if np.any(np.diff(block[:, 0]) != 1):
        raise ValueError("query_insertion")
    if np.any(block[:, 1] < minimum_quality):
        raise ValueError("base_quality_below_15")
    query_start, query_end = int(block[0, 0]), int(block[-1, 0]) + 1
    size = len(positions) - 1
    low, high = (
        (size - query_end, size - query_start) if reverse else (query_start, query_end)
    )
    if not 0 <= low < high <= size:
        raise ValueError("query_outside_moves")
    if (low > 0 and positions[low] == positions[low - 1]) or (
        positions[high - 1] == positions[high]
    ):
        raise ValueError("window_edge_shares_move_block")
    dwell = np.diff(positions[low : high + 1]).astype(float)
    duration = float(dwell.sum())
    if duration <= 0:
        raise ValueError("nonpositive_duration")
    return {
        "raw_start_sample": int(positions[low]),
        "raw_end_sample": int(positions[high]),
        "samples_per_base": duration / len(dwell),
        "median_base_dwell_samples": float(np.median(dwell)),
        "maximum_base_dwell_fraction": float(dwell.max() / duration),
        "top5_base_dwell_fraction": float(np.sort(dwell)[-5:].sum() / duration),
        "zero_allocated_dwell_bases": int(np.sum(dwell == 0)),
    }


def main() -> None:
    """Scan once after explicit authorization and export reusable timing arrays."""
    import pysam
    from tqdm import tqdm

    from holypoly.datasets.length_groups import parse_nominal_length_nt
    from holypoly.datasets.prepare import load_heads

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--scan-bam", action="store_true")
    args = parser.parse_args()
    inputs, output, data = (
        p.resolve() for p in (args.input_dir, args.output_dir, args.data_root)
    )
    if not all(p.is_relative_to(ROOT / "outputs") for p in (inputs, output)):
        raise ValueError("all diagnostic input/output directories must be local")
    if output.exists() or output.is_relative_to(data):
        raise ValueError("require a new diagnostic directory outside raw data")
    metadata = json.loads((inputs / "metadata_summary.json").read_text())
    manifest = Path(metadata["inputs"]["manifest"])
    sequence_manifest = Path(metadata["inputs"]["sequence_manifest"])
    dataset = json.loads((manifest.parent / "summary.json").read_text())
    bam_path, reference_path = (Path(p).resolve() for p in dataset["inputs"][1:3])
    if any(
        not p.is_relative_to(data) or not p.is_file()
        for p in (bam_path, reference_path)
    ):
        raise ValueError("BAM/reference must exist inside provided raw data root")
    heads = {
        name: sequence
        for name, sequence in load_heads(reference_path).items()
        if parse_nominal_length_nt(name) in (60, 80, 150)
    }
    manifest_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
    reference_hash = hashlib.sha256(reference_path.read_bytes()).hexdigest()
    lengths = {r["read_id"]: r for r in table(manifest)}
    sequences = {}
    for row in table(sequence_manifest):
        if row["split"] != "validation" or row["reference_name"] not in heads:
            continue
        source = lengths[row["read_id"]]
        if (
            source["split"] != "validation"
            or source["reference_name"] != row["reference_name"]
            or row["source_manifest_sha256"] != manifest_hash
            or row["reference_sha256"] != reference_hash
            or row["read_id"] in sequences
        ):
            raise ValueError("invalid validation provenance or duplicate ID")
        sequences[row["read_id"]] = row
    if not 1 <= len(sequences) <= 1500:
        raise ValueError("expected bounded validation-only cohort, maximum 1500")
    motifs = shared_motifs(heads)
    windows = reference_windows(heads, motifs)
    plan = {
        "selected_reads": len(sequences),
        "selected_reference_counts": dict(
            Counter(r["reference_name"] for r in sequences.values())
        ),
        "split": "validation",
        "bam": str(bam_path),
        "bam_bytes": bam_path.stat().st_size,
        "reference_sha256": reference_hash,
        "manifest_sha256": manifest_hash,
        "minimum_base_quality": 15,
        "minimum_mapping_quality": 20,
        "fixed_window_bases": WINDOW_BASES,
        "fixed_window_offsets_from_head_end": OFFSETS,
        "nested_core_bases": 32,
        "motif_context_trim_bases": CONTEXT_TRIM,
        "motif_selection": "reference-only maximal unique matches >=16 bases",
        "motifs": motifs,
        "windows": windows,
        "uses_train_or_test": False,
        "label_policy": "unchanged_construct_nominal_weak_supervision",
        "scan_bam": args.scan_bam,
    }
    output.mkdir(parents=True)
    (output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    if not args.scan_bam:
        print(json.dumps({"output": str(output), "selected_reads": len(sequences)}))
        return
    arrays, results, counts, errors = {}, {}, Counter(), {}
    supplementary = Counter()
    before, started = bam_path.stat(), time.monotonic()
    with (
        pysam.AlignmentFile(str(bam_path), "rb") as bam,
        tqdm(
            total=before.st_size,
            desc="Validation head windows",
            unit="B",
            unit_scale=True,
        ) as progress,
    ):
        scanned = 0
        for scanned, record in enumerate(bam.fetch(until_eof=True), start=1):
            read_id = record.query_name.split(":", 1)[0]
            if read_id in sequences:
                if record.is_supplementary:
                    supplementary[read_id] += 1
                elif not record.is_secondary:
                    counts[read_id] += 1
                    if counts[read_id] == 1:
                        source = lengths[read_id]
                        sequence_row = sequences[read_id]
                        try:
                            name = source["reference_name"]
                            if record.is_unmapped or record.reference_name != name:
                                raise ValueError("primary_reference_mismatch")
                            if record.mapping_quality < 20:
                                raise ValueError("mapping_quality_below_20")
                            if record.is_reverse != (
                                source["orientation"] == "reverse"
                            ):
                                raise ValueError("orientation_mismatch")
                            positions = move_positions(record)
                            mapping = aligned_head_map(record, heads[name])
                            arrays[read_id + "_map"] = mapping
                            arrays[read_id + "_moves"] = positions
                            specified = [
                                *windows[name],
                                {
                                    "window_id": "existing_adaptive96",
                                    "kind": "existing_sequence_window",
                                    "start": int(sequence_row["reference_start_base"]),
                                    "end": int(sequence_row["reference_end_base"]),
                                    "edge_context": False,
                                },
                            ]
                            read_results = []
                            for window in specified:
                                row = {
                                    "read_id": read_id,
                                    "nominal_length_nt": float(
                                        source["nominal_length_nt"]
                                    ),
                                    "reference_name": name,
                                    "split": "validation",
                                    "window_id": window["window_id"],
                                    "kind": window["kind"],
                                    "reference_start_base": window["start"],
                                    "reference_end_base": window["end"],
                                    "bases": window["end"] - window["start"],
                                    "edge_context": window["edge_context"],
                                    "status": "ok",
                                    "failure_reason": "",
                                    **dict.fromkeys(
                                        (
                                            "raw_start_sample",
                                            "raw_end_sample",
                                            "samples_per_base",
                                            "median_base_dwell_samples",
                                            "maximum_base_dwell_fraction",
                                            "top5_base_dwell_fraction",
                                            "zero_allocated_dwell_bases",
                                        ),
                                        "",
                                    ),
                                }
                                try:
                                    row.update(
                                        window_metrics(
                                            mapping,
                                            positions,
                                            record.is_reverse,
                                            window["start"],
                                            window["end"],
                                        )
                                    )
                                    if window[
                                        "window_id"
                                    ] == "existing_adaptive96" and (
                                        row["raw_start_sample"]
                                        != int(sequence_row["chunk_start_sample"])
                                        or row["raw_end_sample"]
                                        != int(sequence_row["chunk_end_sample"])
                                    ):
                                        raise ValueError(
                                            "existing_window_coordinates_disagree"
                                        )
                                except ValueError as error:
                                    row.update(
                                        status="unusable", failure_reason=str(error)
                                    )
                                read_results.append(row)
                            results[read_id] = read_results
                        except (ValueError, TypeError, IndexError) as error:
                            errors[read_id] = str(error)
            if scanned % 10000 == 0:
                offset = min(bam.tell() >> 16, before.st_size)
                progress.update(max(0, offset - progress.n))
                progress.set_postfix(found=len(counts), refresh=False)
        progress.update(before.st_size - progress.n)
    after = bam_path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("source BAM changed during authorized read-only scan")
    rows, read_rows = [], []
    for read_id, sequence in sequences.items():
        source = lengths[read_id]
        reason = errors.get(read_id, "")
        if counts[read_id] != 1:
            reason = "missing_or_multiple_primary_alignments"
        if not reason:
            rows.extend(results[read_id])
        read_rows.append(
            {
                "read_id": read_id,
                "split": "validation",
                "nominal_length_nt": float(source["nominal_length_nt"]),
                "reference_name": sequence["reference_name"],
                "orientation": source["orientation"],
                "candidate_samples": int(source["chunk_end_sample"])
                - int(source["chunk_start_sample"]),
                "primary_count": counts[read_id],
                "supplementary_count": supplementary[read_id],
                "failure_reason": reason,
            }
        )
    np.savez_compressed(output / "head_base_coordinates.npz", **arrays)
    save_table(output / "window_metrics.tsv", rows)
    save_table(output / "read_metadata.tsv", read_rows)
    summary = {
        "records_scanned": scanned,
        "selected_reads_found": len(counts),
        "usable_reads": sum(not row["failure_reason"] for row in read_rows),
        "read_failures": dict(
            Counter(r["failure_reason"] for r in read_rows if r["failure_reason"])
        ),
        "elapsed_seconds": time.monotonic() - started,
        "source_before": {"bytes": before.st_size, "mtime_ns": before.st_mtime_ns},
        "source_after": {"bytes": after.st_size, "mtime_ns": after.st_mtime_ns},
        "array_columns": ["query_index", "base_quality", "exact_reference_match"],
        "array_coordinate_units": "0-based bases; moves are absolute raw samples",
        "array_limitations": (
            "Provisional basecaller moves, not physical per-base event truth."
        ),
    }
    (output / "scan_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"output": str(output), **summary}))


if __name__ == "__main__":
    main()

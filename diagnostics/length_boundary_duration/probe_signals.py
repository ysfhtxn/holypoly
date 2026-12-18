"""Read only explicitly selected POD5 UUIDs; export compressed display profiles."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pod5

ROOT = Path(__file__).resolve().parent


def profile(signal: np.ndarray, start: int, end: int, bins: int = 600) -> dict:
    """Bin calibrated pA in raw acquisition coordinates, keeping extrema visible."""
    edges = np.unique(np.linspace(start, end, min(bins, end - start) + 1).astype(int))
    spans = [
        (int(left), int(right))
        for left, right in zip(edges[:-1], edges[1:], strict=True)
    ]
    return {
        "sample": [(left + right - 1) / 2 for left, right in spans],
        "mean_pa": [float(signal[left:right].mean()) for left, right in spans],
        "min_pa": [float(signal[left:right].min()) for left, right in spans],
        "max_pa": [float(signal[left:right].max()) for left, right in spans],
    }


def main() -> None:
    """Inspect a bounded read list without copying POD5 or running any model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    output, data = args.output_dir.resolve(), args.data_root.resolve()
    if not output.is_relative_to(ROOT / "outputs") or output.is_relative_to(data):
        raise ValueError("unsafe diagnostic output path")
    with (output / "signal_selection.tsv").open(newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    if not 1 <= len(rows) <= 60 or len({r["read_id"] for r in rows}) != len(rows):
        raise ValueError("require 1..60 unique explicitly selected reads")
    if (output / "signal_profiles.json").exists():
        raise FileExistsError("signal profiles already exist")
    grouped = defaultdict(dict)
    for row in rows:
        path = Path(row["pod5_path"]).resolve()
        if not path.is_relative_to(data) or not path.is_file():
            raise ValueError("POD5 missing or outside data root")
        grouped[path][row["read_id"]] = row
    profiles, summaries, files = [], [], []
    for path, selected in grouped.items():
        before = path.stat()
        seen = set()
        with pod5.Reader(path) as reader:
            for read in reader.reads(selection=list(selected), missing_ok=False):
                row = selected[str(read.read_id)]
                seen.add(str(read.read_id))
                raw = read.signal
                if len(raw) != int(row["raw_signal_length"]):
                    raise ValueError("POD5/manifest signal length mismatch")
                # One read in memory at a time; ADC -> calibrated current in pA.
                signal = (
                    raw.astype(np.float32) + read.calibration.offset
                ) * read.calibration.scale
                if not np.isfinite(signal).all():
                    raise ValueError("nonfinite calibrated signal")
                start, end = (
                    int(row["chunk_start_sample"]),
                    int(row["chunk_end_sample"]),
                )
                if not 0 <= start < end <= len(raw):
                    raise ValueError("invalid candidate interval")
                candidate = signal[start:end]
                block_size = 64
                block_stds = [
                    float(candidate[index : index + block_size].std())
                    for index in range(0, len(candidate) - block_size + 1, block_size)
                ]
                summary = {
                    "read_id": row["read_id"],
                    "nominal_length_nt": float(row["nominal_length_nt"]),
                    "split": row["split"],
                    "selection": row["selection"],
                    "duration_rank": int(row["duration_rank"]),
                    "candidate_samples": len(candidate),
                    "sample_rate_hz": float(read.run_info.sample_rate),
                    "candidate_mean_pa": float(candidate.mean()),
                    "candidate_std_pa": float(candidate.std()),
                    "median_64sample_std_pa": float(np.median(block_stds))
                    if block_stds
                    else None,
                    "first_256_std_pa": float(candidate[:256].std()),
                    "last_256_std_pa": float(candidate[-256:].std()),
                    "head_samples_per_nt": float(row["head_samples_per_nt"]),
                    "duration_proxy_nt": float(row["duration_proxy_nt"]),
                }
                summaries.append(summary)
                profiles.append(
                    {
                        **summary,
                        "orientation": row["orientation"],
                        "chunk_start_sample": start,
                        "chunk_end_sample": end,
                        "head_boundary_sample": int(row["head_boundary_sample"]),
                        "head_start_sample": int(row["head_start_sample"]),
                        "head_end_sample": int(row["head_end_sample"]),
                        "full": profile(signal, 0, len(signal)),
                        "candidate_context": profile(
                            signal, max(0, start - 600), min(len(signal), end + 600)
                        ),
                    }
                )
        if seen != set(selected):
            raise ValueError("missing selected POD5 read")
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError("source POD5 changed during probe")
        files.append(
            {
                "path": str(path),
                "size": before.st_size,
                "mtime_ns": before.st_mtime_ns,
                "selected_reads": len(selected),
            }
        )
    profiles.sort(key=lambda row: (row["nominal_length_nt"], row["duration_rank"]))
    (output / "signal_profiles.json").write_text(
        json.dumps(profiles, allow_nan=False) + "\n"
    )
    (output / "source_pod5_metadata.json").write_text(
        json.dumps(files, indent=2) + "\n"
    )
    with (output / "signal_probe_summary.tsv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(summaries)
    print(
        json.dumps(
            {
                "selected_signals_read": len(summaries),
                "pod5_files": len(files),
                "gpu_used": False,
                "raw_pod5_copied": False,
            }
        )
    )


if __name__ == "__main__":
    main()

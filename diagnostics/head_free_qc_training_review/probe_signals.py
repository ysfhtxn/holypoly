"""Read <=60 selected POD5 reads, without BAM scans, inference, or signal copies."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pod5
from audit import ROOT, number, save_json, table, unique, write_table


def profile(signal: np.ndarray, start: int, end: int, bins: int = 700) -> dict:
    """Store display envelopes only; x coordinates remain original sample indices."""
    edges = np.unique(np.linspace(start, end, min(bins, end - start) + 1, dtype=int))
    pairs = list(zip(edges[:-1], edges[1:], strict=True))
    return {
        "sample": [(a + b - 1) / 2 for a, b in pairs],
        "min_pa": [float(signal[a:b].min()) for a, b in pairs],
        "max_pa": [float(signal[a:b].max()) for a, b in pairs],
        "median_pa": [float(np.median(signal[a:b])) for a, b in pairs],
    }


def interval_stats(values: np.ndarray, fs: float) -> dict:
    """Describe original pA samples; robust 5-ms windows are audit statistics only."""
    if len(values) == 0:
        return {"samples": 0}
    width = max(12, round(0.005 * fs))
    medians, scales = [], []
    for start in range(0, len(values) - width + 1, width):
        window = values[start : start + width]
        median = np.median(window)
        medians.append(median)
        scales.append(1.4826 * np.median(abs(window - median)))
    edge = max(1, len(values) // 5)
    return {
        "samples": len(values),
        "duration_ms": len(values) * 1000 / fs,
        "median_pa": float(np.median(values)),
        "robust_sd_pa": float(1.4826 * np.median(abs(values - np.median(values)))),
        "median_5ms_mad_pa": float(np.median(scales)) if scales else None,
        "window_median_q90_q10_pa": float(
            np.percentile(medians, 90) - np.percentile(medians, 10)
        )
        if medians
        else None,
        "end_to_end_shift_pa": float(
            np.median(values[-edge:]) - np.median(values[:edge])
        ),
    }


def main() -> None:
    """Decode bounded selected UUIDs only, recording missing reads and failures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    output, data = args.output_dir.resolve(), args.data_root.resolve()
    if not output.is_relative_to(ROOT / "outputs") or output.is_relative_to(data):
        raise ValueError("unsafe diagnostic output path")
    selected = unique(table(output / "metadata/signal_selection.tsv"))
    if not 1 <= len(selected) <= 60:
        raise ValueError("require 1..60 explicitly selected unique reads")
    signal_dir = output / "signals"
    if (signal_dir / "summary.json").exists() or (
        signal_dir / "profiles.json"
    ).exists():
        raise FileExistsError(
            "signal diagnostics already exist; use a new output directory"
        )
    grouped = defaultdict(dict)
    for read_id, row in selected.items():
        path = Path(row["pod5_path"]).resolve()
        if not path.is_relative_to(data) or not path.is_file():
            raise ValueError("selected POD5 missing or outside data root")
        grouped[path][read_id] = row
    results, profiles, source_checks = [], [], []
    for path, group in sorted(grouped.items()):
        before = path.stat()
        seen = set()
        with pod5.Reader(path) as reader:
            for read in reader.reads(selection=list(group), missing_ok=True):
                read_id = str(read.read_id)
                row = group[read_id]
                seen.add(read_id)
                entry = {
                    "audit_id": row["audit_id"],
                    "read_id": read_id,
                    "split": row["split"],
                    "nominal_length_nt": row["nominal_length_nt"],
                    "selection": row["selection"],
                    "status": "ok",
                    "failure_reason": "",
                }
                try:
                    raw = read.signal
                    if len(raw) != int(row["raw_signal_length"]):
                        raise ValueError("POD5/manifest signal length mismatch")
                    signal = (
                        raw.astype(np.float64) + read.calibration.offset
                    ) * read.calibration.scale
                    fs = float(read.run_info.sample_rate)
                    if not np.isfinite(signal).all() or not np.isfinite(fs) or fs <= 0:
                        raise ValueError("nonfinite current or invalid sample rate")
                    recorded_fs = number(row.get("sample_rate_hz"))
                    if recorded_fs is not None and recorded_fs != fs:
                        raise ValueError("POD5/builder sample rate mismatch")
                    start, end, ps, pe = (
                        int(row[k])
                        for k in (
                            "chunk_start_sample",
                            "chunk_end_sample",
                            "platform_qc_candidate_start_sample",
                            "platform_qc_candidate_end_sample",
                        )
                    )
                    if not 0 <= start <= ps < pe <= end <= len(raw):
                        raise ValueError("invalid nested input/platform intervals")
                    entry.update(sample_rate_hz=fs)
                    for prefix, values in (
                        ("input", signal[start:end]),
                        ("platform", signal[ps:pe]),
                        (
                            "pre_platform",
                            signal[max(0, ps - round(0.02 * fs)) : ps],
                        ),
                    ):
                        entry.update(
                            {
                                f"{prefix}_{key}": value
                                for key, value in interval_stats(values, fs).items()
                            }
                        )
                    profiles.append(
                        {
                            "audit_id": row["audit_id"],
                            "read_id": read_id,
                            "sample_rate_hz": fs,
                            "full": profile(signal, 0, len(signal)),
                            "context": profile(
                                signal,
                                max(0, start - round(0.03 * fs)),
                                min(len(signal), end + round(0.03 * fs)),
                                bins=2000,
                            ),
                        }
                    )
                except (ValueError, IndexError, KeyError) as error:
                    entry.update(status="failure", failure_reason=str(error))
                results.append(entry)
                print(
                    f"{row['audit_id']} {entry['status']} "
                    f"({len(results)}/{len(selected)})",
                    flush=True,
                )
        for read_id in sorted(set(group) - seen):
            row = group[read_id]
            results.append(
                {
                    "audit_id": row["audit_id"],
                    "read_id": read_id,
                    "status": "failure",
                    "failure_reason": "selected_read_missing_in_pod5",
                }
            )
        after = path.stat()
        unchanged = (before.st_size, before.st_mtime_ns) == (
            after.st_size,
            after.st_mtime_ns,
        )
        source_checks.append(
            {
                "path": str(path),
                "bytes": before.st_size,
                "mtime_ns": before.st_mtime_ns,
                "unchanged": unchanged,
                "selected_reads": len(group),
            }
        )
        if not unchanged:
            raise ValueError("source POD5 changed during read-only audit")
    results.sort(key=lambda r: r["audit_id"])
    write_table(signal_dir / "measurements.tsv", results)
    save_json(signal_dir / "profiles.json", profiles)
    save_json(
        signal_dir / "summary.json",
        {
            "reads": len(results),
            "ok": sum(r["status"] == "ok" for r in results),
            "failures": [r for r in results if r["status"] != "ok"],
            "source_checks": source_checks,
            "gpu_used": False,
            "model_loaded": False,
            "raw_signals_saved": False,
        },
    )

    print(
        json.dumps(
            {
                "signals": len(results),
                "failures": sum(r["status"] != "ok" for r in results),
            }
        )
    )


if __name__ == "__main__":
    main()

"""Temporary, read-only boundary/duration audit; no model or POD5 loading."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def read_table(path: Path) -> list[dict[str, str]]:
    """Read a small manifest or prediction TSV, preserving read-level fields."""
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def write_table(path: Path, rows: list[dict]) -> None:
    """Write an explicit audit table, never modifying an input table."""
    if not rows:
        raise ValueError(f"empty output: {path.name}")
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def unique_rows(rows: list[dict], label: str) -> dict[str, dict]:
    """Reject duplicated IDs instead of silently overwriting across splits."""
    result = {row["read_id"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"duplicate read IDs: {label}")
    return result


def interval_fields(row: dict) -> dict:
    """Check raw half-open intervals; overlong input is invalid, not clipped."""
    start, end, raw, limit, boundary = (
        int(row[name])
        for name in (
            "chunk_start_sample",
            "chunk_end_sample",
            "raw_signal_length",
            "model_input_samples",
            "head_boundary_sample",
        )
    )
    candidate_start = int(row["candidate_start_sample"])
    candidate_end = int(row["candidate_end_sample"])
    if row["orientation"] not in {"forward", "reverse"}:
        raise ValueError("unknown orientation")
    expected = (boundary, raw) if row["orientation"] == "forward" else (0, boundary)
    return {
        "candidate_samples": end - start,
        "padding_samples": limit - (end - start),
        "input_limit_samples": limit,
        "invalid_interval": not 0 <= start < end <= raw,
        "exceeds_input_limit": end - start > limit,
        "candidate_chunk_disagreement": (start, end)
        != (candidate_start, candidate_end),
        "raw_edge_disagreement": (start, end) != expected,
        "near_input_limit": end - start >= 0.9 * limit,
    }


def quantiles(values: list[float]) -> dict:
    """Summarize finite values without assigning a meaning to missing labels."""
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if not len(array):
        return {"n": 0}
    return {
        "n": len(array),
        "mean": float(array.mean()),
        **dict(
            zip(
                ("p05", "p25", "median", "p75", "p95"),
                map(float, np.percentile(array, [5, 25, 50, 75, 95])),
                strict=True,
            )
        ),
    }


def fit_baseline(rows: list[dict], feature: str) -> dict:
    """Fit one affine duration baseline on train only; report held-out agreement."""
    eligible = [r for r in rows if r.get(feature) is not None]
    train = [r for r in eligible if r["split"] == "train"]
    if len(train) < 2:
        raise ValueError("not enough training rows for duration baseline")
    x = np.asarray([r[feature] for r in train], dtype=float)
    y = np.asarray([r["nominal_length_nt"] for r in train], dtype=float)
    # Centering avoids poor conditioning when feature units are raw samples.
    variance = float(np.mean((x - x.mean()) ** 2))
    slope = (
        float(np.mean((x - x.mean()) * (y - y.mean())) / variance) if variance else 0.0
    )
    intercept = float(y.mean() - slope * x.mean())
    result = {
        "feature": feature,
        "train_rows": len(train),
        "slope": slope,
        "intercept": intercept,
        "validation": {},
    }
    validation = [r for r in eligible if r["split"] == "validation"]
    for length in [None, *sorted({r["nominal_length_nt"] for r in validation})]:
        selected = [
            r for r in validation if length is None or r["nominal_length_nt"] == length
        ]
        prediction = np.maximum(
            0, slope * np.asarray([r[feature] for r in selected]) + intercept
        )
        target = np.asarray([r["nominal_length_nt"] for r in selected])
        error = prediction - target
        result["validation"]["all" if length is None else str(length)] = {
            "n": len(selected),
            "mae_nt": float(np.abs(error).mean()),
            "bias_nt": float(error.mean()),
            "within_10nt": float((np.abs(error) <= 10).mean()),
        }
    return result


def order_probability(low: list[float], high: list[float]) -> float:
    """Return P(high > low) + 0.5 P(tie), a descriptive group separation measure."""
    ordered = np.sort(np.asarray(low))
    high_array = np.asarray(high)
    left = np.searchsorted(ordered, high_array, side="left")
    right = np.searchsorted(ordered, high_array, side="right")
    return float(np.mean((left + right) / (2 * len(ordered))))


def select_examples(rows: list[dict], groups: list[int], per_group: int) -> list[dict]:
    """Select validation duration quantiles independently of test errors."""
    selected = []
    for length in groups:
        group = sorted(
            [
                r
                for r in rows
                if r["split"] == "validation"
                and r["nominal_length_nt"] == length
                and r.get("duration_proxy_nt") is not None
            ],
            key=lambda r: (r["duration_proxy_nt"], r["read_id"]),
        )
        if not group:
            raise ValueError(f"no validation sequence matches for {length}")
        indices = sorted(
            set(map(int, np.linspace(0, len(group) - 1, min(per_group, len(group)))))
        )
        for index in indices:
            selected.append(
                {
                    **group[index],
                    "selection": "validation_duration_quantile",
                    "duration_rank": index + 1,
                    "duration_group_size": len(group),
                }
            )
    return selected


def main() -> None:
    """Join small metadata inputs and produce reproducible local diagnostics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--sequence-manifest", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--per-group", type=int, default=10)
    args = parser.parse_args()
    work, data, output = (
        p.resolve() for p in (args.work_root, args.data_root, args.output_dir)
    )
    if not output.is_relative_to(ROOT / "outputs") or output.is_relative_to(data):
        raise ValueError("temporary outputs must be inside this diagnostic's outputs/")
    if args.per_group < 1 or args.per_group > 20:
        raise ValueError(
            "per-group must be 1..20; increase scope explicitly in code if needed"
        )
    paths = [
        (work / p).resolve()
        for p in (args.manifest, args.sequence_manifest, args.predictions)
    ]
    if any(not p.is_relative_to(work) or not p.is_file() for p in paths):
        raise ValueError("metadata inputs must exist inside work root")
    manifest_path, sequence_path, prediction_path = paths
    lengths = unique_rows(read_table(manifest_path), "length manifest")
    sequences = unique_rows(read_table(sequence_path), "sequence manifest")
    predictions = unique_rows(read_table(prediction_path), "prediction table")
    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    rows = []
    for read_id, source in lengths.items():
        pod5_path = Path(source["pod5_path"]).resolve()
        if not pod5_path.is_relative_to(data):
            raise ValueError("source POD5 path outside data root")
        row = {
            "read_id": read_id,
            "split": source["split"],
            "pod5_path": str(pod5_path),
            "orientation": source["orientation"],
            "nominal_length_nt": float(source["nominal_length_nt"]),
            "chunk_start_sample": int(source["chunk_start_sample"]),
            "chunk_end_sample": int(source["chunk_end_sample"]),
            "raw_signal_length": int(source["raw_signal_length"]),
            "head_boundary_sample": int(source["head_boundary_sample"]),
            "poly_is_complete": source["poly_is_complete"],
            **interval_fields(source),
            "head_samples_per_nt": None,
            "duration_proxy_nt": None,
            "head_start_sample": None,
            "head_end_sample": None,
            "regression_length_nt": None,
            "prediction_bias_nt": None,
        }
        sequence = sequences.get(read_id)
        if sequence is not None:
            if (
                sequence["split"] != source["split"]
                or sequence["source_manifest_sha256"] != manifest_hash
            ):
                raise ValueError("sequence split/provenance mismatch")
            if Path(sequence["pod5_path"]).resolve() != pod5_path:
                raise ValueError("sequence POD5 mismatch")
            start, end = (
                int(sequence["chunk_start_sample"]),
                int(sequence["chunk_end_sample"]),
            )
            bases = len(sequence["sequence_target"])
            if not (0 <= start < end <= row["raw_signal_length"] and bases > 0):
                raise ValueError("invalid head interval")
            if not (
                end <= row["chunk_start_sample"] or start >= row["chunk_end_sample"]
            ):
                raise ValueError("head overlaps candidate")
            speed = (end - start) / bases
            row.update(
                head_samples_per_nt=speed,
                duration_proxy_nt=row["candidate_samples"] / speed,
                head_start_sample=start,
                head_end_sample=end,
            )
        prediction = predictions.get(read_id)
        if prediction is not None:
            if (
                prediction["split"] != source["split"]
                or float(prediction["nominal_length_nt"]) != row["nominal_length_nt"]
            ):
                raise ValueError("prediction label/split mismatch")
            if prediction["prediction_status"] == "ok":
                value = float(prediction["regression_length_nt"])
                if not np.isfinite(value):
                    raise ValueError("nonfinite successful prediction")
                row.update(
                    regression_length_nt=value,
                    prediction_bias_nt=value - row["nominal_length_nt"],
                )
        rows.append(row)
    if set(sequences) - set(lengths) or set(predictions) - set(lengths):
        raise ValueError("unmatched sequence or prediction IDs")
    groups = defaultdict(list)
    for row in rows:
        groups[(row["split"], row["nominal_length_nt"])].append(row)
    fields = (
        "candidate_samples",
        "head_samples_per_nt",
        "duration_proxy_nt",
        "regression_length_nt",
        "prediction_bias_nt",
    )
    summaries = [
        {
            "split": split,
            "nominal_length_nt": length,
            "reads": len(group),
            **{
                name: quantiles([r[name] for r in group if r[name] is not None])
                for name in fields
            },
        }
        for (split, length), group in sorted(groups.items())
    ]
    matched = [r for r in rows if r["head_samples_per_nt"] is not None]
    separations = []
    for split in ("validation", "test"):
        for field in ("candidate_samples", "duration_proxy_nt", "regression_length_nt"):
            pairs = [
                [
                    r[field]
                    for r in rows
                    if r["split"] == split
                    and r["nominal_length_nt"] == length
                    and r[field] is not None
                ]
                for length in (60, 80)
            ]
            if all(pairs):
                separations.append(
                    {
                        "split": split,
                        "feature": field,
                        "counts": list(map(len, pairs)),
                        "probability_80_gt_60": order_probability(*pairs),
                    }
                )
    selection = select_examples(rows, [60, 80, 150], args.per_group)
    dataset_summary = manifest_path.parent / "summary.json"
    upstream = (
        json.loads(dataset_summary.read_text()) if dataset_summary.is_file() else {}
    )
    summary = {
        "inputs": {
            "manifest": str(manifest_path),
            "manifest_sha256": manifest_hash,
            "sequence_manifest": str(sequence_path),
            "predictions": str(prediction_path),
        },
        "rows": len(rows),
        "sequence_matches": len(matched),
        "prediction_rows": len(predictions),
        "prediction_split_counts": dict(
            Counter(r["split"] for r in predictions.values())
        ),
        "interval_counts": {
            name: sum(r[name] for r in rows)
            for name in (
                "invalid_interval",
                "exceeds_input_limit",
                "candidate_chunk_disagreement",
                "raw_edge_disagreement",
                "near_input_limit",
            )
        },
        "completeness_counts": dict(
            Counter(r["poly_is_complete"] or "unknown" for r in rows)
        ),
        "upstream_audit_counts": upstream.get("audit_counts", {}),
        "groups": summaries,
        "separation_60_80": separations,
        "baselines": [
            fit_baseline(matched, "candidate_samples"),
            fit_baseline(matched, "duration_proxy_nt"),
        ],
        "signal_probe_plan": {
            "reads": len(selection),
            "pod5_files": len({r["pod5_path"] for r in selection}),
            "signal_samples": sum(r["raw_signal_length"] for r in selection),
            "decoded_int16_bytes": sum(r["raw_signal_length"] for r in selection) * 2,
        },
        "limitations": [
            "Construct nominal weak labels, no independent read truth.",
            "Head speed is provisional and need not equal local Poly speed.",
            "Duration includes possible adapter/noise, not a Poly endpoint label.",
            "Baselines fitted on train only; validation used for diagnosis.",
            "Existing test predictions are descriptive only; "
            "no test-based fitting or sample selection.",
            "No completeness conclusion follows from agreement of metadata intervals.",
        ],
    }
    output.mkdir(parents=True, exist_ok=False)
    write_table(output / "read_audit.tsv", rows)
    write_table(output / "signal_selection.tsv", selection)
    (output / "metadata_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            {
                key: summary[key]
                for key in (
                    "rows",
                    "sequence_matches",
                    "interval_counts",
                    "signal_probe_plan",
                )
            }
        )
    )


if __name__ == "__main__":
    main()

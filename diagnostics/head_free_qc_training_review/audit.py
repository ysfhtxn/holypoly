"""Read-only training-result review; never fit, infer, or change training labels."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SEED = 20261120
STATUSES = {"poly_present", "zero_nt", "failure"}


def table(path: Path) -> list[dict]:
    """Read a supplied small metadata table, never discover raw inputs."""
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def unique(rows: list[dict]) -> dict[str, dict]:
    """Reject repeated read IDs, including duplicates across splits."""
    result = {row["read_id"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError("duplicate read IDs")
    return result


def write_table(path: Path, rows: list[dict]) -> None:
    """Create a new TSV, with blanks for inapplicable/missing values."""
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def save_json(path: Path, obj: object) -> None:
    """Create strict JSON; NaN must never masquerade as a valid result."""
    with path.open("x") as stream:
        json.dump(obj, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def number(value: object) -> float | None:
    """Parse a finite number, retaining missing/nonfinite values as missing."""
    if value is None or value == "":
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def quantiles(values: list) -> dict:
    """Describe finite values; expose the actual denominator."""
    array = np.asarray([v for v in values if v is not None], dtype=float)
    array = array[np.isfinite(array)]
    if not len(array):
        return {"n": 0}
    return {
        "n": len(array),
        "mean": float(array.mean()),
        **dict(
            zip(
                ("p10", "p25", "median", "p75", "p90"),
                map(float, np.percentile(array, [10, 25, 50, 75, 90])),
                strict=True,
            )
        ),
    }


def interval_fields(row: dict) -> dict:
    """Check original raw-sample half-open coordinates without clipping."""
    start, end, raw, boundary, limit = (
        int(row[key])
        for key in (
            "chunk_start_sample",
            "chunk_end_sample",
            "raw_signal_length",
            "head_boundary_sample",
            "model_input_samples",
        )
    )
    if row["orientation"] not in {"forward", "reverse"}:
        raise ValueError("unknown orientation")
    expected = (boundary, raw) if row["orientation"] == "forward" else (0, boundary)
    ps, pe = (
        number(row.get("platform_qc_candidate_" + k + "_sample"))
        for k in ("start", "end")
    )
    present = ps is not None and pe is not None
    valid = present and start <= ps < pe <= end
    samples = end - start
    return {
        "input_samples": samples,
        "padding_samples": limit - samples,
        "invalid_interval": not 0 <= start < end <= raw,
        "overlong_input": samples > limit,
        "raw_edge_mismatch": (start, end) != expected,
        "candidate_chunk_mismatch": (start, end)
        != (int(row["candidate_start_sample"]), int(row["candidate_end_sample"])),
        "positive_missing_or_invalid_platform": (
            float(row["nominal_length_nt"]) > 0 and not valid
        ),
        "platform_samples": pe - ps if valid else None,
        "platform_coverage": (pe - ps) / samples if valid else None,
        "sequence_side_extra_samples": (
            ps - start if row["orientation"] == "forward" else end - pe
        )
        if valid
        else None,
        "raw_edge_extra_samples": (
            end - pe if row["orientation"] == "forward" else ps - start
        )
        if valid
        else None,
    }


def gate(length: float | None, status: str) -> float | None:
    """Describe existing status semantics; this is not a new model prediction."""
    if status not in STATUSES:
        raise ValueError(f"unknown status: {status}")
    if length is None or status == "failure":
        return None
    return 0.0 if status == "zero_nt" else length


def metrics(rows: list[dict], field: str) -> dict:
    """Report agreement with training targets and separately count missing values."""
    valid = [(number(r.get(field)), float(r["training_length_nt"])) for r in rows]
    pairs = [(pred, target) for pred, target in valid if pred is not None]
    result = {
        "rows": len(rows),
        "evaluable": len(pairs),
        "missing_or_nonfinite": len(rows) - len(pairs),
    }
    if not pairs:
        return result
    error = np.asarray([pred - target for pred, target in pairs])
    result.update(
        mae_nt=float(np.abs(error).mean()),
        median_ae_nt=float(np.median(abs(error))),
        rmse_nt=float(np.sqrt(np.mean(error**2))),
        bias_nt=float(error.mean()),
        within_5nt=float(np.mean(abs(error) <= 5)),
        within_10nt=float(np.mean(abs(error) <= 10)),
    )
    return result


def order_probability(low: list[float], high: list[float]) -> float | None:
    """Descriptive P(high > low) + half ties; not predictive accuracy."""
    if not low or not high:
        return None
    low_array = np.sort(low)
    left = np.searchsorted(low_array, high, side="left")
    right = np.searchsorted(low_array, high, side="right")
    return float(np.mean((left + right) / (2 * len(low_array))))


def select_signals(rows: list[dict], seed: int = SEED) -> list[dict]:
    """Select <=60 unique reads; mark test-error samples as exploratory only.

    Validation 60/80: ten input-duration quantiles each, independent of errors.
    Test 60/80: five random + five largest raw errors from remaining reads.
    Test 20: ten length-head-cleared + ten correctly retained examples.
    This mixed design cannot estimate population prevalence or tune thresholds.
    """
    rng = random.Random(seed)
    selected = []

    def append(group: list[dict], reason: str) -> None:
        selected.extend({**r, "selection": reason} for r in group)

    for length in (60, 80):
        validation = sorted(
            [
                r
                for r in rows
                if r["split"] == "validation"
                and float(r["nominal_length_nt"]) == length
            ],
            key=lambda r: (r["input_samples"], r["read_id"]),
        )
        indices = sorted(
            set(
                np.linspace(0, len(validation) - 1, min(10, len(validation)), dtype=int)
            )
        )
        append([validation[i] for i in indices], "validation_input_duration_quantile")
        test = sorted(
            [
                r
                for r in rows
                if r["split"] == "test"
                and float(r["nominal_length_nt"]) == length
                and number(r.get("regression_length_nt")) is not None
            ],
            key=lambda r: r["read_id"],
        )
        random_rows = rng.sample(test, min(5, len(test)))
        append(random_rows, "test_random_exploratory")
        used = {r["read_id"] for r in random_rows}
        rest = sorted(
            [r for r in test if r["read_id"] not in used],
            key=lambda r: (
                -abs(float(r["regression_length_nt"]) - length),
                r["read_id"],
            ),
        )
        append(rest[:5], "test_largest_raw_errors_exploratory")
    for status, reason in (
        ("zero_nt", "test20_length_head_cleared_exploratory"),
        ("poly_present", "test20_retained_good_raw_exploratory"),
    ):
        group = sorted(
            [
                r
                for r in rows
                if r["split"] == "test"
                and float(r["nominal_length_nt"]) == 20
                and r.get("length_head_status") == status
                and number(r.get("regression_length_nt")) is not None
                and abs(float(r["regression_length_nt"]) - 20) <= 10
            ],
            key=lambda r: r["read_id"],
        )
        append(rng.sample(group, min(10, len(group))), reason)
    selected.sort(
        key=lambda r: (
            r["split"],
            float(r["nominal_length_nt"]),
            r["selection"],
            r["read_id"],
        )
    )
    for index, row in enumerate(selected, 1):
        row["audit_id"] = f"read{index:02d}"
    if len(selected) > 60:
        raise ValueError("signal audit exceeds 60-read scope")
    unique(selected)
    return selected


def plot_metadata(output: Path, rows: list[dict], comparisons: list[dict]) -> None:
    """Plot saved predictions and metadata only, with actual nominal nt spacing."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    test = [r for r in rows if r.get("regression_length_nt") is not None]
    lengths = sorted({float(r["nominal_length_nt"]) for r in test})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for field, label, color in (
        ("regression_length_nt", "Raw regression", "C0"),
        ("decoded_length_nt", "Saved length-head gated", "C1"),
        ("shared_gated_counterfactual_nt", "Shared gating (counterfactual)", "C2"),
    ):
        entries = [
            next(
                r
                for r in comparisons
                if r["nominal_length_nt"] == length and r["field"] == field
            )
            for length in lengths
        ]
        axes[0].plot(
            lengths, [r["mae_nt"] for r in entries], "o-", label=label, color=color
        )
        axes[1].plot(
            lengths,
            [100 * r["within_10nt"] for r in entries],
            "o-",
            label=label,
            color=color,
        )
    for axis in axes:
        axis.set_xlabel("Construct nominal length (nt; weak target)")
        axis.set_xticks(lengths)
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("Mean absolute deviation (nt)")
    axes[1].set_ylabel("Within 10 nt of weak target (%)")
    axes[0].legend(fontsize=8)
    fig.savefig(output / "plots/status_length_comparison.png", dpi=160)
    plt.close(fig)
    fields = [
        ("input_samples", "Full head-free input (samples)"),
        ("external_samples_per_nt", "External move timing (samples/nt)"),
        ("input_external_proxy_nt", "Input / external timing (nt proxy)"),
        ("platform_coverage", "Platform / input fraction"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for axis, (field, title) in zip(axes.flat, fields, strict=True):
        for length, color in ((60, "C0"), (80, "C1")):
            values = [
                r[field]
                for r in rows
                if r["split"] == "validation"
                and float(r["nominal_length_nt"]) == length
                and r.get(field) is not None
            ]
            axis.hist(
                values,
                bins=35,
                alpha=0.5,
                density=True,
                label=f"{length} nt (n={len(values)})",
                color=color,
            )
        axis.set_xlabel(title)
        axis.set_ylabel("Density")
        axis.legend()
    fig.suptitle("Validation metadata: descriptive proxies, not true Poly lengths")
    fig.savefig(output / "plots/validation_60_80_evidence.png", dpi=160)
    plt.close(fig)


def main() -> None:
    """Join supplied metadata, audit output semantics, and plan bounded POD5 reads."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "work-root",
        "data-root",
        "dataset-dir",
        "evaluation-dir",
        "output-dir",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    work, data = args.work_root.resolve(), args.data_root.resolve()
    dataset, evaluation, output = (
        p.resolve() for p in (args.dataset_dir, args.evaluation_dir, args.output_dir)
    )
    if not all(p.is_relative_to(work) for p in (dataset, evaluation)):
        raise ValueError("metadata inputs must be inside work root")
    if not output.is_relative_to(ROOT / "outputs") or output.is_relative_to(data):
        raise ValueError("output must be in this user-authorized diagnostic outputs/")
    paths = {
        "length_manifest": dataset / "length/manifest.tsv",
        "sequence_manifest": dataset / "sequence/sequence_manifest.tsv",
        "read_audit": dataset / "read_audit.tsv",
        "dataset_summary": dataset / "head_free_qc_dataset.json",
        "predictions": evaluation / "predictions.tsv",
        "evaluation_summary": evaluation / "summary.json",
        "epoch_metrics": evaluation.parent / "training-plots/epoch_metrics.tsv",
    }
    provenance = {}
    for name, path in paths.items():
        stat = path.stat()
        provenance[name] = {
            "path": str(path),
            "bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    sources = unique(table(paths["length_manifest"]))
    sequences = unique(table(paths["sequence_manifest"]))
    predictions = unique(table(paths["predictions"]))
    audits = {}
    with paths["read_audit"].open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if row["read_id"] in sources:
                if row["read_id"] in audits:
                    raise ValueError("duplicate selected read in builder audit")
                audits[row["read_id"]] = row
    if set(audits) != set(sources):
        raise ValueError("selected manifest reads missing from builder audit")
    if set(sequences) - set(sources) or set(predictions) - set(sources):
        raise ValueError("unmatched sequence/prediction reads")
    expected_test = {k for k, r in sources.items() if r["split"] == "test"}
    if set(predictions) != expected_test:
        raise ValueError("saved predictions do not cover exactly the test split")
    rows = []
    for read_id, source in sources.items():
        row = {**source, **interval_fields(source)}
        if not Path(source["pod5_path"]).resolve().is_relative_to(data):
            raise ValueError("POD5 source outside data root")
        audit = audits[read_id]
        if audit["split"] != source["split"] or audit["export_status"] != "selected":
            raise ValueError("builder audit split/selection mismatch")
        rate = number(audit["samples_per_nt"])
        row.update(
            external_samples_per_nt=rate,
            sample_rate_hz=number(audit["fs"]),
            timing_window_count=number(audit["timing_window_count"]),
            builder_candidate_count=number(audit["candidate_count"]),
            head_samples_per_nt=None,
            input_head_proxy_nt=None,
            input_external_proxy_nt=row["input_samples"] / rate if rate else None,
            platform_external_proxy_nt=(row["platform_samples"] / rate)
            if rate and row["platform_samples"]
            else None,
        )
        sequence = sequences.get(read_id)
        if sequence:
            if (
                sequence["source_manifest_sha256"]
                != provenance["length_manifest"]["sha256"]
                or sequence["split"] != source["split"]
                or sequence["pod5_path"] != source["pod5_path"]
            ):
                raise ValueError("sequence provenance/split/POD5 mismatch")
            hs, he = (
                int(sequence[k]) for k in ("chunk_start_sample", "chunk_end_sample")
            )
            if not (0 <= hs < he <= int(source["raw_signal_length"])):
                raise ValueError("invalid head sequence interval")
            if not (
                he <= int(source["chunk_start_sample"])
                or hs >= int(source["chunk_end_sample"])
            ):
                raise ValueError("head sequence interval overlaps length input")
            bases = len(sequence["sequence_target"])
            if bases == 0:
                raise ValueError("empty head sequence target")
            speed = (he - hs) / bases
            row.update(
                head_samples_per_nt=speed,
                input_head_proxy_nt=row["input_samples"] / speed,
            )
        pred = predictions.get(read_id)
        if pred:
            for field in (
                "split",
                "label_status",
                "orientation",
                "chunk_start_sample",
                "chunk_end_sample",
                "nominal_length_nt",
                "training_length_nt",
            ):
                numeric = field.endswith("_sample") or field.endswith("_nt")
                agrees = (
                    number(pred[field]) == number(source[field])
                    if numeric
                    else pred[field] == source[field]
                )
                if not agrees:
                    raise ValueError(f"prediction/manifest mismatch: {field}")
            row.update(pred)
            raw = number(pred["regression_length_nt"])
            row.update(
                regression_length_nt=raw,
                decoded_length_nt=number(pred["decoded_length_nt"]),
                shared_gated_counterfactual_nt=gate(raw, pred["shared_status"]),
                raw_bias_nt=raw - float(source["training_length_nt"])
                if raw is not None
                else None,
            )
            decoded = gate(raw, pred["length_head_status"])
            actual = number(pred["decoded_length_nt"])
            if (decoded is None) != (actual is None) or (
                decoded is not None and not math.isclose(decoded, actual, abs_tol=1e-5)
            ):
                raise ValueError("saved decoded length violates length-head gating")
        rows.append(row)
    integrity_fields = (
        "invalid_interval",
        "overlong_input",
        "raw_edge_mismatch",
        "candidate_chunk_mismatch",
        "positive_missing_or_invalid_platform",
    )
    integrity = {key: sum(r[key] for r in rows) for key in integrity_fields}
    features = (
        "input_samples",
        "platform_samples",
        "platform_coverage",
        "sequence_side_extra_samples",
        "raw_edge_extra_samples",
        "external_samples_per_nt",
        "head_samples_per_nt",
        "input_head_proxy_nt",
        "input_external_proxy_nt",
        "platform_external_proxy_nt",
        "raw_bias_nt",
    )
    groups = defaultdict(list)
    for row in rows:
        groups[row["split"], float(row["nominal_length_nt"])].append(row)
    group_summaries = [
        {
            "split": split,
            "nominal_length_nt": length,
            "reads": len(group),
            **{key: quantiles([r.get(key) for r in group]) for key in features},
        }
        for (split, length), group in sorted(groups.items())
    ]
    test_rows = [r for r in rows if r["split"] == "test"]
    comparisons, status = [], []
    for length in [None, *sorted({float(r["nominal_length_nt"]) for r in test_rows})]:
        group = [
            r
            for r in test_rows
            if length is None or float(r["nominal_length_nt"]) == length
        ]
        for field in (
            "regression_length_nt",
            "decoded_length_nt",
            "shared_gated_counterfactual_nt",
        ):
            comparisons.append(
                {"nominal_length_nt": length, "field": field, **metrics(group, field)}
            )
        status.append(
            {
                "nominal_length_nt": length,
                "reads": len(group),
                "length_head_counts": dict(
                    Counter(r["length_head_status"] for r in group)
                ),
                "shared_counts": dict(Counter(r["shared_status"] for r in group)),
                "head_shared_disagreements": sum(
                    r["length_head_status"] != r["shared_status"] for r in group
                ),
                "raw_within10_but_length_cleared": sum(
                    r["length_head_status"] == "zero_nt"
                    and float(r["training_length_nt"]) > 0
                    and r["regression_length_nt"] is not None
                    and abs(r["raw_bias_nt"]) <= 10
                    for r in group
                ),
            }
        )
    separation = []
    for split in ("train", "validation", "test"):
        for feature in (*features[:-1], "regression_length_nt"):
            values = [
                [
                    number(r.get(feature))
                    for r in rows
                    if r["split"] == split and float(r["nominal_length_nt"]) == length
                ]
                for length in (60, 80)
            ]
            values = [[v for v in group if v is not None] for group in values]
            separation.append(
                {
                    "split": split,
                    "feature": feature,
                    "counts": list(map(len, values)),
                    "probability_80_gt_60": order_probability(*values),
                }
            )
    selected = select_signals(rows)
    plan = {
        "reads": len(selected),
        "pod5_files": len({r["pod5_path"] for r in selected}),
        "raw_samples": sum(int(r["raw_signal_length"]) for r in selected),
        "decoded_int16_bytes": 2 * sum(int(r["raw_signal_length"]) for r in selected),
        "selection_counts": dict(Counter(r["selection"] for r in selected)),
        "no_bam_or_candidate_jsonl_scan": True,
    }
    summary = {
        "created_utc": datetime.now(UTC).isoformat(),
        "command": sys.argv,
        "seed": SEED,
        "inputs": provenance,
        "integrity_counts": integrity,
        "manifest_reads": len(rows),
        "sequence_reads": len(sequences),
        "missing_sequence_counts": dict(
            Counter(r["label_status"] for r in rows if r["read_id"] not in sequences)
        ),
        "prediction_status_counts": dict(
            Counter(r["prediction_status"] for r in test_rows)
        ),
        "positive_metrics": {
            field: metrics(
                [r for r in test_rows if float(r["nominal_length_nt"]) > 0], field
            )
            for field in (
                "regression_length_nt",
                "decoded_length_nt",
                "shared_gated_counterfactual_nt",
            )
        },
        "status_by_group": status,
        "groups": group_summaries,
        "separation_60_80": separation,
        "signal_plan": plan,
        "limitations": [
            "Construct-nominal weak targets, no read-level truth.",
            "No fitting, threshold tuning, model loading or inference.",
            "Shared-gated values are descriptive counterfactuals only.",
            "Test-error-selected signal examples cannot estimate prevalence.",
            "Stored head boundaries cannot independently validate themselves.",
            "Platform duration is selected using nominal prior; "
            "it is not independent validation.",
        ],
    }
    output.mkdir(parents=True, exist_ok=False)
    for sub in ("metadata", "signals", "plots", "logs"):
        (output / sub).mkdir()
    write_table(output / "metadata/read_audit.tsv", rows)
    write_table(output / "metadata/status_length_metrics.tsv", comparisons)
    write_table(output / "metadata/signal_selection.tsv", selected)
    write_table(output / "metadata/epoch_metrics.tsv", table(paths["epoch_metrics"]))
    save_json(output / "metadata/summary.json", summary)
    plot_metadata(output, rows, comparisons)
    for name, path in paths.items():
        stat = path.stat()
        if (stat.st_size, stat.st_mtime_ns) != (
            provenance[name]["bytes"],
            provenance[name]["mtime_ns"],
        ):
            raise ValueError(f"source changed while auditing: {path}")
    print(
        json.dumps(
            {"output": str(output), "integrity": integrity, "signal_plan": plan},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()

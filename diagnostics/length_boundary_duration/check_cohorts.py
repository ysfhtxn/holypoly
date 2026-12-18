"""Describe duration correlations and reference-head context confounding."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def ranks(values: list[float]) -> np.ndarray:
    """Assign average ranks to ties for a descriptive Spearman correlation."""
    array = np.asarray(values)
    order = np.argsort(array, kind="stable")
    ordered = array[order]
    edges = np.r_[0, np.flatnonzero(ordered[1:] != ordered[:-1]) + 1, len(values)]
    result = np.empty(len(values))
    for left, right in zip(edges[:-1], edges[1:], strict=True):
        result[order[left:right]] = (left + right - 1) / 2
    return result


def main() -> None:
    """Read only existing metadata, with no fitting on held-out predictions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if not output.is_relative_to(ROOT / "outputs"):
        raise ValueError("output must be inside diagnostic outputs/")
    with (output / "read_audit.tsv").open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    correlations = []
    for length in ("60.0", "80.0", "150.0", "all_positive"):
        selected = [
            r
            for r in rows
            if r["split"] == "test"
            and r["regression_length_nt"]
            and r["duration_proxy_nt"]
            and (
                float(r["nominal_length_nt"]) > 0
                if length == "all_positive"
                else r["nominal_length_nt"] == length
            )
        ]
        if len(selected) < 2:
            continue
        target = [float(r["regression_length_nt"]) for r in selected]
        for feature in ("candidate_samples", "duration_proxy_nt"):
            values = [float(r[feature]) for r in selected]
            correlations.append(
                {
                    "nominal_length_nt": length,
                    "feature": feature,
                    "n": len(selected),
                    "pearson": float(np.corrcoef(values, target)[0, 1]),
                    "spearman": float(np.corrcoef(ranks(values), ranks(target))[0, 1]),
                }
            )
    metadata = json.loads((output / "metadata_summary.json").read_text())
    source = Path(metadata["inputs"]["sequence_manifest"])
    lengths = {r["read_id"]: r["nominal_length_nt"] for r in rows}
    contexts = defaultdict(Counter)
    with source.open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if row["split"] == "validation":
                digest = hashlib.sha256(row["sequence_target"].encode()).hexdigest()
                contexts[lengths[row["read_id"]]][digest] += 1
    context_stats = {
        length: {
            "unique_head_window_sequences": len(counts),
            "most_frequent_window_fraction": max(counts.values())
            / sum(counts.values()),
        }
        for length, counts in contexts.items()
    }
    near = Counter(
        r["nominal_length_nt"] for r in rows if r["near_input_limit"] == "True"
    )
    short = Counter(
        r["nominal_length_nt"]
        for r in rows
        if r["split"] == "validation"
        and float(r["nominal_length_nt"]) > 0
        and int(r["candidate_samples"]) < 120
    )
    stats = {
        "test_duration_prediction_correlations_descriptive_only": correlations,
        "validation_head_context": context_stats,
        "shared_60_80_head_window_sequences": len(
            set(contexts["60.0"]) & set(contexts["80.0"])
        ),
        "near_90percent_input_cap_by_nominal": dict(near),
        "validation_positive_candidates_below_120samples": dict(short),
    }
    (output / "additional_findings.json").write_text(
        json.dumps(stats, indent=2, allow_nan=False) + "\n"
    )
    print("Saved additional_findings.json (descriptive metadata only)")


if __name__ == "__main__":
    main()

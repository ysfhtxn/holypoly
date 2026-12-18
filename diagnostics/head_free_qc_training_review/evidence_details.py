"""Summarize already-created audit tables; no new external data access or fitting."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from audit import ROOT, number, quantiles, save_json, table, write_table


def main() -> None:
    """Describe speed confounding and input coverage without changing any rule."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if not output.is_relative_to(ROOT / "outputs"):
        raise ValueError("unsafe output directory")
    rows = table(output / "metadata/read_audit.tsv")
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["split"], float(row["nominal_length_nt"])].append(row)
    counts, correlations = [], []
    for (split, length), group in sorted(grouped.items()):
        count = {
            "split": split,
            "nominal_length_nt": length,
            "reads": len(group),
            "raw_evaluable": sum(
                number(r.get("regression_length_nt")) is not None for r in group
            ),
            "raw_below5": sum(
                number(r.get("regression_length_nt")) is not None
                and float(r["regression_length_nt"]) < 5
                for r in group
            ),
            "coverage_below_half": sum(
                number(r["platform_coverage"]) is not None
                and float(r["platform_coverage"]) < 0.5
                for r in group
            ),
            "coverage_below_80percent": sum(
                number(r["platform_coverage"]) is not None
                and float(r["platform_coverage"]) < 0.8
                for r in group
            ),
            "head_side_extra_above100samples": sum(
                number(r["sequence_side_extra_samples"]) is not None
                and float(r["sequence_side_extra_samples"]) > 100
                for r in group
            ),
        }
        counts.append(count)
        for feature in (
            "input_samples",
            "input_head_proxy_nt",
            "input_external_proxy_nt",
        ):
            valid = [
                r
                for r in group
                if number(r.get("regression_length_nt")) is not None
                and number(r.get(feature)) is not None
            ]
            if len(valid) < 2:
                continue
            values = np.asarray(
                [[float(r[feature]), float(r["regression_length_nt"])] for r in valid]
            )
            correlation = (
                float(np.corrcoef(values.T)[0, 1])
                if np.all(values.std(axis=0) > 0)
                else None
            )
            correlations.append(
                {
                    "split": split,
                    "nominal_length_nt": length,
                    "feature": feature,
                    "reads": len(valid),
                    "pearson_with_raw_prediction": correlation,
                }
            )
    file_groups = defaultdict(list)
    for row in rows:
        if row["split"] == "validation" and float(row["nominal_length_nt"]) in (60, 80):
            file_groups[row["pod5_file_id"]].append(row)
    files = []
    for file_id, group in sorted(file_groups.items()):
        for length in (60, 80):
            selected = [r for r in group if float(r["nominal_length_nt"]) == length]
            files.append(
                {
                    "pod5_file_id": file_id,
                    "nominal_length_nt": length,
                    "reads": len(selected),
                    **{
                        key: quantiles([number(r[key]) for r in selected])
                        for key in (
                            "input_samples",
                            "external_samples_per_nt",
                            "head_samples_per_nt",
                        )
                    },
                }
            )
    measured = table(output / "signals/measurements.tsv")
    sample_groups = defaultdict(list)
    for row in measured:
        sample_groups[row["selection"], float(row["nominal_length_nt"])].append(row)
    samples = [
        {
            "selection": selection,
            "nominal_length_nt": length,
            "reads": len(group),
            **{
                key: quantiles([number(r.get(key)) for r in group])
                for key in (
                    "input_duration_ms",
                    "input_median_pa",
                    "platform_median_5ms_mad_pa",
                )
            },
        }
        for (selection, length), group in sorted(sample_groups.items())
    ]
    details = {
        "counts": counts,
        "correlations": correlations,
        "validation_per_file_speed": files,
        "signal_sample_statistics": samples,
        "label_sources": dict(Counter(r["label_source"] for r in rows)),
        "completeness_counts": dict(
            Counter(r["poly_is_complete"] or "unknown" for r in rows)
        ),
        "boundary_status_counts": dict(
            Counter(r["platform_qc_boundary_status"] for r in rows)
        ),
        "positive_sample_rates": dict(
            Counter(
                r["sample_rate_hz"] for r in rows if float(r["nominal_length_nt"]) > 0
            )
        ),
        "limitations": [
            "Coverage flags are review descriptors, not new exclusion thresholds.",
            "Correlations do not establish mechanism or true Poly length.",
        ],
    }
    save_json(output / "metadata/evidence_details.json", details)
    write_table(output / "metadata/coverage_and_near_zero_counts.tsv", counts)
    write_table(output / "metadata/prediction_feature_correlations.tsv", correlations)
    print(f"Summarized {len(rows)} metadata rows and {len(measured)} signal examples.")


if __name__ == "__main__":
    main()

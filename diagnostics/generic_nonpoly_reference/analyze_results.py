"""Summarize fixed-cohort results and bounded train-subsampling sensitivity."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from common import output_path, provenance, save_json, save_table, table
from fit import MODELS, input_matrix, number
from regression import RobustSpline, metrics


def train_subsample(rows: list[dict], per_group: int, seed: int) -> np.ndarray:
    """Sample train only, without replacement, within each nominal weak-label group."""
    if not rows or any(row["split"] != "train" for row in rows):
        raise ValueError("subsampling requires train rows only")
    nominal = np.asarray([number(row["nominal_length_nt"]) for row in rows])
    rng = np.random.default_rng(seed)
    indices = []
    for value in sorted(set(nominal)):
        group = np.flatnonzero(nominal == value)
        if not 1 <= per_group < len(group):
            raise ValueError("sensitivity requires a strict subset of each train group")
        indices.extend(rng.choice(group, per_group, replace=False))
    return np.asarray(indices)


def main() -> None:
    """Read existing small tables only; keep primary fits and extraction untouched."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--fit-seed", type=int, default=20260923)
    parser.add_argument("--sensitivity-repeats", type=int, default=5)
    parser.add_argument("--train-per-group", type=int, default=150)
    args = parser.parse_args()
    if not 1 <= args.sensitivity_repeats <= 10:
        raise ValueError("bounded sensitivity requires 1..10 repeats")
    output = output_path(args.audit_dir)
    destination = output / "interpretation"
    if destination.exists():
        raise ValueError("interpretation directory exists; refusing to overwrite")
    rows = table(output / "features.tsv")
    train = [row for row in rows if row["split"] == "train"]
    valid = [row for row in rows if row["split"] == "validation"]
    fit_dir = output / f"fit-seed-{args.fit_seed}"
    primary = json.loads((fit_dir / "summary.json").read_text())
    pred_rows = table(fit_dir / "predictions.tsv")
    if [row["read_id"] for row in valid] != [row["read_id"] for row in pred_rows]:
        raise ValueError("validation cohort or order mismatch")
    nominal = np.asarray([number(row["nominal_length_nt"]) for row in valid])
    available = np.asarray([int(row["reference_available"]) for row in valid], bool)
    predictions = {
        name: np.asarray([number(row[name]) for row in pred_rows]) for name in MODELS
    }
    slices = {
        "all": np.ones(len(valid), bool),
        "reference_available": available,
        "reference_missing": ~available,
        "positive_nominal": nominal > 0,
        "zero_nominal": nominal == 0,
    }
    slice_rows = []
    for slice_name, mask in slices.items():
        for name in MODELS:
            if mask.any():
                slice_rows.append(
                    {
                        "slice": slice_name,
                        "model": name,
                        **metrics(predictions[name][mask], nominal[mask]),
                    }
                )
    coverage = {}
    for split, subset in (("train", train), ("validation", valid)):
        coverage[split] = {
            "reads": len(subset),
            "available": sum(int(row["reference_available"]) for row in subset),
            "status_counts": dict(Counter(row["reference_status"] for row in subset)),
            "valid_window_counts": dict(
                Counter(row["window_valid_count"] for row in subset)
            ),
        }
    shuffled = table(fit_dir / "within_group_shuffle.tsv")
    shuffle_summary = {}
    for name in ("B_generic_reference", "C_generic_ratio"):
        values = [
            number(row["mean_absolute_nominal_deviation_nt"])
            for row in shuffled
            if row["model"] == name and row["nominal_length_nt"] == "all"
        ]
        shuffle_summary[name] = {
            "paired_deviation_nt": primary["validation_metrics"][name][
                "mean_absolute_nominal_deviation_nt"
            ],
            "shuffled_2p5_median_97p5_nt": np.quantile(
                values, [0.025, 0.5, 0.975]
            ).tolist(),
        }
    train_x, valid_x = input_matrix(train), input_matrix(valid)
    train_y = np.asarray([number(row["nominal_length_nt"]) for row in train])
    sensitivity, selections, states = [], [], {}
    for repeat in range(args.sensitivity_repeats):
        seed = args.fit_seed + repeat
        indices = train_subsample(train, args.train_per_group, seed)
        selections.extend(
            {"seed": seed, "read_id": train[index]["read_id"], "split": "train"}
            for index in indices
        )
        states[str(seed)] = {}
        for name, columns in MODELS.items():
            model = RobustSpline(columns).fit(train_x[indices], train_y[indices])
            if not model.converged:
                raise ValueError(f"sensitivity did not converge: {seed}/{name}")
            sensitivity.append(
                {
                    "seed": seed,
                    "model": name,
                    "train_rows": len(indices),
                    **metrics(model.predict(valid_x), nominal),
                }
            )
            states[str(seed)][name] = model.state()
    destination.mkdir()
    save_table(destination / "validation_slices.tsv", slice_rows)
    save_table(destination / "train_subsample_sensitivity.tsv", sensitivity)
    save_table(destination / "sensitivity_train_selection.tsv", selections)
    summary = {
        "finished_utc": datetime.now(UTC).isoformat(),
        "coverage": coverage,
        "shuffle_summary": shuffle_summary,
        "sensitivity": {
            "repeats": args.sensitivity_repeats,
            "per_group": args.train_per_group,
            "source_train_pool": len(train),
            "validation_rows_fixed": len(valid),
            "description": "Overlapping train subsets; not independent full datasets.",
            "states": states,
        },
        "test_used": False,
        "raw_data_read": False,
        "gpu_used": False,
        **provenance(),
    }
    save_json(destination / "additional_metrics.json", summary)
    print(
        json.dumps(
            {
                "coverage": coverage,
                "shuffle": shuffle_summary,
                "sensitivity_fits": len(sensitivity),
            }
        )
    )


if __name__ == "__main__":
    main()

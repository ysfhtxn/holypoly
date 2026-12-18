"""Inspect the tiny saved heads' duration ceiling without reading raw inputs."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from experiment import BIN_SAMPLES, output_path, save_json, save_table


def main() -> None:
    """Expose sigmoid-gate saturation as a prototype-specific limitation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    root = output_path(args.run_dir).resolve(strict=True)
    destination = root / "analysis/capacity"
    destination.mkdir(exist_ok=False)
    plan = json.loads((root / "plan.json").read_text())
    with (root / "cohort.tsv").open() as handle:
        rows = [
            row
            for row in csv.DictReader(handle, delimiter="\t")
            if row["split"] == "validation"
        ]
    caps, rates = [], []
    for seed in plan["seeds"]:
        for name in ("ungated_sum", "weak_region"):
            checkpoint = torch.load(
                root / f"{name}-seed-{seed}/head.last.pt",
                map_location="cpu",
                weights_only=False,
            )
            rate = float(F.softplus(checkpoint["model_state_dict"]["log_rate"]))
            rates.append({"model": name, "seed": seed, "nt_per_48_samples": rate})
            if name != "weak_region":
                continue
            for row in rows:
                ceiling = rate * int(row["raw_signal_length"]) / BIN_SAMPLES
                target = float(row["training_length_nt"])
                caps.append(
                    {
                        "seed": seed,
                        "read_id": row["read_id"],
                        "nominal_length_nt": target,
                        "raw_samples": row["raw_signal_length"],
                        "maximum_possible_length_nt_at_learned_rate": ceiling,
                        "nominal_above_ceiling": int(target > ceiling),
                    }
                )
    save_table(destination / "learned_rates.tsv", rates)
    save_table(destination / "read_length_ceiling.tsv", caps)
    groups = defaultdict(list)
    for row in caps:
        groups[(row["seed"], row["nominal_length_nt"])].append(row)
    summary = [
        {
            "seed": seed,
            "nominal_length_nt": nominal,
            "reads": len(reads),
            "nominal_above_ceiling_count": sum(
                row["nominal_above_ceiling"] for row in reads
            ),
            "mean_maximum_possible_length_nt": sum(
                row["maximum_possible_length_nt_at_learned_rate"] for row in reads
            )
            / len(reads),
        }
        for (seed, nominal), reads in sorted(groups.items())
    ]
    save_json(
        destination / "summary.json",
        {
            "groups": summary,
            "interpretation": (
                "At the saved global rate, a sigmoid gate cannot predict beyond "
                "rate * full_raw_samples / 48. This is a prototype constraint, "
                "not evidence of truncated signal or wrong biological labels. "
                "The rate itself remains trainable, so this is not a bound on "
                "all possible fits. The softplus intensity control has no such "
                "ceiling; the comparison does not isolate localization alone."
            ),
        },
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

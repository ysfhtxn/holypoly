"""Analyze cached diagnostic tables and plot with the project's Python backend."""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read_table(path: Path) -> list[dict]:
    """Read small diagnostic TSVs only, never raw signal or model weights."""
    with path.open() as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def main() -> None:
    """Create a new analysis child and immutable quantitative source tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    source = args.run_dir.resolve(strict=True)
    if not source.is_relative_to(ROOT / "outputs"):
        raise ValueError("analysis must stay in experiment outputs")
    destination = source / "analysis"
    destination.mkdir(exist_ok=False)
    os.environ["MPLCONFIGDIR"] = str(ROOT / "outputs/cache/matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    summary = json.loads((source / "summary.json").read_text())
    predictions = read_table(source / "predictions.tsv")
    occlusion = read_table(source / "occlusion.tsv")
    stability = read_table(source / "stability.tsv")
    traces = read_table(source / "gate_traces.tsv")
    contract = """# Figure contract

Claim: Lower construction-label deviation alone cannot establish localization.
Evidence: (a) length-group means, (b) paired equal-width raw occlusion controls,
(c) gate spread across complete reads; separate examples show spatial ambiguity.
Archetype: quantitative grid. Python/matplotlib exclusively.
Exports: editable SVG/PDF plus PNG diagnostic preview, ~183 mm width.
Source data: original predictions, gate_traces, occlusion, stability TSVs.
n: 70 validation reads, 10 per nominal group; three model initialization seeds,
not biological replicates. Perturbations: 14 reads, 2/group, first seed only.
Group lines show mean predictions; bands span the three seed means, not CIs.
No hypothesis test, no independent test set, no true read-level length/boundary.
Occlusion sets a fixed raw interval to normalized zero, a distribution shift.
Example selection: first validation read of each length by deterministic cohort
order, without selecting favorable predictions; no raw signal image exported.
"""
    (destination / "FIGURE_CONTRACT.md").write_text(contract)
    groups = defaultdict(list)
    for row in predictions:
        groups[
            (row["model"], int(row["seed"]), float(row["training_length_nt"]))
        ].append(row)
    lengths = sorted({key[2] for key in groups})
    seeds = sorted({key[1] for key in groups})
    group_metrics = []
    for (model, seed, length), rows in sorted(groups.items()):
        values = np.array([float(row["predicted_length_nt"]) for row in rows])
        group_metrics.append(
            {
                "model": model,
                "seed": seed,
                "nominal_length_nt": length,
                "reads": len(rows),
                "mean_prediction_nt": float(values.mean()),
                "mean_absolute_nominal_deviation_nt": float(
                    np.abs(values - length).mean()
                ),
                "within_10_nominal_fraction": float(
                    (np.abs(values - length) <= 10).mean()
                ),
                "mean_gate_ge_half_fraction": float(
                    np.mean([float(row["gate_ge_half_fraction"]) for row in rows])
                ),
                "called_zero_fraction": sum(
                    row["model_status"] == "zero_nt" for row in rows
                )
                / len(rows),
            }
        )
    occlusion_group = defaultdict(list)
    for row in occlusion:
        occlusion_group[row["read_id"]].append(row)
    paired = []
    for read_id, rows in occlusion_group.items():
        strongest = [
            float(row["length_drop_nt"])
            for row in rows
            if row["method"] == "strongest_gate"
        ]
        controls = [
            float(row["length_drop_nt"])
            for row in rows
            if row["method"] == "random_equal_width"
        ]
        if len(strongest) != 1 or len(controls) != 3:
            raise ValueError("each read needs one selected and three control windows")
        paired.append(
            {
                "read_id": read_id,
                "nominal_length_nt": float(rows[0]["training_length_nt"]),
                "strongest_drop_nt": strongest[0],
                "random_mean_drop_nt": float(np.mean(controls)),
                "paired_excess_drop_nt": strongest[0] - float(np.mean(controls)),
            }
        )

    def write_table(name: str, rows: list[dict]) -> None:
        """Write analysis source data, with no empty dataset substitution."""
        if not rows:
            raise ValueError(f"empty analysis table: {name}")
        with (destination / name).open("w") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)

    write_table("group_metrics.tsv", group_metrics)
    write_table("occlusion_paired.tsv", paired)
    # Gate positions across seeds: threshold and fixed-width strongest-window overlap.
    maps = defaultdict(dict)
    for row in traces:
        maps[row["read_id"]].setdefault(int(row["seed"]), []).append(row)
    spatial = []
    for read_id, per_seed in maps.items():
        ordered = [
            sorted(per_seed[seed], key=lambda row: int(row["start_sample"]))
            for seed in seeds
        ]
        arrays = [np.array([float(row["gate"]) for row in rows]) for rows in ordered]
        for index in range(1, len(seeds)):
            first, second = arrays[0] >= 0.5, arrays[index] >= 0.5
            union = np.logical_or(first, second).sum()
            width = max(1, min(50, len(first) // 4))
            first_start, second_start = [
                int(np.convolve(values, np.ones(width) / width, mode="valid").argmax())
                for values in (arrays[0], arrays[index])
            ]
            intersection = max(
                0,
                min(first_start + width, second_start + width)
                - max(first_start, second_start),
            )
            spatial.append(
                {
                    "read_id": read_id,
                    "nominal_length_nt": float(ordered[0][0]["training_length_nt"]),
                    "first_seed": seeds[0],
                    "second_seed": seeds[index],
                    "threshold_jaccard": float(
                        np.logical_and(first, second).sum() / union
                    )
                    if union
                    else "",
                    "both_no_gate_ge_half": int(union == 0),
                    "strongest_window_iou": intersection / (2 * width - intersection),
                    "mean_gate_absolute_difference": float(
                        np.abs(arrays[0] - arrays[index]).mean()
                    ),
                }
            )
    if spatial:
        write_table("cross_seed_spatial.tsv", spatial)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "axes.linewidth": 0.8,
        }
    )

    def export(fig: object, name: str) -> None:
        """Use the same Python rendering for vector exports and preview."""
        for suffix in ("svg", "pdf", "png"):
            fig.savefig(destination / f"{name}.{suffix}", dpi=220, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), layout="constrained")
    for model, label, color in (
        ("ungated_sum", "Ungated sum", "#7A8691"),
        ("weak_region", "Weak region", "#405D9B"),
    ):
        values = np.array(
            [
                [
                    next(
                        row["mean_prediction_nt"]
                        for row in group_metrics
                        if row["model"] == model
                        and row["seed"] == seed
                        and row["nominal_length_nt"] == length
                    )
                    for length in lengths
                ]
                for seed in seeds
            ]
        )
        axes[0].plot(
            lengths, values.mean(0), "o-", color=color, label=label, markersize=3
        )
        axes[0].fill_between(
            lengths, values.min(0), values.max(0), color=color, alpha=0.15
        )
    axes[0].plot([0, 150], [0, 150], "--", color="0.6", linewidth=0.8)
    axes[0].set(
        xlabel="Nominal weak length (nt)",
        ylabel="Mean prediction (nt)",
        title="a  Length prediction",
    )
    axes[0].legend(fontsize=7)
    positives = [row for row in paired if row["nominal_length_nt"] > 0]
    x = np.array([row["random_mean_drop_nt"] for row in positives])
    y = np.array([row["strongest_drop_nt"] for row in positives])
    axes[1].scatter(x, y, color="#405D9B", s=19)
    low, high = (
        min(float(x.min()), float(y.min()), 0),
        max(float(x.max()), float(y.max()), 1),
    )
    axes[1].plot([low, high], [low, high], "--", color="0.6", linewidth=0.8)
    axes[1].set(
        xlabel="Random-window length drop (nt)",
        ylabel="Selected-window length drop (nt)",
        title=f"b  Equal-width occlusion (n={len(x)})",
    )
    first_seed = seeds[0]
    for length in lengths:
        values = [
            float(row["gate_ge_half_fraction"])
            for row in predictions
            if row["model"] == "weak_region"
            and int(row["seed"]) == first_seed
            and float(row["training_length_nt"]) == length
        ]
        axes[2].scatter(
            length + np.linspace(-2, 2, len(values)),
            values,
            s=13,
            color="#405D9B",
            alpha=0.65,
        )
    axes[2].set(
        xlabel="Nominal weak length (nt)",
        ylabel="Read fraction with gate >= 0.5",
        ylim=(-0.03, 1.03),
        title="c  Gate spread (first seed)",
    )
    fig.suptitle(
        "Complete-read weak localization: diagnostic evidence only", fontsize=10
    )
    export(fig, "localization_summary")
    # One pre-specified example per group, with all seeds visible.
    fig, axes = plt.subplots(4, 2, figsize=(8, 8), layout="constrained")
    for axis, length in zip(axes.flat, lengths, strict=False):
        read_id = next(
            row["read_id"]
            for row in predictions
            if row["model"] == "weak_region"
            and float(row["training_length_nt"]) == length
        )
        for seed, rows in sorted(maps[read_id].items()):
            ordered = sorted(rows, key=lambda row: int(row["start_sample"]))
            axis.plot(
                [int(row["start_sample"]) for row in ordered],
                [float(row["gate"]) for row in ordered],
                linewidth=0.8,
                alpha=0.8,
                label=str(seed),
            )
        axis.axhline(0.5, color="0.6", linestyle="--", linewidth=0.6)
        axis.set(
            title=f"Nominal {length:g} nt (weak label)",
            xlabel="Raw sample position",
            ylabel="Soft gate",
            ylim=(-0.03, 1.03),
        )
    axes.flat[-1].axis("off")
    axes.flat[0].legend(fontsize=6)
    fig.suptitle("Fixed examples across seeds; no boundary ground truth", fontsize=11)
    export(fig, "gate_examples")
    analysis = {
        "positive_occlusion_reads": len(positives),
        "positive_mean_paired_excess_drop_nt": float(
            np.mean([row["paired_excess_drop_nt"] for row in positives])
        ),
        "positive_selected_drop_gt_random_fraction": float(
            np.mean([row["paired_excess_drop_nt"] > 0 for row in positives])
        ),
        "mean_tiling_length_change_nt": float(
            np.mean([float(row["absolute_length_change_nt"]) for row in stability])
        ),
        "mean_tiling_gate_change": float(
            np.mean([float(row["gate_mean_absolute_change"]) for row in stability])
        ),
        "cross_seed_mean_strongest_window_iou": float(
            np.mean([row["strongest_window_iou"] for row in spatial])
        )
        if spatial
        else None,
        "models": summary["models"],
        "interpretation": (
            "No boundary truth; even favorable occlusion cannot establish "
            "biological localization. Read fraction, cross-seed agreement and "
            "weak-label deviations must be interpreted together."
        ),
    }
    (destination / "analysis_summary.json").write_text(
        json.dumps(analysis, indent=2, allow_nan=False) + "\n"
    )
    (destination / "QA.md").write_text(
        "# Diagnostic figure QA\n\nPython-only PNG/SVG/PDF; source TSVs retained. "
        "Actual nt spacing; only polyA/zero shown. No confidence intervals or "
        "biological replicate claims; seed ranges are labelled. Raw occlusion "
        "controls use the same width. No boundary ground truth plotted.\n"
    )
    print(json.dumps(analysis, indent=2))


if __name__ == "__main__":
    main()

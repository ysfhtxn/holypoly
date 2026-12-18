"""Plot nominal-label diagnostic comparisons with explicit confounding controls."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from probe_head_windows import table

ROOT = Path(__file__).resolve().parent
NAMES = ("A_duration", "B_duration_head", "C_duration_head_ratio")
COLORS = ("#7D8794", "#547EA5", "#228C83")
LABELS = ("A: duration", "B: + head", "C: + ratios")


def main() -> None:
    """Export two traceable report figures; never overwrite earlier plots."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--figures-dir", type=Path)
    args = parser.parse_args()
    output = args.audit_dir.resolve()
    if not output.is_relative_to(ROOT / "outputs"):
        raise ValueError("all plot artifacts must remain in diagnostics")
    os.environ["MPLCONFIGDIR"] = str(output / "cache/matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    figures = (args.figures_dir or output / "figures").resolve()
    if not figures.is_relative_to(output):
        raise ValueError("figures must remain within this experiment directory")
    figures.mkdir(exist_ok=False)
    summary = json.loads((output / "ablation_summary.json").read_text())
    grouped = table(output / "ablation_by_length.tsv")
    shuffled = table(output / "within_nominal_shuffle.tsv")
    predictions = table(output / "ablation_predictions.tsv")
    length_values = sorted({float(r["nominal_length_nt"]) for r in predictions})
    validation = summary["validation_metrics"]
    mean_errors = [
        validation[name]["mean_absolute_nominal_deviation_nt"] for name in NAMES
    ]
    intervals = np.asarray(
        [validation[name]["deviation_read_bootstrap_95ci_nt"] for name in NAMES]
    )
    mean_errors_array = np.asarray(mean_errors)
    export_log = []

    def export(fig, stem):
        """Save identical figure geometry to vector formats and a PNG preview."""
        fig.canvas.draw()
        for suffix in ("png", "svg", "pdf"):
            destination = figures / f"{stem}.{suffix}"
            fig.savefig(destination, dpi=220, facecolor="white")
            export_log.append(
                {"file": destination.name, "bytes": destination.stat().st_size}
            )
        plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(9.4, 7.0))
    fig.subplots_adjust(
        left=0.09, right=0.98, top=0.87, bottom=0.17, hspace=0.55, wspace=0.32
    )
    fig.suptitle(
        "Head timing improves nominal-length agreement; limits remain",
        fontsize=11,
        y=0.97,
    )
    fig.text(
        0.5,
        0.925,
        f"polyA constructs + 0 nt negatives | train n={summary['train_rows']:,}; "
        f"validation n={summary['validation_rows']:,}",
        ha="center",
    )
    ax = axes[0, 0]
    ax.bar(range(3), mean_errors, color=COLORS, width=0.58)
    ax.errorbar(
        range(3),
        mean_errors,
        yerr=np.vstack(
            (mean_errors_array - intervals[:, 0], intervals[:, 1] - mean_errors_array)
        ),
        fmt="none",
        color="#333333",
        capsize=3,
        linewidth=0.8,
    )
    for position, value in enumerate(mean_errors):
        ax.text(position, intervals[position, 1] + 0.8, f"{value:.2f}", ha="center")
    ax.set_xticks(range(3), ["A\nDuration", "B\n+ head", "C\n+ ratios"])
    ax.set_ylim(0, max(mean_errors) * 1.28)
    ax.set_ylabel("Mean absolute deviation\nfrom nominal (nt)")
    ax.set_title("Same estimator, additional timing features", loc="left")
    ax = axes[0, 1]
    ax.plot(
        [0, 150],
        [0, 150],
        color="#B5B5B5",
        linestyle="--",
        linewidth=1,
        label="Nominal agreement",
    )
    for name, color, label in zip(NAMES, COLORS, LABELS, strict=True):
        subset = sorted(
            [r for r in grouped if r["model"] == name],
            key=lambda r: float(r["nominal_length_nt"]),
        )
        ax.plot(
            length_values,
            [float(r["mean_prediction_nt"]) for r in subset],
            marker="o",
            markersize=3,
            linewidth=1.3,
            color=color,
            label=label,
        )
    ax.set_xticks(length_values)
    ax.set_xlabel("Construct nominal length (nt)")
    ax.set_ylabel("Mean prediction (nt)")
    ax.set_title("60/80 inversion and long-length bias", loc="left")
    ax.legend(fontsize=7, loc="upper left")
    ax = axes[1, 0]
    for name, color, label in zip(NAMES, COLORS, LABELS, strict=True):
        subset = sorted(
            [r for r in grouped if r["model"] == name],
            key=lambda r: float(r["nominal_length_nt"]),
        )
        ax.plot(
            length_values,
            [100 * float(r["within_10nt_nominal_fraction"]) for r in subset],
            marker="o",
            markersize=3,
            linewidth=1.3,
            color=color,
            label=label,
        )
    ax.set_ylim(-2, 102)
    ax.set_xticks(length_values)
    ax.set_xlabel("Construct nominal length (nt)")
    ax.set_ylabel("Within 10 nt of nominal (%)")
    ax.set_title("Improvement is not uniform; 0 nt unresolved", loc="left")
    ax = axes[1, 1]
    shuffle_values = np.asarray(
        [
            float(r["mean_absolute_nominal_deviation_nt"])
            for r in shuffled
            if r["model"] == NAMES[2] and r["nominal_length_nt"] == "all"
        ]
    )
    control = validation["control_head_only"]["mean_absolute_nominal_deviation_nt"]
    heights = [
        mean_errors[0],
        mean_errors[2],
        float(np.median(shuffle_values)),
        control,
    ]
    ax.bar(
        range(4),
        heights,
        color=[COLORS[0], COLORS[2], "#D9A45E", "#AE9BBC"],
        width=0.58,
    )
    rng = np.random.default_rng(20260923)
    ax.scatter(
        2 + rng.uniform(-0.11, 0.11, len(shuffle_values)),
        shuffle_values,
        color="#765727",
        s=7,
        alpha=0.55,
        zorder=3,
    )
    low, high = np.quantile(shuffle_values, [0.025, 0.975])
    ax.errorbar(
        [2],
        [heights[2]],
        yerr=[[heights[2] - low], [high - heights[2]]],
        color="#333333",
        fmt="none",
        capsize=3,
    )
    for position, value in enumerate(heights):
        ax.text(
            position,
            max(value, high if position == 2 else value) + 1.0,
            f"{value:.2f}",
            ha="center",
        )
    ax.set_xticks(range(4), ["A", "C\nPaired", "C\nShuffled", "Head\nonly"])
    ax.set_ylim(0, max(heights) * 1.2)
    ax.set_ylabel("Mean absolute deviation\nfrom nominal (nt)")
    ax.set_title("Pairing matters; group-level cues persist", loc="left")
    for label, ax in zip("abcd", axes.ravel(), strict=True):
        ax.text(
            -0.18, 1.08, label, transform=ax.transAxes, fontweight="bold", fontsize=11
        )
    fig.text(
        0.09,
        0.075,
        "Construct weak labels, not per-read truth. "
        "a: 95% stratified read-bootstrap CI (1,000 resamples).",
        fontsize=7,
    )
    fig.text(
        0.09,
        0.05,
        "d: 50 within-nominal-group shuffles; points are shuffle runs, "
        "whisker is their 2.5–97.5% range.",
        fontsize=7,
    )
    fig.text(
        0.09,
        0.025,
        "Diagnostic validation only; no test evaluation, neural model update "
        "or independent biological replicates.",
        fontsize=7,
    )
    export(fig, "01_feature_ablation_summary")

    fig, axes = plt.subplots(1, 3, figsize=(11, 4.7), sharey=True)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.81, bottom=0.27, wspace=0.15)
    nominal = np.asarray([float(r["nominal_length_nt"]) for r in predictions])
    counts = [int(np.sum(nominal == length)) for length in length_values]
    for ax, name, color, label in zip(axes, NAMES, COLORS, LABELS, strict=True):
        values = np.asarray([float(r[name]) for r in predictions])
        boxes = [values[nominal == length] for length in length_values]
        ax.boxplot(
            boxes,
            positions=length_values,
            widths=8,
            whis=(5, 95),
            showfliers=False,
            manage_ticks=False,
            patch_artist=True,
            boxprops={"facecolor": color, "alpha": 0.45},
            medianprops={"color": "#202020", "linewidth": 1.1},
            whiskerprops={"color": color},
            capprops={"color": color},
        )
        ax.plot([0, 150], [0, 150], "--", color="#AFAFAF", linewidth=0.9)
        ax.set_xticks(
            length_values,
            [
                f"{length:g}\n{count}"
                for length, count in zip(length_values, counts, strict=True)
            ],
            fontsize=7,
        )
        ax.set_xlim(-10, 160)
        ax.set_ylim(bottom=-4)
        ax.set_title(label, color=color, fontweight="bold")
        ax.set_xlabel("Nominal length (nt)")
    axes[0].set_ylabel("Predicted length (nt)")
    fig.suptitle(
        "Validation prediction distributions: polyA constructs and 0 nt negatives",
        fontsize=11,
        y=0.96,
    )
    fig.text(
        0.065,
        0.08,
        "Boxes: IQR and median; whiskers: 5–95%. Outliers omitted from drawing "
        "only; all reads included in reported metrics.",
        fontsize=7,
    )
    fig.text(
        0.065,
        0.035,
        "Second tick row: read count. Numeric nt spacing is preserved. "
        "Dashed line: nominal agreement, not per-read truth.",
        fontsize=7,
    )
    export(fig, "02_prediction_distributions")
    with (figures / "export_log.json").open("x") as stream:
        json.dump(export_log, stream, indent=2)
        stream.write("\n")
    print(json.dumps({"figures": str(figures), "exports": len(export_log)}))


if __name__ == "__main__":
    main()

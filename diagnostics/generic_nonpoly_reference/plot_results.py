"""Plot fixed-cohort timing gains, reference coverage and pairing controls."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from common import output_path, save_json, table

ORDER = ("A_duration", "D_quality_only", "B_generic_reference", "C_generic_ratio")
COLORS = ("#818B97", "#A393B5", "#537EA5", "#278D83")
LABELS = ("A: duration", "D: + QC", "B: + timing", "C: + ratio")


def main() -> None:
    """Create one self-contained report figure without altering fitted results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=20260923)
    parser.add_argument("--figures-name", default="figures")
    args = parser.parse_args()
    output = output_path(args.audit_dir)
    figures = output_path(output / args.figures_name)
    if not figures.is_relative_to(output) or figures == output:
        raise ValueError("figures must be below this run's analysis directory")
    os.environ["MPLCONFIGDIR"] = str(output / "cache/matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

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
    fitted = output / f"fit-seed-{args.seed}"
    summary = json.loads((fitted / "summary.json").read_text())
    coverage = [
        row for row in table(output / "coverage.tsv") if row["split"] == "validation"
    ]
    coverage.sort(key=lambda row: float(row["nominal_length_nt"]))
    lengths = np.asarray([float(row["nominal_length_nt"]) for row in coverage])
    grouped = table(fitted / "by_length.tsv")
    shuffled = table(fitted / "within_group_shuffle.tsv")
    values = summary["validation_metrics"]
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.8))
    fig.subplots_adjust(
        left=0.09, right=0.98, top=0.86, bottom=0.17, wspace=0.34, hspace=0.53
    )
    fig.suptitle(
        "Generic timing reference: partial gains and limited coverage",
        fontsize=12,
        y=0.975,
    )
    fig.text(
        0.5,
        0.932,
        f"polyA constructs + 0 nt negatives | train n={summary['train_rows']:,}; "
        f"validation n={summary['validation_rows']:,}",
        ha="center",
    )
    ax = axes[0, 0]
    heights = np.asarray(
        [values[name]["mean_absolute_nominal_deviation_nt"] for name in ORDER]
    )
    ci = np.asarray(
        [values[name]["deviation_read_bootstrap_95ci_nt"] for name in ORDER]
    )
    ax.bar(range(4), heights, color=COLORS, width=0.62)
    ax.errorbar(
        range(4),
        heights,
        yerr=np.vstack((heights - ci[:, 0], ci[:, 1] - heights)),
        fmt="none",
        capsize=3,
        color="#333333",
        linewidth=0.8,
    )
    for index, height in enumerate(heights):
        ax.text(index, ci[index, 1] + 0.6, f"{height:.2f}", ha="center")
    ax.set_xticks(range(4), ["A\nDuration", "D\n+ QC", "B\n+ timing", "C\n+ ratio"])
    ax.set_ylabel("Mean absolute deviation\nfrom nominal (nt)")
    ax.set_title("Timing contributes beyond QC information", loc="left")
    ax.set_ylim(0, 32)
    ax = axes[0, 1]
    totals = np.asarray([int(row["reads"]) for row in coverage])
    ok = np.asarray([int(row["reference_available"]) for row in coverage])
    no_candidate = np.asarray(
        [json.loads(row["status_counts"]).get("no_candidate", 0) for row in coverage]
    )
    ambiguous = totals - ok - no_candidate
    base = np.zeros(len(totals))
    for count, color, label in zip(
        (ok, no_candidate, ambiguous),
        (COLORS[3], "#DCE0E4", "#D4AB74"),
        ("Available", "No candidate", "Ambiguous"),
        strict=True,
    ):
        percentage = 100 * count / totals
        ax.bar(lengths, percentage, bottom=base, width=9, color=color, label=label)
        base += percentage
    for length, count, total in zip(lengths, ok, totals, strict=True):
        ax.text(length, 103, f"{count}\n/{total}", ha="center", fontsize=6.5)
    ax.set_ylim(0, 116)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xticks(lengths)
    ax.set_xlabel("Construct nominal length (nt)")
    ax.set_ylabel("Validation reads (%)")
    ax.set_title("Available reference / all reads in each group", loc="left")
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.14),
        ncol=3,
        fontsize=7,
        handlelength=1,
        columnspacing=1,
    )
    ax = axes[1, 0]
    ax.plot(
        [0, 150],
        [0, 150],
        "--",
        color="#B0B0B0",
        linewidth=1,
        label="Nominal agreement",
    )
    for name, color, label in zip(ORDER, COLORS, LABELS, strict=True):
        rows = sorted(
            [row for row in grouped if row["model"] == name],
            key=lambda row: float(row["nominal_length_nt"]),
        )
        ax.plot(
            lengths,
            [float(row["mean_prediction_nt"]) for row in rows],
            marker="o",
            markersize=3,
            linewidth=1.2,
            color=color,
            label=label,
        )
    ax.set_xticks(lengths)
    ax.set_ylim(-3, 159)
    ax.set_xlabel("Construct nominal length (nt)")
    ax.set_ylabel("Mean prediction (nt)")
    ax.set_title("60/80 ordering improves; 0 and 150 nt persist", loc="left")
    ax.legend(loc="upper left", fontsize=6.5, ncol=2, columnspacing=0.9)
    ax = axes[1, 1]
    names = ORDER[2:]
    arrays = [
        np.asarray(
            [
                float(row["mean_absolute_nominal_deviation_nt"])
                for row in shuffled
                if row["model"] == name and row["nominal_length_nt"] == "all"
            ]
        )
        for name in names
    ]
    boxes = ax.boxplot(
        arrays,
        positions=[0, 1],
        widths=0.35,
        whis=(2.5, 97.5),
        showfliers=False,
        patch_artist=True,
        medianprops={"color": "#222222"},
    )
    for patch, color in zip(boxes["boxes"], COLORS[2:], strict=True):
        patch.set_facecolor(color)
        patch.set_alpha(0.35)
    rng = np.random.default_rng(args.seed)
    for index, (name, array, color) in enumerate(
        zip(names, arrays, COLORS[2:], strict=True)
    ):
        ax.scatter(
            index + rng.uniform(-0.09, 0.09, len(array)),
            array,
            s=5,
            color=color,
            alpha=0.4,
        )
        paired = values[name]["mean_absolute_nominal_deviation_nt"]
        ax.scatter(
            [index],
            [paired],
            marker="D",
            color=color,
            edgecolor="#333333",
            s=36,
            zorder=4,
        )
        ax.text(index, paired - 0.28, f"Paired {paired:.2f}", ha="center", fontsize=7)
        ax.text(
            index,
            np.quantile(array, 0.975) + 0.1,
            f"Shuffled {np.median(array):.2f}",
            ha="center",
            fontsize=7,
        )
    ax.axhline(heights[1], color=COLORS[1], linestyle="--", linewidth=1)
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(21.2, 25.6)
    ax.set_xticks([0, 1], ["B: generic timing", "C: + ratio"])
    ax.set_ylabel("Mean absolute deviation\nfrom nominal (nt)")
    ax.set_title("Read pairing helps within QC / nominal strata", loc="left")
    ax.legend(
        handles=[
            Line2D(
                [], [], marker="D", color="#444444", linestyle="none", label="Paired"
            ),
            Patch(facecolor="#999999", alpha=0.4, label="50 shuffles"),
            Line2D([], [], color=COLORS[1], linestyle="--", label="D: QC control"),
        ],
        loc="upper center",
        fontsize=6.5,
        ncol=3,
        columnspacing=1,
    )
    for label, ax in zip("abcd", axes.ravel(), strict=True):
        ax.text(
            -0.17, 1.08, label, transform=ax.transAxes, fontweight="bold", fontsize=12
        )
    footnotes = [
        "Construct weak labels, not per-read truth. "
        "a: 95% stratified read-bootstrap CI (1,000 resamples).",
        "d: boxes = IQR / median; whiskers = 2.5–97.5% of 50 shuffles, "
        "not confidence intervals.",
        "Fixed old candidate durations; reused diagnostic validation. "
        "No test evaluation or neural model update.",
    ]
    for index, note in enumerate(footnotes):
        fig.text(0.09, 0.09 - index * 0.027, note, fontsize=7)
    figures.mkdir(exist_ok=False)
    exported = []
    fig.canvas.draw()
    for suffix in ("png", "svg", "pdf"):
        path = figures / f"generic_reference_summary.{suffix}"
        fig.savefig(path, dpi=220, facecolor="white")
        exported.append({"file": path.name, "bytes": path.stat().st_size})
    plt.close(fig)
    save_json(figures / "export_log.json", {"files": exported})
    print(json.dumps({"figures": str(figures)}))


if __name__ == "__main__":
    main()

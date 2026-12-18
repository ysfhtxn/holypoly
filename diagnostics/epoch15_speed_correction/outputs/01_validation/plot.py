"""Plot compact validation diagnostics, with no raw signals or read identifiers."""

import csv
import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RUN, OUT = sys.argv[1], Path(sys.argv[2]).resolve(strict=True)
assert (
    OUT.parent
    == Path(os.environ["HOLYPOLY_WORK_ROOT"]).resolve(strict=True)
    / "results/training_evaluation"
)
assert RUN == json.loads((OUT / "provenance.json").read_text())["run"]
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.family": "DejaVu Sans",
        "axes.titleweight": "bold",
        "pdf.fonttype": 42,
    }
)
BLUE = "#14657C"
ORANGE = "#B74728"
GREEN = "#018565"
GRAY = "#445566"
PALE = "#e5edf0"
NAMES = {
    "original": "Original",
    "selected_head": "Selected, head only",
    "nearest2": "Nearest two",
    "all_head": "All head windows",
    "blend": "Equal blend",
    "adaptive": "Adaptive blend",
    "half": "Half correction",
    "stable": "Reliability shrinkage",
    "constant": "Constant",
}


def load(name):
    """Read one summary."""
    with (OUT / (name + ".tsv")).open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def output(fig, name):
    """Export print and screen versions."""
    for extension in ("png", "pdf"):
        path = OUT / (name + "." + extension)
        assert not path.exists()
        fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def effects():
    """Paired changes vs original with 95% percentile bootstrap intervals."""
    data = load("paired_ci")
    fig, axes = plt.subplots(2, 2, figsize=(12.3, 8.3))
    names = list(NAMES)[1:]
    for k, group in enumerate(["positive", "150"]):
        for j, (metric, sign, title) in enumerate(
            [
                ("mae", -1, "Decrease in MAE (nt)"),
                ("within10", 100, "Gain within ±10 nt (percentage points)"),
            ]
        ):
            ax = axes[k, j]
            sub = {
                r["method"]: r
                for r in data
                if r["group"] == group and r["metric"] == metric
            }
            for i, name in enumerate(names):
                v = sub[name]
                d, lo, hi = [float(v[t]) * sign for t in ("delta", "lo", "hi")]
                col = BLUE if min(lo, hi) > 0 else ORANGE if max(lo, hi) < 0 else GRAY
                ax.plot([lo, hi], [i, i], lw=2, color=col)
                ax.scatter(d, i, color=col, s=34, zorder=3)
            ax.set_yticks(
                range(len(names)), [NAMES[n] for n in names] if j == 0 else []
            )
            ax.invert_yaxis()
            ax.axvline(0, c="#879CAA", lw=0.9, ls="--")
            ax.grid(axis="x", color=PALE)
            ax.set_axisbelow(True)
            ax.set_title(
                ("Positive reads" if k == 0 else "150 nt") + "  ·  " + title,
                loc="left",
                fontsize=11,
            )
    fig.suptitle(
        "Speed correction at fixed gate and rate",
        x=0.04,
        ha="left",
        fontsize=17,
        fontweight="bold",
    )
    fig.text(
        0.04,
        0.013,
        "Validation only   /   Construct labels   /   Right = better than original   /   95% paired read bootstrap intervals, 2,000 draws",
        color=GRAY,
    )
    fig.tight_layout(rect=[0.02, 0.046, 1, 0.97], w_pad=2, h_pad=2.1)
    output(fig, "speed_effects")


def integrals():
    """Show slope, regional signal and ordered additive contrast."""
    raw = load("reads")
    f = [r for r in raw if r["target"] == "150"]
    s = np.array([float(v["s_local"]) for v in f])
    y = np.array([float(v["y_original"]) for v in f])
    fig, axs = plt.subplots(2, 2, figsize=(12.2, 8.5))
    ax = axs[0, 0]
    ax.scatter(s, y, alpha=0.32, c=BLUE, s=10, edgecolors="none", rasterized=True)
    ax.axhline(150, color=GRAY, ls="--", lw=1)
    ax.set_xlabel("Original samples / nt (larger = slower)")
    ax.set_ylabel("Prediction (nt)")
    ax.set_title("a   Original predictions, 150 nt", loc="left")
    ax = axs[0, 1]
    speeds = load("speed_quartiles")
    for method, color in [
        ("original", BLUE),
        ("all_head", GREEN),
        ("half", ORANGE),
        ("stable", GRAY),
    ]:
        vals = [r for r in speeds if r["group"] == "150" and r["method"] == method]
        ax.plot(
            range(1, 5),
            [float(r["bias"]) for r in vals],
            marker="o",
            color=color,
            label=NAMES[method],
        )
    ax.set_xticks(range(1, 5), ["Q1 · fast", "Q2", "Q3", "Q4 · slow"])
    ax.set_ylabel("Mean signed deviation (nt)")
    ax.axhline(0, ls="--", lw=1, color=GRAY)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.set_title("b   Original speed quartiles, 150 nt", loc="left")
    tab = load("matched_contrasts")
    pairs = [
        r for r in tab if r["group"] in ["60", "100", "150"] and r["side"] == "under"
    ]
    axis = np.arange(len(pairs))
    for j, (colset, title) in enumerate(
        [
            (
                [
                    ("duration_nt", "Duration", BLUE),
                    ("gate_delta_nt", "Gate", GREEN),
                    ("rate_delta_nt", "Rate", ORANGE),
                ],
                "c   Duration → gate → rate",
            ),
            (
                [
                    ("inside_nt", "Inside QC", BLUE),
                    ("outside_nt", "Outside QC", ORANGE),
                ],
                "d   Contribution by signal region",
            ),
        ]
    ):
        ax = axs[1, j]
        for z, (field, txt, color) in enumerate(colset):
            off = (z - (len(colset) - 1) / 2) * 0.22
            ax.bar(
                axis + off,
                [float(r["d_" + field]) for r in pairs],
                width=0.2,
                label=txt,
                color=color,
            )
        ax.axhline(0, color=GRAY, lw=0.8)
        ax.set_xticks(axis, [r["group"] + " nt\n" + r["n"] + " pairs" for r in pairs])
        ax.set_title(title, loc="left")
        ax.set_ylabel("Mean paired difference (nt)")
        ax.margins(y=0.25)
        ax.legend(frameon=False, fontsize=9, ncol=3, loc="lower left")
    for ax in axs.flat:
        ax.grid(axis="y", color=PALE)
        ax.set_axisbelow(True)
    fig.suptitle(
        "Speed dependence and frame contributions",
        x=0.04,
        ha="left",
        fontsize=17,
        fontweight="bold",
    )
    fig.text(
        0.04,
        0.01,
        "Validation   /   c–d compare underestimates >10 nt with ±10 nt controls, matched on file, nominal length and speed (≤2%). QC boundaries are provisional.",
        color=GRAY,
        fontsize=9,
    )
    fig.tight_layout(rect=[0.02, 0.044, 1, 0.975], w_pad=2.1, h_pad=2.5)
    output(fig, "integral_contrasts")


if __name__ == "__main__":
    effects()
    integrals()

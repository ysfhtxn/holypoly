"""Independent algebra checks and paired differences for the two shortlist entries."""

import csv
import json
import sys
import os
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import matplotlib.pyplot as plt

dest = Path(sys.argv[1]).resolve(strict=True)
assert (
    dest.parent
    == Path(os.environ["HOLYPOLY_WORK_ROOT"]).resolve(strict=True)
    / "results/training_evaluation"
)
info = json.loads((dest / "provenance.json").read_text())
with (dest / "reads.tsv").open() as stream:
    table = list(csv.DictReader(stream, delimiter="\t"))
with np.load(dest / "frames.npz", allow_pickle=False) as data:
    p = data["gate"].astype(float)
    r = data["rate"].astype(float)
    offsets = data["offsets"]
assert len(table) == len(offsets) - 1 == 6996


def column(name):
    """Extract one diagnostic column."""
    return np.array([float(t[name]) for t in table])


target = column("target")
read_units = np.add.reduceat(p * r, offsets[:-1]) * info["head"]["poly_stride"]
methods = json.loads((dest / "analysis_check.json").read_text())["speed_methods"]
max_error = max(
    np.max(abs(read_units / column("s_" + n) - column("y_" + n))) for n in methods
)
assert max_error < 0.001
assert np.array_equal(np.diff(offsets), column("valid_frames"))
y = column("y_original")
assert (
    np.max(
        abs(
            y
            - column("duration_nt")
            - column("gate_delta_nt")
            - column("rate_delta_nt")
        )
    )
    < 0.001
)
rng = np.random.default_rng(20261215)
rows = []
for group, index in [("positive", target > 0), ("150", target == 150)]:
    idx = rng.integers(index.sum(), size=(2000, index.sum()), dtype=np.int32)
    a, b = [abs(column("y_" + n) - target)[index] for n in ("half", "stable")]
    for name, delta in [("mae", b - a), ("within10", 1.0 * (b <= 10) - (a <= 10))]:
        lo, hi = np.percentile(delta[idx].mean(1), [2.5, 97.5])
        rows.append(
            dict(group=group, stable_minus_half=name, delta=delta.mean(), lo=lo, hi=hi)
        )
with (dest / "shortlist_check.json").open("x") as f:
    json.dump(
        dict(
            contrasts=rows,
            max_replay_error=max_error,
            utc=datetime.now(timezone.utc).isoformat(),
        ),
        f,
        indent=2,
    )
print("Independent replay", max_error, rows)
fig, axes = plt.subplots(
    1, 2, figsize=(12, 5.1), gridspec_kw={"width_ratios": [1.6, 1]}
)
lengths = np.unique(target)
for ax, mode in zip(axes, ["nominal", "speed"]):
    ax.axhspan(-10, 10, color="#EEF3E7", zorder=0)
    ax.axhline(0, color="#687588", lw=1, ls="--")
    if mode == "nominal":
        positions = lengths
        labs = [str(int(t)) for t in lengths]
        masks = [target == t for t in lengths]
        width = 4.5
        ax.set_title("a   All validation groups", loc="left", weight="bold")
        ax.set_xlabel("Nominal length (nt)")
        ax.set_ylabel("Prediction minus nominal length (nt)")
        ax.set_xlim(-11, 161)
    else:
        positions = np.arange(4)
        labs = ["Q1 · fast", "Q2", "Q3", "Q4 · slow"]
        masks = [
            (target == 150)
            & np.array([t["speed_group"] == "Q" + str(i) for t in table])
            for i in range(1, 5)
        ]
        width = 0.22
        ax.set_title("b   150 nt by original speed", loc="left", weight="bold")
        ax.set_xlabel("Samples per nt, increasing")
    for shift, method, color, txt in [
        (-1, "original", "#B74728", "Original"),
        (0, "half", "#14657C", "Half correction"),
        (1, "stable", "#018565", "Reliability shrinkage"),
    ]:
        err = column("y_" + method) - target
        x = positions + shift * width
        q = np.array(
            [np.percentile(err[mask], [5, 25, 50, 75, 95]) for mask in masks]
        ).T
        ax.vlines(x, q[0], q[4], lw=1, color=color)
        ax.vlines(x, q[1], q[3], lw=5, color=color)
        ax.scatter(
            x, q[2], s=25, c=color, edgecolors="white", lw=0.8, label=txt, zorder=4
        )
    ax.set_xticks(positions, labs)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylim(-78, 68)
    ax.grid(axis="y", color="#e2e8ed", lw=0.6)
    ax.set_axisbelow(True)
fig.suptitle(
    "Read-to-read spread after speed correction",
    weight="bold",
    x=0.04,
    ha="left",
    fontsize=17,
)
fig.legend(
    *axes[0].get_legend_handles_labels(),
    loc="upper left",
    bbox_to_anchor=(0.03, 0.923),
    ncol=3,
    frameon=False,
)
fig.text(
    0.04,
    0.015,
    "Dot = median   /   Thick line = middle 50%   /   Thin line = 5th–95th percentiles   /   Shading = ±10 nt   /   Construct labels, not per-read truth",
    fontsize=9,
    color="#445566",
)
fig.tight_layout(rect=[0.015, 0.04, 1, 0.87], w_pad=2)
for ext in ("pdf", "png"):
    path = dest / ("dispersion." + ext)
    assert not path.exists()
    fig.savefig(path, dpi=170, bbox_inches="tight")

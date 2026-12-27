"""Render retained Gate frames in the project's Matplotlib environment."""

import csv
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure


def render(path, output):
    """Plot each paired read in both models using a shared order and color scale."""
    records = {}
    with path.open() as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            model, uid = row["model"], row["read_id"]
            key = (model, uid)
            if key not in records:
                records[key] = (
                    int(float(row["nominal_length_nt"])),
                    int(row["cut_frame"]),
                    np.full((3, 400), np.nan),
                )
            values = records[key][2]
            frame = int(row["frame"])
            values[:, frame] = [
                float(row[k]) for k in ("short_gate", "long_gate", "gate_drop")
            ]
    ids = sorted(
        [uid for model, uid in records if model == "c2"],
        key=lambda uid: records["c2", uid][:2],
    )
    cuts = np.array([records["c2", uid][1] for uid in ids])
    lengths = np.array([records["c2", uid][0] for uid in ids])
    fig = Figure(figsize=(14, 7.6), facecolor="white")
    axes = fig.subplots(2, 3, sharex=True, sharey=True)
    fig.subplots_adjust(
        left=0.08, right=0.965, bottom=0.20, top=0.84, wspace=0.11, hspace=0.22
    )
    fig.text(
        0.08,
        0.941,
        "Where does the Gate change after a 100-frame extension?",
        fontsize=19,
        weight="bold",
        color="#162c42",
    )
    fig.text(
        0.08,
        0.897,
        f"{len(ids)} validation reads per model  /  Inserted frames omitted  /  "
        "Black dots mark the insertion cut  /  Red indicates a drop in Gate",
        fontsize=10,
    )
    for i, tag in enumerate(("c2", "c5")):
        values = np.stack([records[tag, uid][2] for uid in ids])
        for j, title in enumerate(
            ("400-frame input", "500-frame input, aligned", "Gate drop  (short − long)")
        ):
            ax = axes[i, j]
            cmap = mpl.colormaps["viridis" if j < 2 else "RdBu_r"].with_extremes(
                bad="#eeeeee"
            )
            im = ax.imshow(
                values[:, j],
                aspect="auto",
                interpolation="nearest",
                vmin=0 if j < 2 else -1,
                vmax=1,
                cmap=cmap,
            )
            ax.scatter(
                cuts - 0.5,
                np.arange(len(ids)),
                color="#142135",
                s=8,
                edgecolor="white",
                linewidth=0.4,
            )
            ax.set_xticks([0, 100, 200, 300, 399])
            boundaries = np.r_[0, np.flatnonzero(np.diff(lengths)) + 1, len(ids)]
            ax.set_yticks(
                (boundaries[:-1] + boundaries[1:] - 1) / 2,
                labels=[f"{lengths[k]} nt" for k in boundaries[:-1]],
            )
            for b in boundaries[1:-1]:
                ax.axhline(b - 0.5, color="#ffffff", lw=0.8)
            ax.tick_params(length=0, pad=5, labelsize=9)
            for spine in ax.spines.values():
                spine.set_visible(False)
            if not i:
                ax.set_title(title, fontsize=12, pad=9)
            if not j:
                ax.set_ylabel(tag.upper(), fontsize=13, weight="bold")
            if i == 1 and j in (1, 2):
                cax = fig.add_axes(
                    [0.18, 0.078, 0.36, 0.018]
                    if j == 1
                    else [0.70, 0.078, 0.236, 0.018]
                )
                bar = fig.colorbar(im, cax=cax, orientation="horizontal")
                bar.set_label(
                    "Gate probability" if j == 1 else "Probability difference",
                    fontsize=9,
                )
                bar.ax.tick_params(labelsize=8)
    fig.text(
        0.52,
        0.134,
        "Frame in the shorter edited signal (0-based)",
        ha="center",
        fontsize=10,
    )
    fig.savefig(output, format="png", dpi=180)


if __name__ == "__main__":
    render(Path(sys.argv[1]) / "p0_frames.tsv", sys.stdout.buffer)

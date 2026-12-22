"""Render a seven-track, raw-coordinate PDF using the parent Matplotlib environment."""

import csv
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator

INK = "#18304a"
GRAY = "#506577"
TEAL = "#06786a"
BLUE = "#245eaa"
AMBER = "#b45718"
PURPLE = "#80418e"
plt.rcParams.update(
    {
        "font.size": 9,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#acbac7",
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
    }
)


def rows(path):
    """Read only the tables in this external diagnostic directory."""
    with Path(path).open() as f:
        yield from csv.DictReader(f, delimiter="\t")


def one_page(row, review, signal, g, r, events, plan):
    """Plot only one candidate, preserving the full mass of a short last frame."""

    def number(key):
        """Parse a TSV measurement with explicit missing evidence."""
        return float(row[key]) if row[key] != "NA" else np.nan

    start, end = int(row["chunk_start_sample"]), int(row["chunk_end_sample"])
    head = plan["model_config"]
    alpha = number("alpha")
    nt = number("nominal_length_nt")
    x = np.r_[np.arange(start, end, head["poly_stride"]), end]
    y = g * r * number("nt_per_unit")
    fig, axes = plt.subplots(
        7,
        1,
        figsize=(12, 10),
        sharex=True,
        height_ratios=[2, 0.52, 1.2, 1.2, 1.15, 1.8, 1.1],
    )
    fig.subplots_adjust(top=0.819, bottom=0.105, left=0.135, right=0.965, hspace=0.27)
    fig.text(0.055, 0.952, "Poly(A)   /   Length decomposition", size=17, weight="bold")
    right_unknown = {"0": "no", "0.0": "no", "1": "yes", "1.0": "yes"}.get(
        row["right_edge_unknown"], "unavailable"
    )
    fig.text(
        0.965,
        0.952,
        f"{plan['model']}     •     {int(review['page']):03d} / {plan['pages']}",
        ha="right",
        color=GRAY,
    )
    fig.text(
        0.055,
        0.92,
        f"{row['read_id']}    ·    {row['quality_tier']}    ·    "
        f"{row['speed_reliability']} timing    ·    {row['shared_status']}"
        f"    ·    {review['band']}",
        color=GRAY,
    )
    fig.text(
        0.055,
        0.88,
        f"Nominal  {nt:g} nt     /     Raw  {number('predicted_nt'):.2f} nt"
        f"     /     D  {number('D_nt'):.2f}     G  {number('G_nt'):+.2f}"
        f"     R  {number('R_nt'):+.2f}"
        f"     /     Upper bound  {number('upper_nt'):.2f} nt",
        size=12,
        weight="bold",
    )
    fig.text(
        0.055,
        0.851,
        f"α  {alpha:.4f}    ·    s_local  {number('s_local'):.3f} samples/nt"
        f"    ·    {len(g)} frames    ·    Gate sum  {g.sum():.2f}"
        f"    ·    Weighted rate  {number('weighted_rate'):.3f}"
        f"    ·    P(zero)  {number('prob_zero_nt'):.3f}"
        f"    ·    Right edge unknown  {right_unknown}",
        color=GRAY,
    )
    for ax in axes:
        ax.grid(axis="x", alpha=0.15)
        ax.yaxis.set_major_locator(MaxNLocator(3))
    axes[0].plot(np.arange(start, end), signal, color=INK, lw=0.62)
    axes[0].set_ylabel("Current (pA)")
    spans = json.loads(row["matching_spans"])
    for left, right in spans:
        axes[1].axvspan(left, right, color=TEAL, alpha=0.85, lw=0)
        for k in (0, 2, 3, 4, 5):
            axes[k].axvspan(left, right, color=TEAL, alpha=0.07, lw=0)
    if not spans:
        axes[1].text(
            0.5,
            0.4,
            "No matched platform",
            color=GRAY,
            transform=axes[1].transAxes,
            ha="center",
        )
    axes[1].set_yticks([])
    axes[1].set_ylabel("V5-A", rotation=0, ha="right", va="center")
    axes[2].stairs(g, x, baseline=None, color=TEAL, lw=1.05)
    axes[2].axhline(plan["gate_cut"], ls=":", color=GRAY, lw=0.7)
    axes[2].set(ylim=(-0.05, 1.05), ylabel="Gate")
    axes[3].stairs(r / alpha, x, baseline=None, color=PURPLE, lw=1.05)
    axes[3].axhline(1, ls=":", color=GRAY, lw=0.7)
    beta = head["rate_beta"]
    axes[3].set(ylim=(1 - 1.1 * beta, 1 + 1.1 * beta), ylabel="Rate / α")
    axes[4].stairs(y, x, color=BLUE, lw=0.8, fill=True, alpha=0.82)
    axes[4].set_ylabel("nt / frame")
    axes[5].plot(x, np.r_[0, np.cumsum(y)], color=BLUE, lw=1.75, label="Raw")
    axes[5].plot(
        x,
        np.r_[0, np.cumsum(g * alpha * number("nt_per_unit"))],
        lw=1,
        color=TEAL,
        ls="--",
        label="Without local rate",
    )
    axes[5].axhline(nt, color=AMBER, ls=":", label="Nominal")
    axes[5].legend(loc="upper left", ncol=3, fontsize=8, framealpha=0.88)
    axes[5].set_ylabel("Cumulative nt")
    kinds = ("move", "platform_gap", "unstable", "gate_dip")
    colors = (BLUE, TEAL, AMBER, PURPLE)
    for event in events:
        if event["kind"] not in kinds:
            continue
        k = kinds.index(event["kind"])
        left, right = int(event["start_sample"]), int(event["end_sample"])
        axes[6].broken_barh(
            [(left, right - left)], (k - 0.32, 0.64), facecolors=colors[k]
        )
    axes[6].set(
        yticks=range(4),
        yticklabels=["Move anomaly", "Platform gap", "Signal instability", "Gate dip"],
        xlim=(start, end),
        ylim=(-0.6, 3.6),
        xlabel="Original signal sample   ·   [start, end)",
    )
    axes[6].ticklabel_format(useOffset=False, axis="x", style="plain")
    fig.text(
        0.055,
        0.026,
        "Weak construct labels. Shading indicates provisional platforms. "
        "A high terminal gate does not prove truncation.",
        color=GRAY,
        size=8,
    )
    return fig


def main():
    """Receive pA arrays by pipe without persisting an extra signal archive."""
    plan = json.loads(Path("plan.json").read_text())
    pages = list(rows("07_read_atlas/pages.tsv"))
    data = list(rows("08_summary/read_decomposition.tsv"))
    positions = {r["read_id"]: i for i, r in enumerate(data)}
    events = defaultdict(list)
    for event in rows("05_interruption/events.tsv"):
        if float(event["flank_ms"]) == plan["primary_ms"]:
            events[event["read_id"]].append(event)
    with (
        np.load(io.BytesIO(sys.stdin.buffer.read()), allow_pickle=False) as pa,
        np.load("00_replay/frames.npz", allow_pickle=False) as frames,
        PdfPages("07_read_atlas/read_atlas.pdf") as pdf,
    ):
        gate, rate, offsets = frames["gate"], frames["rate"], frames["offsets"]
        if not np.array_equal(frames["read_id"], list(positions)):
            raise ValueError("plot frame order mismatch")
        for review in pages:
            uid = review["read_id"]
            i = positions[uid]
            sl = slice(offsets[i], offsets[i + 1])
            fig = one_page(
                data[i], review, pa[uid], gate[sl], rate[sl], events[uid], plan
            )
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    main()

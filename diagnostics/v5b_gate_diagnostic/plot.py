"""Render compact PDF summaries and aligned signal, gate and rate pages."""

import csv
import io
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator

COLORS = dict(
    A1="#7da6c3",
    A2="#397baf",
    A3="#123d75",
    C1="#f6ac71",
    C2="#d96b31",
    C3="#a33224",
    E15="#047769",
)
NT = "nominal_length_nt"
plt.rcParams.update(
    {
        "font.size": 9,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#acb8c5",
        "axes.labelcolor": "#20354a",
        "text.color": "#183047",
        "xtick.color": "#41556a",
        "ytick.color": "#41556a",
    }
)


def rows(path):
    """Read only this run's tabular artifacts."""
    with Path(path).open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def values(group, key):
    """Get one numeric field from an ordered set of rows."""
    return np.asarray([float(r[key]) for r in group])


def summary(plan, by_model):
    """Show distributions by actual nominal nt, followed by contribution means."""
    models = plan["models"]
    lengths = sorted(set(values(by_model["A3"], NT)))
    with PdfPages("07_report/summary.pdf") as pdf:
        for key, label in [
            ("gate_mean", "Mean gate per read"),
            ("rate_mean", "Mean rate per read"),
            ("gate_high", "Fraction of frames with high gate"),
            ("gate_low", "Fraction of frames with low gate"),
        ]:
            fig, ax = plt.subplots(figsize=(12, 5))
            fig.subplots_adjust(top=0.75, bottom=0.17, left=0.08, right=0.97)
            for j, tag in enumerate(models):
                data = by_model[tag]
                group = values(data, NT)
                obs = values(data, key)
                offset = (j - (len(models) - 1) / 2) * 1.9
                color = COLORS[tag]
                for length in lengths:
                    sample = obs[group == length]
                    lo, q1, med, q3, hi = np.percentile(sample, [5, 25, 50, 75, 95])
                    x = length + offset
                    ax.vlines(x, lo, hi, color=color, lw=1)
                    ax.vlines(x, q1, q3, color=color, lw=5, alpha=0.6)
                    ax.plot(
                        x,
                        med,
                        "_",
                        ms=7,
                        color=color,
                        mew=2,
                        label=tag if length == lengths[0] else None,
                    )
            fig.text(0.08, 0.91, label, fontsize=16, weight="bold")
            fig.text(
                0.08,
                0.85,
                f"{plan['mode'].upper()}   /   {plan['selected']:,} validation reads"
                "   /   Thin lines 5–95%   ·   bars 25–75%   ·   ticks median",
            )
            ax.legend(
                ncol=len(models),
                frameon=False,
                loc="lower left",
                bbox_to_anchor=(0, 1.01),
                borderaxespad=0,
            )
            ax.set_xticks(lengths)
            ax.set_xlabel("Construct nominal length (nt)  ·  weak labels")
            ax.set_ylabel(label)
            if key != "rate_mean":
                ax.set_ylim(-0.05, 1.05)
            ax.grid(axis="y", alpha=0.2)
            pdf.savefig(fig)
            plt.close(fig)
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
        fig.subplots_adjust(
            top=0.84, bottom=0.10, hspace=0.27, wspace=0.2, left=0.08, right=0.97
        )
        fig.text(
            0.08,
            0.93,
            "Length contributions by nominal group",
            weight="bold",
            fontsize=16,
        )
        for ax, key, title in zip(
            axes.flat,
            ["D_nt", "G_nt", "R_nt", "predicted_nt"],
            [
                "Duration D",
                "Gate adjustment G",
                "Rate adjustment R",
                "Raw length D + G + R",
            ],
            strict=True,
        ):
            for tag in models:
                data = by_model[tag]
                group = values(data, NT)
                obs = values(data, key)
                ax.plot(
                    lengths,
                    [obs[group == nt].mean() for nt in lengths],
                    "o-",
                    lw=1.2,
                    ms=4,
                    color=COLORS[tag],
                    label=tag,
                )
            ax.set_title(title, loc="left")
            ax.set_xticks(lengths)
            ax.grid(alpha=0.2)
            ax.set_ylabel("Mean (nt)")
        for ax in axes[1]:
            ax.set_xlabel("Construct nominal length (nt)")
        fig.legend(
            *axes[0, 0].get_legend_handles_labels(),
            loc="upper left",
            bbox_to_anchor=(0.07, 0.91),
            frameon=False,
            ncol=len(models),
        )
        pdf.savefig(fig)
        plt.close(fig)


def compare(plan, by_model, traces):
    """Use raw sample coordinates and clip partial final frames at the true end."""
    pages = rows("04_read_comparison/pages.tsv")
    models = plan["models"]
    arrays = {}
    for tag in models:
        with np.load(f"01_frames/{tag}.npz", allow_pickle=False) as saved:
            arrays[tag] = {k: saved[k] for k in ("gate", "rate", "offsets")}
    positions = {r["read_id"]: i for i, r in enumerate(by_model["A3"])}
    with PdfPages("04_read_comparison/reads.pdf") as pdf:
        for page in pages:
            uid = page["read_id"]
            i = positions[uid]
            item = by_model["A3"][i]
            start, end = int(item["chunk_start_sample"]), int(item["chunk_end_sample"])
            signal = traces[uid]
            if signal.size != end - start or not np.isfinite(signal).all():
                raise ValueError("invalid signal window")
            stride = plan["stride"]
            edges = np.r_[np.arange(start, end, stride), end]
            fig, axes = plt.subplots(
                len(models) + 3,
                1,
                figsize=(12, 10),
                sharex=True,
                gridspec_kw={"height_ratios": [2.6] + [1] * len(models) + [1.8, 2.3]},
            )
            fig.subplots_adjust(
                top=0.88, bottom=0.09, left=0.105, right=0.79, hspace=0.25
            )
            title = page["review_group"].replace("_", " ").title()
            fig.text(
                0.105,
                0.952,
                f"{int(page['page']):03d}   /   {title}   ·   "
                f"nominal {float(item[NT]):g} nt",
                weight="bold",
                fontsize=15,
            )
            fig.text(
                0.105,
                0.918,
                f"{uid}   /   {item['quality_tier']}   /   "
                f"{item['speed_reliability']}   /   "
                f"{float(item['s_local']):.2f} samples/nt",
            )
            axes[0].plot(np.arange(start, end), signal, color="#344e63", lw=0.6)
            axes[0].set_ylabel("Current (pA)")
            axes[0].text(
                1.025,
                0.55,
                "Shaded intervals\nV5-A platform evidence\n(provisional)",
                transform=axes[0].transAxes,
                va="center",
                fontsize=9,
            )
            for row, tag in enumerate(models, 1):
                record = by_model[tag][i]
                if record["read_id"] != uid:
                    raise ValueError("unaligned trace")
                pos = arrays[tag]["offsets"]
                part = slice(pos[i], pos[i + 1])
                g, r = arrays[tag]["gate"][part], arrays[tag]["rate"][part]
                color = COLORS[tag]
                ax = axes[row]
                ax.stairs(g, edges, color=color, lw=1.3)
                ax.set_ylim(-0.1, 1.1)
                ax.set_yticks([0, 1])
                ax.set_ylabel(f"{tag} gate", color=color)
                pred = float(record["predicted_nt"])
                ax.text(
                    1.025,
                    0.5,
                    f"{pred:.2f} nt   {record['shared_status']}",
                    transform=ax.transAxes,
                    va="center",
                    color=color,
                )
                axes[-2].stairs(r, edges, baseline=None, color=color, lw=1.2)
                total = np.r_[
                    0, np.cumsum(g.astype(float) * r) * float(record["nt_per_unit"])
                ]
                axes[-1].plot(edges, total, color=color, lw=1.4, label=tag)
            axes[-2].set_ylabel("Rate")
            axes[-1].set_ylabel("Cumulative nt")
            axes[-1].set_xlabel("Raw signal sample (0-based)")
            axes[-1].legend(
                loc="center left",
                bbox_to_anchor=(1.01, 0.5),
                frameon=False,
                fontsize=8,
                ncol=2,
            )
            axes[-1].xaxis.set_major_locator(MaxNLocator(8, integer=True))
            for ax in axes:
                for a, b in json.loads(item["matching_spans"]):
                    ax.axvspan(a, b, color="#c5e4d1", alpha=0.45, zorder=-1)
                ax.set_xlim(start, end)
                ax.grid(axis="x", alpha=0.18)
            pdf.savefig(fig)
            plt.close(fig)
            if int(page["page"]) % 50 == 0:
                print("Review page", page["page"], flush=True)
        if pdf.get_pagecount() != len(pages):
            raise ValueError("incomplete chart export")


def main():
    """Read selected calibrated traces only from the parent's anonymous pipe."""
    plan = json.loads(Path("plan.json").read_text())
    by_model = {name: [] for name in plan["models"]}
    for row in rows("01_frames/reads.tsv"):
        by_model[row["model"]].append(row)
    summary(plan, by_model)
    with np.load(io.BytesIO(sys.stdin.buffer.read()), allow_pickle=False) as signals:
        compare(plan, by_model, signals)


if __name__ == "__main__":
    main()

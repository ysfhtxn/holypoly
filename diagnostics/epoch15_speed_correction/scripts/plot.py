"""Render cross-cohort checks from paired test outputs, using actual nt coordinates."""

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.lines import Line2D

METHODS = {
    "original": ("原始", "#5E7081"),
    "half": ("半强度", "#006F87"),
    "stable": ("可靠性", "#C05A22"),
}
X = np.array([0, 20, 40, 60, 80, 100, 150])


def load(path):
    """Read one TSV summary."""
    with path.open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def main():
    """Compare spread with paired changes in absolute deviation at each construct."""
    root = Path(sys.argv[1])
    names = {font.name for font in font_manager.fontManager.ttflist}
    font = next(
        f
        for f in ("Noto Sans CJK SC", "Noto Sans CJK JP", "Noto Serif CJK JP")
        if f in names
    )
    plt.rcParams.update(
        {
            "font.family": font,
            "font.size": 10.8,
            "text.color": "#18374A",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#B1C3CC",
            "axes.titlelocation": "left",
            "axes.titleweight": "bold",
            "axes.labelcolor": "#264A60",
            "axes.labelpad": 6,
            "xtick.color": "#365468",
            "ytick.color": "#365468",
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.3))
    fig.subplots_adjust(
        left=0.082, right=0.977, bottom=0.137, top=0.80, wspace=0.18, hspace=0.39
    )
    fig.text(
        0.042,
        0.932,
        "第 15 轮  |  两种速度校正都能缩小 150 nt 的预测分布",
        fontsize=19,
        weight="bold",
    )
    fig.text(
        0.043,
        0.878,
        "上排展示每组 read 的中位数和中间 50% 区间，浅色带为 ±10 nt。"
        "下排展示相对原始方法的 MAE 变化。",
        fontsize=11,
    )
    legend = [
        Line2D([], [], marker="o", lw=3, color=c, label=lab)
        for lab, c in METHODS.values()
    ]
    fig.legend(
        handles=legend,
        loc="upper right",
        bbox_to_anchor=(0.98, 0.927),
        ncol=3,
        frameon=False,
        columnspacing=1.1,
        handlelength=1.6,
    )
    bounds = []
    for j, (folder, title) in enumerate(
        [
            ("02_same_run_test", "同次采集   ·   polyA2p5per   ·   6,999 条"),
            ("03_other_run", "另一次采集   ·   poly0per   ·   700 条"),
        ]
    ):
        path = root / folder
        m = {(x["group"], x["method"]): x for x in load(path / "metrics.tsv")}
        ci = {
            (x["group"], x["method"]): x
            for x in load(path / "paired_ci.tsv")
            if x["field"] == "mae" and x["reference"] == "original"
        }
        ax, lower = axes[:, j]
        ax.set_title(title, pad=12)
        ax.axhspan(-10, 10, color="#E9F3ED")
        ax.axhline(0, ls="--", color="#718690", lw=1)
        lower.axhspan(-9, 0, color="#F3F7F8")
        lower.axhline(0, color="#718690", lw=1)
        lower.set_title("MAE 变化量   ·   低于零表示改善", pad=9)
        for offset, (k, (_, color)) in zip(
            [-4.3, 0, 4.3], METHODS.items(), strict=True
        ):
            lo, mid, hi = np.array(
                [
                    [float(m[str(t), k][stat]) - t for t in X]
                    for stat in ("q25", "median", "q75")
                ]
            )
            assert np.min(lo) > -45 and np.max(hi) < 60
            ax.vlines(X + offset, lo, hi, color=color, lw=5)
            ax.scatter(
                X + offset, mid, s=38, color=color, edgecolor="white", lw=0.85, zorder=4
            )
            if k == "original":
                continue
            p = X + (-2.4 if k == "half" else 2.4)
            lo, mid, hi = np.array(
                [
                    [float(ci[str(t), k][stat]) for t in X]
                    for stat in ("lo", "delta", "hi")
                ]
            )
            bounds.extend([lo.min(), hi.max()])
            lower.vlines(p, lo, hi, color=color, lw=1.8)
            lower.scatter(
                p, mid, s=42, color=color, edgecolor="white", lw=0.75, zorder=4
            )
        ax.set_ylim(-45, 60)
        lower.set_xlabel("poly(A) 标称长度（nt），0 nt 为单独负组")
        for plot in (ax, lower):
            plot.set_xticks(X)
            plot.set_xlim(-11, 161)
            plot.grid(axis="y", color="#DEE7EC", lw=0.6)
            plot.set_axisbelow(True)
    for lower in axes[1]:
        lower.set_ylim(min(-8.5, min(bounds) - 0.5), max(7.5, max(bounds) + 0.5))
    axes[0, 0].set_ylabel("预测长度减标称长度（nt）")
    axes[1, 0].set_ylabel("配对 MAE 变化（nt）")
    fig.text(
        0.043,
        0.044,
        "下排竖线为 2,000 次配对重抽样的 95% 区间。"
        "两组数据使用不同筛选流程。指标均以构建标称弱标签为参照。",
        fontsize=10,
        color="#436177",
    )
    for ext in ("png", "pdf"):
        with (root / "04_comparison" / ("comparison." + ext)).open("xb") as f:
            fig.savefig(f, dpi=170, format=ext)
    plt.close(fig)


if __name__ == "__main__":
    main()

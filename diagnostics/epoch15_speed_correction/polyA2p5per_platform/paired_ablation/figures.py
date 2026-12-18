"""Plot aggregate diagnostic data only, using nominal physical spacing."""

import csv
import os
import sys
from pathlib import Path

import numpy as np
from followup_plot import BLUE, DARK, GREY, RED, TEAL, canvas, export, style

ARMS = ("zero", "A", "B", "C", "D", "zero_half")
NAMES = ("原权重", "A", "B", "C", "D", "仅改分母")
COLORS = (GREY, BLUE, "#9E6098", TEAL, RED, "#878B45")
LENGTHS = np.array([0, 20, 40, 60, 80, 100, 150])


def load(path):
    """Read only small anonymous tables."""
    with path.open() as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def forest(ax, rows, metric, title, scale, unit):
    """Plot predeclared paired contrasts with read-and-seed percentile intervals."""
    chosen = [
        ("position_original", "B − A"),
        ("speed_left", "C − A"),
        ("D_vs_A", "D − A"),
        ("position_half", "D − C"),
        ("speed_augmented", "D − B"),
        ("interaction", "交互项"),
    ]
    index = {
        r["contrast"]: r
        for r in rows
        if r["metric"] == metric and r["group"] == "macro"
    }
    ax.axvline(0, color=GREY, ls="--", lw=1)
    for j, (key, _) in enumerate(chosen):
        x, lo, hi = [scale * float(index[key][name]) for name in ["delta", "lo", "hi"]]
        color = TEAL if (hi < 0 if scale == 1 else lo > 0) else DARK
        ax.hlines(j, lo, hi, color=color, lw=1.5)
        ax.plot(x, j, "o", color=color, ms=6)
    ax.set(
        yticks=range(len(chosen)),
        yticklabels=[k for _, k in chosen],
        xlabel=unit,
        ylim=(len(chosen) - 0.5, -0.5),
    )
    ax.set_title(title, loc="left")


def by_seed(ax, rows, group, metric, title, unit, scale):
    """Keep each training seed visible; zero-step references are deterministic."""
    for j, arm in enumerate(ARMS):
        v = [r for r in rows if r["variant"] == arm and r["group"] == group]
        points = [float(r[metric]) * scale for r in v if r["seed"] != "mean"]
        avg = next(float(r[metric]) * scale for r in v if r["seed"] == "mean")
        if arm not in ("zero", "zero_half"):
            ax.scatter(
                j + np.linspace(-0.16, 0.16, 5),
                points,
                s=23,
                alpha=0.62,
                color=COLORS[j],
            )
        ax.hlines(avg, j - 0.3, j + 0.3, lw=3, color=COLORS[j])
    ax.set(xticks=range(6), xticklabels=NAMES, ylabel=unit)
    ax.set_title(title, loc="left")


def curves(ax, lookup, metric, title, unit, percent=False):
    """Plot mean of the five seed-specific statistics at actual construct lengths."""
    for j, key in enumerate(ARMS[:5]):
        values = [
            float(lookup[key, str(n)][metric]) * (100 if percent else 1)
            for n in LENGTHS
        ]
        ax.plot(
            LENGTHS,
            values,
            color=COLORS[j],
            label=NAMES[j],
            lw=1.6,
            ls="--" if j == 0 else "-",
            marker="o",
            ms=4.5,
        )
    ax.set(xticks=LENGTHS, xlabel="构建标称长度（nt）", ylabel=unit)
    ax.set_title(title, loc="left")


def breakdown(root, tag, label, note, lookup, contrasts):
    """Separate absolute discrepancies by length from layout perturbations."""
    fig, (a, b, c, d) = canvas("分组收益与位置响应    /    " + label, note)
    bounds = []
    for ax, variant, title, color in [
        (a, "C", "A    C 半强度与第 15 轮相比", TEAL),
        (b, "D", "B    D 联合与第 15 轮相比", RED),
    ]:
        index = {
            row["group"]: row
            for row in contrasts
            if row["metric"] == "mae" and row["contrast"] == variant + "_vs_zero"
        }
        ax.axhline(0, ls="--", lw=1, color=GREY)
        for length in LENGTHS[1:]:
            row = index[str(length)]
            y, lo, hi = [float(row[key]) for key in ["delta", "lo", "hi"]]
            ax.vlines(length, lo, hi, color=color, lw=2)
            ax.scatter(length, y, s=42, color=color, zorder=4)
            bounds.extend([lo, hi])
        ax.set(
            xticks=LENGTHS[1:],
            xlim=(11, 159),
            xlabel="构建标称长度（nt）",
            ylabel="平均绝对差变化（nt）",
        )
        ax.set_title(title, loc="left")
    for ax in (a, b):
        ax.set_ylim(min(bounds) - 0.6, max(bounds) + 0.6)
    mechanism = load(root / tag / "tables/mechanism.tsv")
    flips = {
        x["variant"]: 100 * float(x["status_change"])
        for x in mechanism
        if x["layout"] == "center" and x["group"] == "0"
    }
    c.bar(range(5), [flips[k] for k in ARMS[:5]], width=0.6, color=COLORS[:5])
    for j, key in enumerate(ARMS[:5]):
        c.text(j, flips[key] + 2, f"{flips[key]:.1f}", ha="center")
    c.set(ylim=(0, 100), ylabel="状态翻转率（%）")
    c.set_title("C    0 nt 候选从左端移至中央", loc="left")
    for offset, metric, legend, color in [
        (-0.17, "mae", "左对齐平均绝对差", BLUE),
        (0.17, "position_rms", "同读段五位置波动", "#B17138"),
    ]:
        d.bar(
            np.arange(5) + offset,
            [float(lookup[k, "long"][metric]) for k in ARMS[:5]],
            width=0.34,
            color=color,
            label=legend,
        )
    d.set_title(f"D    正长度长平台（{lookup['zero', 'long']['n']} 条）", loc="left")
    d.set_ylabel("长度（nt）")
    d.set_ylim(0, d.get_ylim()[1] * 1.25)
    d.legend(ncol=2, frameon=False, loc="upper center", fontsize=9)
    for ax in [c, d]:
        ax.set(xticks=range(5), xticklabels=NAMES[:5])
        ax.set_axisbelow(True)
    fig.text(
        0.05,
        0.022,
        "上排为相对原权重的配对差与 95% 区间，负值代表更接近标称。"
        "下排分别比较状态翻转和五位置预测方差均值的平方根。",
        size=10,
        color=GREY,
    )
    export(fig, root / "summary", tag + "_breakdown")


def render(root, tag, label):
    """Use fixed panels for the independent and previously observed panels."""
    data = root / tag / "tables"
    metrics = load(data / "metrics.tsv")
    contrasts = load(data / "contrasts.tsv")
    lookup = {(r["variant"], r["group"]): r for r in metrics if r["seed"] == "mean"}
    count = sum(int(lookup["zero", str(n)]["n"]) for n in LENGTHS)
    note = (
        f"polyA2p5per   |   {label}，计时有效 {count:,} 条。"
        "A 原始续训，B 位置增强，C 半强度，D 联合。"
    )
    fig, (a, b, c, d) = canvas("配对训练消融    /    " + label, note)
    by_seed(
        a,
        metrics,
        "macro",
        "mae",
        "A    正长度各组等权的平均绝对差",
        "相对标称（nt）",
        1,
    )
    by_seed(
        b,
        metrics,
        "macro",
        "within10",
        "B    正长度各组等权的容差内比例",
        "±10 nt 内（%）",
        100,
    )
    forest(c, contrasts, "mae", "C    平均绝对差的配对变化", 1, "差值（nt），左侧较好")
    forest(
        d,
        contrasts,
        "within10",
        "D    容差内比例的配对变化",
        100,
        "差值（百分点），右侧较好",
    )
    fig.text(
        0.046,
        0.018,
        "A、B 细点为各次训练，横线为均值。C、D 为同种子和同读段配对重抽 95% 区间。"
        "交互项为 (D−C)−(B−A)。",
        size=10,
        color=GREY,
    )
    export(fig, root / "summary", tag + "_comparison")
    fig, (a, b, c, d) = canvas("标称组内离散与位置响应    /    " + label, note)
    curves(a, lookup, "sd", "A    左对齐回归的组内标准差", "SD（nt）")
    curves(
        b, lookup, "position_rms", "B    同读段五位置波动", "位置方差均值的平方根（nt）"
    )
    curves(
        c, lookup, "high10", "C    左对齐回归高于标称超过 10 nt", "读段比例（%）", True
    )
    curves(
        d, lookup, "within10", "D    左对齐回归与标称的一致程度", "±10 nt 内（%）", True
    )
    handles, labels = a.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=5,
        frameon=False,
    )
    export(fig, root / "summary", tag + "_spread")
    breakdown(root, tag, label, note, lookup, contrasts)


if __name__ == "__main__":
    folder = Path(sys.argv[1]).resolve(strict=True)
    work = Path(os.environ["HOLYPOLY_WORK_ROOT"]).resolve(strict=True)
    raw = Path(os.environ["HOLYPOLY_DATA_ROOT"]).resolve(strict=True)
    assert folder.is_relative_to(
        work / "results/training_evaluation"
    ) and not folder.is_relative_to(raw)
    assert (folder / "summary/checks.json").is_file()
    style()
    render(folder, "final", "独立文件 13")
    render(folder, "review", "既有文件 7、9、11")

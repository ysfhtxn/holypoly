"""Render five figures from verified aggregate tables using the parent environment."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
LENGTHS = [20, 40, 60, 80, 100, 150]
BLUE, ORANGE, INK, GREY = "#15608D", "#B34A21", "#1C3142", "#52697A"
COLORS = ["#236694", "#23806C", "#A37205", "#9C58A3", "#D65923", "#27354F"]
RISKS = {
    "variable_speed": "计时波动",
    "move_anomaly": "异常 move",
    "cross_head_platform": "跨 head / 多平台",
    "internal_interruption": "内部中断",
    "long_platform": "长平台",
    "excess_background": "背景过长",
    "right_edge_unknown": "右界未知",
    "uncertain_boundary": "边界不确定",
}


def digest(path):
    """Stream a file fingerprint."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def prepare(name):
    """Restrict writes to a fresh figures folder under a completed analysis."""
    paths = yaml.safe_load((PROJECT / "configs/local.yaml").read_text())["paths"]
    data, work = [
        Path(os.getenv("HOLYPOLY_" + k.upper()) or paths[k]).resolve(strict=True)
        for k in ("data_root", "work_root")
    ]
    root = (work / "results/training_evaluation").resolve(strict=True)
    src = (root / name).resolve(strict=True)
    protected = [
        PROJECT,
        data,
        (work / "inputs").resolve(),
        (work / "metadata").resolve(),
    ]
    if pod5 := os.getenv("HOLYPOLY_POD5_ROOT") or paths.get("pod5_root"):
        protected.append(Path(pod5).resolve(strict=True))
    if (
        not src.is_relative_to(work)
        or src.parent != root
        or src.name != name
        or not name.startswith("v5a_epoch15_")
        or any(src.is_relative_to(p) for p in protected)
    ):
        raise ValueError("Unsafe input or output path")
    meta = json.loads((src / "analysis.json").read_text())
    if (meta["status"], meta["split"], meta["epoch"], meta["output_dir"]) != (
        "complete",
        "validation",
        15,
        str(src),
    ):
        raise ValueError("Unexpected analysis")
    data = {}
    for key in ("tiers", "contrasts", "curves", "zero", "zero_curve", "coefficients"):
        path = src / "tables" / (key + ".tsv")
        if digest(path) != meta["sha256"][str(path.relative_to(src))]:
            raise ValueError("Aggregate hash mismatch")
        with path.open() as stream:
            data[key] = list(csv.DictReader(stream, delimiter="\t"))
    dest = src / "charts"
    os.umask(0o077)
    dest.mkdir(mode=0o700)
    os.environ["MPLCONFIGDIR"] = str(dest / "cache")
    return data, dest


def canvas(plt, title, subtitle, size, rows, cols, **kw):
    """Create shared margins for actual-size exports."""
    fig, axes = plt.subplots(rows, cols, figsize=size, squeeze=False)
    h = size[1]
    fig.text(
        0.036, 1 - 0.15 / h, title, ha="left", va="top", fontsize=15, weight="bold"
    )
    fig.text(
        0.036, 1 - 0.49 / h, subtitle, ha="left", va="top", fontsize=10, color=GREY
    )
    fig.subplots_adjust(left=0.085, right=0.97, top=1 - 1.12 / h, bottom=0.78 / h, **kw)
    for ax in axes.flat:
        ax.grid(axis="y", color="#DAE4EA", lw=0.65)
        ax.set_axisbelow(True)
        ax.tick_params(length=2.5, color="#A2B3C0")
    return fig, axes.flatten()


def panel(ax, label):
    """Add a left-aligned panel label."""
    ax.set_title(label, loc="left", weight="bold", fontsize=11, pad=9)


def foot(fig, note):
    """Keep interpretation immediately under the axes."""
    fig.text(
        0.036, 0.115 / fig.get_figheight(), note, va="bottom", fontsize=9, color=GREY
    )


def tier_plot(plt, d):
    """Show group support and outcomes before pooling across nominal lengths."""
    tiers = {
        (int(r["scope"]), r["group"]): r for r in d["tiers"] if r["scope"].isdigit()
    }
    contrasts = {r["scope"]: r for r in d["contrasts"] if r["flag"] == "tier3"}
    fig, ax = canvas(
        plt,
        "分层后各标称长度的样本量与预测差异",
        "正向 poly(A)   /   第 15 轮验证集   /   "
        "5,998 条正长度预测，Tier 1 与 Tier 2 合并",
        (10.5, 7.1),
        2,
        2,
        hspace=0.56,
        wspace=0.24,
    )
    for a, name in zip(
        ax,
        [
            "a    Tier 1+2 占该组有效预测的比例 (%)",
            "b    平均绝对差 (nt)",
            "c    预测落在标称 ±10 nt 内的比例 (%)",
            "d    平均绝对差之差 (nt)，Tier 3 减 Tier 1+2",
        ],
        strict=True,
    ):
        panel(a, name)
        a.set(xticks=LENGTHS, xlim=(11, 159), xlabel="构建标称长度 (nt)")
    keep = [tiers[n, "tier_12"]["n"] for n in LENGTHS]
    bars = ax[0].bar(
        LENGTHS,
        [
            100 * float(v) / int(tiers[n, "all"]["n"])
            for n, v in zip(LENGTHS, keep, strict=True)
        ],
        width=10,
        color=BLUE,
    )
    ax[0].bar_label(bars, labels=keep, fontsize=9, padding=3)
    ax[0].set_ylim(0, 45)
    for i, key, scale in [(1, "abs_nt", 1), (2, "within10", 100)]:
        for group, label, color, mark in [
            ("tier_12", "Tier 1+2", BLUE, "o"),
            ("tier_3", "Tier 3", ORANGE, "s"),
        ]:
            ax[i].plot(
                LENGTHS,
                [float(tiers[n, group][key]) * scale for n in LENGTHS],
                marker=mark,
                ms=5,
                lw=1.6,
                color=color,
                label=label,
            )
        ax[i].legend(loc="upper left" if i == 1 else "lower left")
    ax[1].set_ylim(0, 21)
    ax[2].set_ylim(25, 103)
    ax[3].axhline(0, color=GREY, lw=1, ls="--")
    for n in LENGTHS:
        row = contrasts[str(n)]
        ax[3].vlines(
            n, float(row["abs_nt_lo"]), float(row["abs_nt_hi"]), color=INK, lw=1.7
        )
        ax[3].scatter(n, float(row["abs_nt"]), color=INK, s=28)
    foot(
        fig,
        "a  柱顶标出 Tier 1+2 的条数。    d  线段为组内重抽样 95% 区间。"
        "各项差值均相对构建标称弱标签。",
    )
    return fig


def risk_plot(plt, d):
    """Display a labelled contrast matrix, flagging unsupported comparisons."""
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    risks = RISKS | {"multiple_matches": "多个电平匹配区间"}
    idx = {(r["flag"], r["scope"]): r for r in d["contrasts"]}
    fig, ax = plt.subplots(figsize=(10.5, 6.45))
    fig.subplots_adjust(left=0.216, right=0.96, top=0.78, bottom=0.16)
    fig.text(
        0.036,
        0.945,
        "同一标称组内，触发风险后平均绝对差的变化",
        fontsize=15,
        weight="bold",
    )
    fig.text(
        0.036,
        0.884,
        "触发组减未触发组 (nt)    /    "
        "橙色表示绝对差增大，蓝色表示减小    /    括号内为触发条数",
        color=GREY,
        fontsize=10,
    )
    cmap = LinearSegmentedColormap.from_list("diff", ["#29648C", "#F7F8F7", "#BD4D24"])
    norm = TwoSlopeNorm(0, -6, 6)
    cols = [str(n) for n in LENGTHS] + ["eligible"]
    ax.set(xlim=(-0.5, 6.5), ylim=(len(risks) - 0.5, -0.5))
    ax.set_xticks(range(len(cols)), [f"{n} nt" for n in LENGTHS] + ["等权汇总"])
    ax.set_yticks(range(len(risks)), risks.values())
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=8, labelsize=10)
    for s in ax.spines.values():
        s.set_visible(False)
    for i, key in enumerate(risks):
        for j, col in enumerate(cols):
            row = idx.get((key, col))
            if not row or row["scope_status"] != "ok" and col != "eligible":
                label = "—" if not row else f"—  ({row['n1']})"
                color, fg = "#E8EDF1", GREY
            else:
                value = float(row["abs_nt"])
                label = f"{value:+.2f}" + (
                    f"  ({row['n1']})" if col != "eligible" else ""
                )
                color = cmap(norm(value))
                fg = "white" if abs(value) >= 4.25 else INK
            ax.add_patch(
                plt.Rectangle((j - 0.495, i - 0.49), 0.99, 0.98, fc=color, ec="white")
            )
            ax.text(
                j,
                i,
                label,
                va="center",
                ha="center",
                color=fg,
                fontsize=9,
                weight="bold" if col == "eligible" else "normal",
            )
    ax.axvline(5.5, color=GREY, lw=1.15)
    fig.text(
        0.036,
        0.085,
        "灰格表示任一组少于 20 条，或无可汇总的对比。"
        "等权汇总只含可比较的标称组。长平台仅含 150 nt，背景过长仅含 20 和 150 nt。",
        color=GREY,
        fontsize=9,
    )
    foot(
        fig,
        "跨 head 和多平台在正长度预测中完全重合。多个电平匹配区间另列。"
        "未评估记录单独统计，未加入任一对照组。",
    )
    return fig


def curve_plot(plt, d):
    """Show the shape of each association at the empirical median x locations."""
    metrics = [
        ("speed_log_sd", "对数计时标准差"),
        ("move_anomaly_fraction", "异常 move 占比"),
        ("platform_coverage", "平台覆盖率"),
        ("platform_stability", "平台稳定性"),
        ("head_gap_ms", "平台前间隔 (ms)"),
        ("tail_gap_ms", "平台后间隔 (ms)"),
        ("platform_over_speed", "形态区间样本数 / 原计时"),
        ("platform_over_speed", "形态区间样本数 / 原计时"),
    ]
    fig, axes = canvas(
        plt,
        "连续指标与长度偏差的组内关系",
        "按构建标称分组    /    横坐标为各分箱的实际中位数    /    "
        "每条曲线只连接同组分箱",
        (11.8, 7.25),
        2,
        4,
        hspace=0.60,
        wspace=0.29,
    )
    fig.subplots_adjust(top=0.763, left=0.072)
    for j, (a, (metric, label)) in enumerate(zip(axes, metrics, strict=True)):
        panel(a, f"{'abcdefgh'[j]}    {label}")
        if j in (0, 4):
            a.set_ylabel("平均绝对差 (nt)")
        if j == 7:
            a.axhline(0, color=GREY, ls="--", lw=0.9)
            a.set_ylim(-38, 38)
            a.set_title(
                "h    同一横轴，平均偏差 (nt)",
                loc="left",
                fontsize=10,
                weight="bold",
            )
        else:
            a.set_ylim(0, 40 if j == 6 else 26)
        for n, color, marker in zip(LENGTHS, COLORS, "os^Dpv", strict=True):
            rows = [
                r
                for r in d["curves"]
                if int(r["nt"]) == n and r["metric"] == metric and int(r["n"]) >= 20
            ]
            x = [float(r["center"]) for r in rows]
            y = [float(r["signed_nt" if j == 7 else "abs_nt"]) for r in rows]
            a.plot(x, y, color=color, marker=marker, lw=1.35, ms=4.3, label=f"{n} nt")
        a.locator_params(axis="x", nbins=4)
        a.tick_params(labelsize=8.5)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        ncol=6,
        bbox_to_anchor=(0.5, 0.897),
    )
    foot(
        fig,
        "a–g  平均绝对差。    h  平均偏差为预测减标称。"
        "并列取值保留在同一箱，少于 20 条的分箱只在表中列出。"
        "g 与 h 的横轴和模型积分共用原计时。",
    )
    return fig


def zero_plot(plt, d):
    """Draw empirical threshold proportions and Wilson intervals for sparse events."""
    fig, axes = canvas(
        plt,
        "0 nt 对照的回归输出与状态错分",
        "998 条有效预测    /    保留原始回归值    /    另外 2 条因缺少有效计时而无预测",
        (10.5, 4.6),
        1,
        2,
        wspace=0.35,
    )
    a, b = axes
    panel(a, "a    超过指定阈值的比例 (%)")
    panel(b, "b    三项事件比例与 Wilson 95% 区间")
    keys = ["above5", "above10", "wrong"]
    for name, label, color, marker, offset in [
        ("hard_negative", "有电平支持", ORANGE, "s", 0.12),
        ("without_support", "无电平支持", BLUE, "o", -0.12),
    ]:
        r = next(row for row in d["zero"] if row["group"] == name)
        rows = [
            row
            for row in d["zero_curve"]
            if row["group"] == name and 0.25 <= float(row["threshold"]) <= 20
        ]
        a.plot(
            [float(row["threshold"]) for row in rows],
            [100 * float(row["above"]) for row in rows],
            color=color,
            lw=1.7,
            marker=marker,
            ms=4,
            markevery=4,
            label=f"{label}  (n = {r['n']})",
        )
        for k, key in enumerate(keys):
            val, low, high = [
                100 * float(r[key + "_" + s]) for s in ["rate", "lo", "hi"]
            ]
            y = 2 - k + offset
            b.hlines(y, low, high, color=color, lw=1.55)
            b.scatter(val, y, color=color, marker=marker, s=28)
            b.text(
                high + 0.16,
                y,
                f"{int(r[key])}/{r['n']}",
                va="center",
                color=color,
                fontsize=8.7,
            )
    a.set(
        xlim=(0, 20.2),
        ylim=(0, 17),
        xticks=[0, 5, 10, 15, 20],
        xlabel="原始回归阈值 (nt)",
    )
    a.legend(loc="upper right")
    b.set_yticks([2, 1, 0], ["超过 5 nt", "超过 10 nt", "状态错分"])
    b.set(xlim=(0, 9.45), ylim=(-0.45, 2.45), xlabel="占该组有效预测的比例 (%)")
    b.grid(False)
    b.grid(axis="x", color="#DFE7ED", lw=0.65)
    foot(
        fig,
        "a  按 0.25 nt 步长从 0.25 到 20 nt 计算严格超限比例。    "
        "b  数字为事件数 / 有效预测数。回归超限与状态错分可出现在不同读段。",
    )
    return fig


def adjusted_plot(plt, d):
    """Show adjusted estimates and sensitivity to omitting one source file."""
    from matplotlib.lines import Line2D

    fig, axes = canvas(
        plt,
        "控制标称长度、来源文件和其他风险后的差异",
        "5,998 条正长度预测   /   36 个标称长度与来源文件组合   /   "
        "同时纳入八项风险及缺失指示项",
        (11.25, 5.45),
        1,
        3,
        wspace=0.17,
    )
    fig.subplots_adjust(left=0.19)
    idx = {(r["spec"], r["outcome"], r["term"]): r for r in d["coefficients"]}
    for j, (a, metric, title, scale) in enumerate(
        zip(
            axes,
            ["abs_nt", "within10", "signed_nt"],
            ["a    平均绝对差 (nt)", "b    落入 ±10 nt (百分点)", "c    平均偏差 (nt)"],
            [1, 100, 1],
            strict=True,
        )
    ):
        panel(a, title)
        a.set_yticks(
            range(len(RISKS)), list(RISKS.values()) if j == 0 else [""] * len(RISKS)
        )
        a.set_ylim(len(RISKS) - 0.5, -0.5)
        a.axvline(0, color=GREY, ls="--", lw=0.9)
        a.set_xlabel("触发组减未触发组")
        for i, term in enumerate(RISKS):
            row = idx["main", metric, term]
            color = ORANGE if float(row["q_bh"]) < 0.05 else BLUE
            value, lo, hi = [scale * float(row[k]) for k in ("coef", "lo", "hi")]
            a.hlines(i, lo, hi, color=color, lw=1.6)
            a.scatter(value, i, s=31, color=color, zorder=3)
            omit = [
                scale * float(idx[f"omit_{k}", metric, term]["coef"])
                for k in range(1, 7)
            ]
            a.scatter(
                omit, np.full(6, i + 0.20), s=18, color=GREY, marker="|", linewidth=1
            )
        a.margins(x=0.1)
        a.locator_params(axis="x", nbins=5)
    handles = [
        Line2D([], [], marker="o", color=c, label=s)
        for c, s in [(ORANGE, "BH 校正后 q < 0.05"), (BLUE, "q ≥ 0.05")]
    ]
    handles.append(
        Line2D([], [], color=GREY, marker="|", ls="", label="依次移除一个文件的估计")
    )
    fig.legend(
        handles=handles,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.55, 0.87),
        fontsize=9.2,
    )
    fig.subplots_adjust(top=0.73)
    foot(
        fig,
        "点和线段为模型系数与 HC3 95% 区间。三个结局共 24 项检验统一校正。"
        "偏差按预测减标称计算。文件来自同一次采集。",
    )
    return fig


def main(name):
    """Create PNG, editable SVG and embedded-font PDF, recording all hashes."""
    started = datetime.now(UTC).isoformat()
    data, dest = prepare(name)
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.font_manager import FontProperties, findfont
    from matplotlib.text import Text

    font = FontProperties(
        fname=findfont("Noto Sans CJK JP", fallback_to_default=False)
    ).get_name()
    mpl.rcParams.update(
        {
            "font.family": font,
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "axes.edgecolor": "#9EB1BF",
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": GREY,
            "ytick.color": GREY,
            "legend.frameon": False,
            "legend.fontsize": 9.5,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "svg.hashsalt": "holypoly-validation",
            "axes.labelpad": 5,
        }
    )
    plots = {
        "01_tiers": tier_plot,
        "02_flags": risk_plot,
        "03_curves": curve_plot,
        "04_zero": zero_plot,
        "05_adjusted": adjusted_plot,
    }
    files = {}
    # Matplotlib's Type 42 export requires TrueType outlines, not CFF fonts.
    pdf_fonts = ["DejaVu Sans", "Droid Sans Fallback"]
    for family in pdf_fonts:
        findfont(family, fallback_to_default=False)
    combined = dest / "validation.pdf"
    with PdfPages(combined, metadata={"Title": "V5-A 与第 15 轮验证集"}) as book:
        for prefix, render in plots.items():
            fig = render(plt, data)
            for ext in ("png", "svg", "pdf"):
                if ext == "pdf":
                    for label in fig.findobj(Text):
                        label.set_fontfamily(pdf_fonts)
                    book.savefig(fig)
                path = dest / f"{prefix}.{ext}"
                fig.savefig(path, dpi=210, facecolor="white")
                files[path.name] = digest(path)
            print(prefix, flush=True)
            plt.close(fig)
    files[combined.name] = digest(combined)
    metadata = dict(
        started=started,
        finished=datetime.now(UTC).isoformat(),
        command=sys.argv,
        python=sys.version,
        matplotlib=mpl.__version__,
        numpy=np.__version__,
        font=font,
        pdf_fonts=pdf_fonts,
        code=digest(HERE / "plot.py"),
        analysis=digest(dest.parent / "analysis.json"),
        sha256=files,
    )
    (dest / "figures.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-name", required=True)
    main(parser.parse_args().output_name)

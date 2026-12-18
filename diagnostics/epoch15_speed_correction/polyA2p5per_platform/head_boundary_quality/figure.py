"""Plot paired attribution and independent QC flags from anonymous tables."""

from pathlib import Path

import numpy as np
from followup_plot import BLUE, GREY, RED, TEAL, canvas, export, style
from plot import load


def main():
    """Display the exact accounting and separate read coverage and conflicts."""
    folder = Path(__file__).parent / "tables"
    style()
    fig, (a, b, c, d) = canvas(
        "polyA2p5per    |    长度 head 的边界效应与质量复核",
        "第 15 轮冻结推理。A、B 为末端截去 96 ms 的配对实验，"
        "误差线为读段重抽样 95% 区间。"
        "C、D 复核 2,100 条既有读段。",
    )
    mass = load(folder / "mass.tsv")
    windows = load(folder / "windows.tsv")
    qc = load(folder / "quality.tsv")
    a.set_title("A    长平台的远端 gate 变化来自重新编码", loc="left")
    for branch, label, color, step in [
        ("head", "仅长度 head", BLUE, -3),
        ("full", "整模型", TEAL, 3),
    ]:
        rows = [
            next(
                r
                for r in windows
                if r["field"] == branch + "_gate_end"
                and r["group"] == "long"
                and r["shift"] == "80"
                and r["zone"] == zone
            )
            for zone in ["w0", "w80", "w160"]
        ]
        y, lo, hi = np.array(
            [[float(r[k]) for k in ("mean", "lo", "hi")] for r in rows]
        ).T
        x = np.array([36, 132, 228])
        a.errorbar(
            x + step,
            y,
            yerr=[y - lo, hi - y],
            marker="o",
            color=color,
            label=label,
            capsize=4,
            lw=2,
        )
    a.set(
        xticks=x,
        xlabel="窗口中心距新末端（ms）",
        ylabel="保留窗口的平均 gate 变化",
        ylim=(-0.03, 0.35),
    )
    a.legend(loc="upper left", frameon=False)
    b.set_title("B    被移除的积分与保留帧的响应", loc="left")
    for group, shift, color, label in [
        ("long", -0.17, TEAL, "长平台（85）"),
        ("short", 0.17, BLUE, "其余（157）"),
    ]:
        rows = [
            next(
                r
                for r in mass
                if r["field"] == field
                and r["group"] == group
                and r["side"] == "end"
                and r["shift"] == "80"
            )
            for field in ["removed", "head_change", "reencode_change", "net"]
        ]
        y, lo, hi = np.array(
            [[float(r[k]) for k in ("mean", "lo", "hi")] for r in rows]
        ).T
        y[0], lo[0], hi[0] = -y[0], -hi[0], -lo[0]
        b.bar(
            np.arange(4) + shift,
            y,
            0.32,
            label=label,
            color=color,
            yerr=[y - lo, hi - y],
            error_kw={"elinewidth": 1, "capsize": 3},
        )
    b.axhline(0, color=GREY, lw=0.7)
    b.set(
        xticks=np.arange(4),
        xticklabels=["移除", "head 变化", "重编码增量", "净变化"],
        ylabel="平均积分变化（nt）",
        ylim=(-43, 51),
    )
    b.legend(loc="upper center", ncol=2, frameon=False, fontsize=9)
    c.set_title("C    形态证据覆盖与 0 nt 冲突", loc="left")
    for group, n, shift, label, color in [
        ("positive", 1800, -0.18, "正长度", TEAL),
        ("0", 300, 0.18, "0 nt", RED),
    ]:
        y = [
            100
            * int(next(r["n"] for r in qc if r["subset"] == s and r["group"] == group))
            / n
            for s in ["strict", "supported"]
        ]
        bars = c.bar(np.arange(2) + shift, y, 0.34, label=label, color=color)
        c.bar_label(bars, fmt="%.1f", padding=2, color=color)
    c.set(
        xticks=[0, 1],
        xticklabels=["原严格等级", "连续性＋电平证据"],
        ylabel="读段占比（%）",
        ylim=(0, 118),
        yticks=np.arange(0, 101, 20),
    )
    c.legend(frameon=False, loc="upper left")
    d.set_title("D    正长度读段按证据来源分组", loc="left")
    categories = ["retained", "extended", "rediscovered", "unresolved"]
    rows = [
        next(
            r
            for r in qc
            if r["group"] == "positive"
            and r["subset"] == ("reason_" + k if k != "unresolved" else k)
        )
        for k in categories
    ]
    y = [float(r["mae"]) for r in rows]
    bars = d.bar(np.arange(4), y, 0.62, color=[TEAL, TEAL, TEAL, RED])
    d.bar_label(bars, fmt="%.2f", padding=2)
    labels = [
        f"{label}（{row['valid']}）"
        for label, row in zip(["保留", "延伸", "重搜", "未支持"], rows, strict=True)
    ]
    d.set(
        xticks=np.arange(4),
        xticklabels=labels,
        ylabel="相对标称的平均绝对差（nt）",
        ylim=(0, 50),
    )
    d.tick_params(axis="x", labelsize=9)
    fig.text(
        0.04,
        0.024,
        "A 固定 81 条长平台。C 两类证据分别保留。"
        "D 括号内为有效预测数，缺少逐读段长度真值。"
        "同次采集，仅正向读段。",
        size=10,
        color=GREY,
    )
    export(fig, folder, "summary")


if __name__ == "__main__":
    main()

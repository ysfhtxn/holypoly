"""Render anonymized position and feature comparisons using numerical x axes."""

import os
import sys
from pathlib import Path

import numpy as np
from followup_plot import BLUE, GREY, RED, TEAL, canvas, export, style
from plot import load


def col(rows, name):
    """Get one numeric column in the given order."""
    return np.array([float(row[name]) for row in rows])


def error(axis, x, rows, key, delta, label, color):
    """Show stratified paired 95% ranges in percentage points."""
    y = 100 * col(rows, key)
    lo = 100 * col(rows, key + "_lo")
    hi = 100 * col(rows, key + "_hi")
    axis.vlines(x + delta, lo, hi, color=color, lw=1.6)
    axis.scatter(x + delta, y, label=label, c=color, s=39, zorder=3)


def spread(folder, out):
    """Compare the randomized layout and the observed fixed-left variance."""
    rows = [r for r in load(folder / "variance.tsv") if r["rule"] == "original"]
    x = col(rows, "group")
    fig, (a, b, c, d) = canvas(
        "polyA2p5per   |   完整候选平移与预测离散程度",
        "第 15 轮冻结推理，2,096 条计时有效读段。"
        "五个位置位于可移动范围的 0%、25%、50%、75% 和 100%。",
    )
    a.set_title("A    同一读段相对左对齐的长度变化", loc="left")
    effects = load(folder / "effects.tsv")
    for arm, label, color in [
        ("one", "右移 12 点", GREY),
        ("center", "居中", TEAL),
        ("right", "靠右", RED),
    ]:
        vals = [
            next(
                float(r["abs_nt"])
                for r in effects
                if r["arm"] == arm and r["group"] == str(int(v))
            )
            for v in x
        ]
        a.plot(x, vals, "o-", label=label, color=color)
    a.set_ylabel("平均绝对变化（nt）")
    a.legend(frameon=False, ncol=3, fontsize=9)
    b.set_title("B    不同放置方法的组内标准差", loc="left")
    for name, label, color in [
        ("left_sd", "左对齐", BLUE),
        ("mean_sd", "五位置均值", TEAL),
        ("position_rms", "同读段跨位置", RED),
    ]:
        b.plot(x, col(rows, name), "o-", color=color, label=label)
    b.set_ylabel("标准差或均方根（nt）")
    b.legend(frameon=False, ncol=3, fontsize=9)
    c.set_title("C    随机放置时，同一读段的位置方差占比", loc="left")
    error(c, x, rows, "share", -1.3, "全部五位置", BLUE)
    error(c, x, rows, "inner_share", 1.3, "仅三个内部位置", TEAL)
    c.set_ylabel("方差占比（%）")
    c.legend(frameon=False, ncol=2, fontsize=9)
    d.set_title("D    正长度组五位置平均后的方差降幅", loc="left")
    d.axhline(0, lw=1, color=GREY)
    error(d, x[1:], rows[1:], "left_relative_change", 0, "降幅", RED)
    d.set_ylabel("方差降幅（%，负值为增大）")
    for axis in (a, b, c, d):
        axis.set(xticks=x, xlabel="构建标称长度（nt）", xlim=(-8, 158))
    d.set(xticks=x[1:], xlim=(12, 158))
    fig.text(
        0.05,
        0.018,
        "B 红线为同一读段位置方差均值的平方根。"
        "C、D 误差线为配对重抽 95% 区间。D 另列 0 nt 组方差增幅为 630%。",
        color=GREY,
        size=10,
    )
    export(fig, out, "dispersion")


def mechanism(folder, out):
    """Show aligned representations and actual downstream intervention effects."""
    rows = load(folder / "analysis/layers.tsv")
    controls = load(folder / "controls/summary.tsv")
    fig, (a, b, c, d) = canvas(
        "polyA2p5per   |   平移后，哪些特征和预测发生变化",
        "A、B 比较左对齐与居中。"
        "C、D 使用按文件等量抽取的 216 条读段及 96 条正长度长平台，两组有重叠。",
    )
    a.set_title("A    卷积和各 Transformer 层的特征差异", loc="left")
    b.set_title("B    逐帧 gate 和 rate 的绝对变化", loc="left")
    c.set_title("C    替换第 k 层有效特征后残留的长度差", loc="left")
    d.set_title("D    改变注意力上下文后的长度差", loc="left")
    part = [r for r in rows if r["group"] == "positive" and r["arm"] == "center"]
    for field, label, color in [
        ("front", "前端", RED),
        ("inner", "内部", TEAL),
        ("back", "后端", BLUE),
    ]:
        a.plot(np.arange(20), col(part, field), ".-", color=color, label=label)
    a.set(
        xticks=[0, 3, 6, 9, 12, 15, 19],
        xticklabels=["卷积", 3, 6, 9, 12, 15, "上采样"],
        ylabel="平均 1 − 余弦相似度",
    )
    a.tick_params(axis="x", labelsize=9)
    a.legend(frameon=False, ncol=3, fontsize=9)
    effects = load(folder / "analysis/effects.tsv")
    block = sorted(
        [r for r in effects if r["group"].isdigit() and r["arm"] == "center"],
        key=lambda r: int(r["group"]),
    )
    x = col(block, "group")
    for key, label, color in [("abs_dg", "gate", TEAL), ("abs_dr", "rate", BLUE)]:
        b.plot(x, col(block, key), "o-", label=label, color=color)
    b.set(xticks=x, xlabel="构建标称长度（nt）", ylabel="逐条平均绝对变化")
    b.legend(frameon=False)
    for group, label, color, delta in [
        ("random", "按文件抽取", BLUE, -0.17),
        ("long", "正长度长平台", RED, 0.17),
    ]:
        g = [r for r in controls if r["group"] == group]
        effect = [next(r for r in g if r["arm"] == f"restore{k}") for k in range(19)]
        c.plot(np.arange(19), col(effect, "abs_nt"), ".-", color=color, label=label)
        c.axhline(
            float(
                next(
                    r["abs_nt"]
                    for r in g
                    if r["arm"] == "center" and r["ref"] == "left"
                )
            ),
            ls="--",
            lw=1,
            color=color,
        )
        pairs = [
            ("center", "left"),
            ("restore0", "left"),
            ("center_masked", "left_masked"),
            ("fixed_masked", "left_masked"),
            ("rope128", "left"),
        ]
        chosen = [next(r for r in g if (r["arm"], r["ref"]) == pair) for pair in pairs]
        x = np.arange(5) + delta
        d.bar(x, col(chosen, "abs_nt"), width=0.33, color=color, label=label)
        d.vlines(
            x, col(chosen, "abs_lo"), col(chosen, "abs_hi"), color="#1A303D", lw=1.4
        )
    c.set(
        xticks=np.arange(0, 19, 3),
        xlabel="替换层 k（0 为卷积输出）",
        ylabel="相对原左对齐平均绝对差（nt）",
    )
    c.legend(
        frameon=False, ncol=2, fontsize=9, loc="upper right", bbox_to_anchor=(1, 0.91)
    )
    d.set(
        xticks=np.arange(5),
        xticklabels=["原平移", "固定卷积", "屏蔽补零", "两者联合", "仅改编号"],
        ylabel="配对平均绝对差（nt）",
    )
    d.tick_params(axis="x", labelsize=9)
    d.legend(frameon=False, fontsize=9)
    fig.text(
        0.05,
        0.019,
        "A 为正长度组，按读段等权。C 虚线表示未替换时的差值。"
        "D 屏蔽补零只限制注意力的键和值，误差线为配对重抽 95% 区间。",
        size=10,
        color=GREY,
    )
    export(fig, out, "mechanism")


def main():
    """Write new plots only under the configured external evaluation directory."""
    root = Path(sys.argv[1]).resolve(strict=True)
    base = Path(os.environ["HOLYPOLY_WORK_ROOT"]).resolve(strict=True)
    raw = Path(os.environ["HOLYPOLY_DATA_ROOT"]).resolve(strict=True)
    assert root.is_relative_to(
        base / "results/training_evaluation"
    ) and not root.is_relative_to(raw)
    folder = root / "figures"
    folder.mkdir()
    style()
    spread(root / "analysis", folder)
    mechanism(root, folder)


if __name__ == "__main__":
    main()

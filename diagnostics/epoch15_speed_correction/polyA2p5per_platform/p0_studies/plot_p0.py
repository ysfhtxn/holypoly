"""Draw the three studies from aggregate tables only."""

import sys
from pathlib import Path

import numpy as np
from followup_plot import BLUE, GREY, RED, TEAL, canvas, export, style
from plot import load


def main(folder):
    """Show within-length profiles, intervention trade-offs and current evidence."""
    style()
    fig, (a, b, c, d) = canvas(
        "polyA2p5per   |   第 15 轮平台内部计时与连续性",
        "A、B 在 150 nt 标称组内比较，逐读段计算后取中位数。"
        "C 相对完整积分，负值表示平均绝对差减小。D 为形态证据覆盖率。",
    )
    a.set_title("A    150 nt 组的平台内相对 move 密度", loc="left")
    b.set_title("B    同组模型积分速率", loc="left")
    curves = load(folder / "thirds.tsv")
    for panel, field, label, top in [
        (a, "rel_density", "相对普通计时的 move 密度", 0.72),
        (b, "flux", "积分速率（nt / ms）", 0.5),
    ]:
        for key, name, color in [
            ("long", "长平台", RED),
            ("shorter", "其余平台", BLUE),
        ]:
            rows = [r for r in curves if r["group"] == "150" and r["subset"] == key]
            x = np.arange(3)
            y = [float(r[field]) for r in rows]
            panel.plot(
                x, y, "o-", lw=2.3, label=f"{name}（{rows[0]['n']} 条）", color=color
            )
            for i, num in enumerate(y):
                above = (key == "shorter") != (field == "rel_density" and i == 2)
                panel.text(
                    i,
                    num + 0.045 * top if above else num - 0.1 * top,
                    f"{num:.2f}",
                    color=color,
                    ha="center",
                    fontsize=9,
                )
        panel.set(
            xticks=x,
            xticklabels=["前段", "中段", "后段"],
            xlim=(-0.15, 2.15),
            ylim=(0, top),
            ylabel=label,
        )
        panel.legend(loc="upper right", ncol=2, fontsize=9, frameon=False)
    c.set_title("C    疑似停滞段减权 25% 的影响", loc="left")
    stats = load(folder / "paired_ci.tsv")
    c.axvline(0, ls="--", lw=1, color=GREY)
    labels = []
    for index, (key, subset, label) in enumerate(
        [
            ("positive", "long", "全部长平台"),
            ("150", "long", "150 nt 长平台"),
            ("positive", "shorter", "其余平台"),
            ("positive", "unique", "全部唯一平台"),
        ]
    ):
        row = next(
            r
            for r in stats
            if r["group"] == key
            and r["subset"] == subset
            and r["method"] == "main_25"
            and r["control"] == "predicted_length_nt"
        )
        est, lo, hi = [float(row[q]) for q in ("mae", "mae_lo", "mae_hi")]
        c.errorbar(
            est,
            index,
            xerr=[[est - lo], [hi - est]],
            color=TEAL if hi < 0 else BLUE,
            marker="o",
            lw=2,
            capsize=4,
        )
        c.text(hi + 0.35, index, f"{est:+.2f}", va="center", size=9)
        labels.append(label)
    c.set(
        yticks=np.arange(4),
        yticklabels=labels,
        xlim=(-10, 7),
        ylim=(3.55, -0.55),
        xlabel="平均绝对差的变化（nt），95% 配对重抽样区间",
    )
    c.tick_params(axis="y", labelsize=9)
    d.set_title("D    连续性恢复与电平复核", loc="left")
    scores = load(folder / "levels.tsv")
    steps = [("original", "duration"), ("veto", "duration"), ("veto", "pa")]
    for key, offset, label, color in [
        ("positive", -0.18, "正长度", TEAL),
        ("0", 0.18, "0 nt", RED),
    ]:
        vals = []
        for k, mode in steps:
            row = next(
                r
                for r in scores
                if r["group"] == key
                and r["scope"] == "all"
                and r["method"] == k
                and r["mode"] == mode
                and float(r["width"]) in [0, 3]
            )
            vals.append(100 * int(row["match"]) / int(row["n"]))
        bars = d.bar(np.arange(3) + offset, vals, 0.33, label=label, color=color)
        d.bar_label(bars, fmt="%.1f", padding=2, fontsize=9, color=color)
    d.set(
        xticks=np.arange(3),
        xticklabels=["原并集", "恢复后", "再核对电平"],
        ylim=(0, 126),
        yticks=np.arange(0, 101, 20),
        ylabel="有证据的读段比例（%）",
    )
    d.legend(loc="upper center", frameon=False, ncol=2, fontsize=9)
    fig.subplots_adjust(left=0.123, wspace=0.32)
    fig.text(
        0.05,
        0.027,
        "move 间隔受 basecalling 影响。D 各方案均要求候选内连续段至少 8 ms。"
        "构建标称仅用于分组与事后比较，缺少逐读段真实长度及速度。",
        size=10,
        color=GREY,
    )
    export(fig, folder, "p0")


if __name__ == "__main__":
    main(Path(sys.argv[1]))

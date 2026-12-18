"""Publication-sized diagnostic overview from aggregate counts, no read IDs."""

import sys
from pathlib import Path

import numpy as np
from followup_plot import BLUE, GREY, RED, TEAL, canvas, export, style
from plot import load


def means(rows):
    """Return paired point estimates and asymmetric intervals."""
    y, low, high = np.array(
        [[float(r[k]) for k in ("delta", "lo", "hi")] for r in rows]
    ).T
    return y, [y - low, high - y]


def main(folder):
    """Visualize paired position effects and the direction of speed correction."""
    style()
    fig, (a, b, c, d) = canvas(
        "polyA2p5per   |   新文件上的平台、位置与速度验证",
        "第 15 轮冻结模型，文件 7、9、11。构建标称用于分组和事后比较。"
        "B、C、D 的误差线为读段配对重抽样的 95% 区间。",
    )
    a.set_title("A    独立文件中的平台证据", loc="left")
    records = load(folder / "01_coverage.tsv")
    for key, side, color, name in [
        ("positive", -0.18, TEAL, "正长度覆盖"),
        ("0", 0.18, RED, "0 nt 冲突"),
    ]:
        values = [
            100
            * float(
                next(
                    r["rate"]
                    for r in records
                    if r["group"] == key
                    and r["subset"] == "all"
                    and r["method"] == method
                )
            )
            for method in ("original_duration", "veto_duration", "veto_pa")
        ]
        bars = a.bar(np.arange(3) + side, values, 0.34, color=color, label=name)
        a.bar_label(bars, padding=2, fmt="%.1f", color=color, fontsize=9)
    a.set(
        xticks=np.arange(3),
        xticklabels=["初始并集", "连续性恢复", "恢复＋电平复核"],
        ylabel="有证据比例（%）",
        ylim=(0, 128),
        yticks=np.arange(0, 101, 20),
    )
    a.legend(frameon=False, loc="upper center", ncol=2, fontsize=9)
    b.set_title("B    截去 96 ms 时，同一窗口中的 gate 变化", loc="left")
    distances = load(folder / "02_distance.tsv")
    for method, label, color, dx in [
        ("end", "截后端", TEAL, -4),
        ("front", "截前端", BLUE, 0),
        ("replace", "替换尾部", GREY, 4),
    ]:
        rows = [
            r
            for r in distances
            if r["group"] == "long"
            and float(r["shift_ms"]) == 96
            and r["field"] == "gate"
            and r["arm"] == method
            and r["control"] == "reference"
        ]
        y, err = means(rows)
        x = np.array([float(r["offset_ms"]) + 36 for r in rows])
        b.errorbar(
            x + dx, y, yerr=err, color=color, marker="o", label=label, capsize=3, lw=1.9
        )
    b.axhline(0, ls="--", color=GREY, lw=0.8)
    b.set(
        xticks=x,
        ylim=(-0.075, 0.35),
        xlabel="窗口中心距拟截点（ms）",
        ylabel="平均 gate 变化",
    )
    b.legend(frameon=False, fontsize=9, loc="upper left")
    c.set_title("C    末端与前端裁切的配对差异", loc="left")
    labels = []
    for index, (name, label) in enumerate(
        [
            ("long", "长平台"),
            ("short", "其余平台"),
            ("long150", "150 nt 长平台"),
            ("short150", "150 nt 其余"),
        ]
    ):
        row = next(
            r
            for r in distances
            if r["group"] == name
            and float(r["shift_ms"]) == 96
            and r["field"] == "gate"
            and r["arm"] == "end"
            and r["control"] == "front"
            and float(r["offset_ms"]) == 192
        )
        y, err = means([row])
        c.errorbar(
            y,
            [index],
            xerr=err,
            marker="o",
            capsize=4,
            color=TEAL if index % 2 == 0 else BLUE,
        )
        labels.append(label + f"（{row['n']}）")
    c.set(
        yticks=np.arange(4),
        yticklabels=labels,
        ylim=(3.5, -0.5),
        xlim=(-0.02, 0.3),
        xlabel="距拟截点约 228 ms 处的 gate 差（截后端 − 截前端）",
    )
    c.tick_params(axis="y", labelsize=9)
    c.axvline(0, ls="--", color=GREY, lw=0.8)
    d.set_title("D    改变速度分母后各组绝对差的变化", loc="left")
    records = load(folder / "03_performance.tsv")
    lengths = np.array([20, 40, 60, 80, 100, 150])
    for method, name, color, dx in [
        ("half", "半强度", TEAL, -1.6),
        ("reliable", "可靠性", BLUE, 1.6),
    ]:
        rows = [
            next(
                r
                for r in records
                if r["subset"] == "all"
                and r["group"] == str(n)
                and r["method"] == method
            )
            for n in lengths
        ]
        values, lo, hi = np.array(
            [[float(r[key]) for key in ["mae_delta", "mae_lo", "mae_hi"]] for r in rows]
        ).T
        d.errorbar(
            lengths + dx,
            values,
            yerr=[values - lo, hi - values],
            marker="o",
            color=color,
            label=name,
            capsize=3,
            lw=1.8,
        )
    d.axhline(0, ls="--", lw=0.8, color=GREY)
    d.set(
        xticks=lengths,
        ylim=(-8.7, 3.4),
        xlabel="poly(A) 标称长度（nt）",
        ylabel="平均绝对差变化（nt）",
    )
    d.legend(frameon=False, loc="lower left", fontsize=9)
    fig.subplots_adjust(left=0.14, wspace=0.32, hspace=0.56)
    fig.text(
        0.05,
        0.023,
        "A 各方案均要求至少 8 ms。B 固定 81 条长平台。C 括号内为读段数。"
        "D 负值表示相对原分母改善。"
        "同次采集，缺少逐读段长度及边界真值。",
        color=GREY,
        fontsize=9.6,
    )
    export(fig, folder, "summary")


if __name__ == "__main__":
    main(Path(sys.argv[1]))

"""Plot matched training contrasts and the gate and rate attribution."""

import sys
from pathlib import Path

import numpy as np
from followup_plot import BLUE, GREY, RED, TEAL, canvas, export, style
from plot import METHODS, load


def main(folder):
    """Show per-order changes next to the bootstrap on distinct evaluation IDs."""
    style()
    ci = load(folder / "contrasts.tsv")
    mechanism = load(folder / "mechanisms.tsv")
    fig, (a, b, c, d) = canvas(
        "第 15 轮  |  同一推理分母下，短训增加了多少收益",
        "对照组继续使用原分母训练，评估时使用对应校正。两种顺序各 112 步。"
        "A 验证 288 条正长度，B 旧测试 144 条正长度。",
    )
    labels = []
    conditions = []
    for src in ("A", "B"):
        for arm in ("half", "stable"):
            conditions.append((src, arm))
            labels.append(src + " " + METHODS[arm][0])
    for ax, field, scale, title, ylabel in [
        (a, "mae", 1, "A    MAE 变化，负值更好", "MAE 变化（nt）"),
        (b, "within10", 100, "B    ±10 nt 比例变化，正值更好", "变化（百分点）"),
    ]:
        ax.set_title(title, loc="left")
        ax.axhline(0, color=GREY, lw=1)
        for i, (src, arm) in enumerate(conditions):
            row = next(
                x
                for x in ci
                if x["contrast"] == "training"
                and x["source"] == src
                and x["arm"] == arm
                and x["field"] == field
                and x["group"] == "positive"
            )
            y, lo, hi, u, v = [
                float(row[k]) * scale for k in ("delta", "lo", "hi", "first", "second")
            ]
            ax.errorbar(
                i,
                y,
                yerr=[[y - lo], [hi - y]],
                fmt="o",
                capsize=4,
                color=METHODS[arm][1],
            )
            ax.scatter(
                [i - 0.12, i + 0.12], [u, v], s=25, c=[BLUE, GREY], marker="x", lw=1.3
            )
        ax.set(
            xticks=np.arange(4), xticklabels=labels, ylabel=ylabel, xlim=(-0.45, 3.45)
        )
        ax.margins(y=0.16)
    c.set_title("C    积分变化的逐条绝对值均值", loc="left")
    for i, field in enumerate(("abs_gate", "abs_rate")):
        y = [
            np.mean(
                [
                    float(x[field])
                    for x in mechanism
                    if x["source"] == src
                    and x["arm"] == arm
                    and x["group"] == "positive"
                ]
            )
            for src, arm in conditions
        ]
        c.bar(
            np.arange(4) + (i - 0.5) * 0.34,
            y,
            width=0.32,
            color=[TEAL, RED][i],
            label=["gate", "rate"][i],
        )
    c.set(xticks=np.arange(4), xticklabels=labels, ylabel="平均绝对贡献（nt）")
    c.legend(frameon=False, ncol=2)
    c.set_ylim(0, c.get_ylim()[1] * 1.25)
    d.set_title("D    分长度的 MAE 变化", loc="left")
    nt = [20, 40, 60, 80, 100, 150]
    for src, arm in conditions:
        y = [
            float(
                next(
                    x["delta"]
                    for x in ci
                    if x["group"] == str(n)
                    and x["contrast"] == "training"
                    and x["source"] == src
                    and x["arm"] == arm
                    and x["field"] == "mae"
                )
            )
            for n in nt
        ]
        d.plot(
            nt,
            y,
            marker="o" if src == "A" else "^",
            ls="-" if src == "A" else "--",
            color=METHODS[arm][1],
            label=src + " " + METHODS[arm][0],
            ms=4,
        )
    d.set(xticks=nt, xlabel="poly(A) 标称长度（nt）", ylabel="MAE 变化（nt）")
    d.axhline(0, color=GREY, lw=1)
    d.legend(frameon=False, ncol=2, fontsize=8.4)
    fig.text(
        0.05,
        0.033,
        "圆点为两种训练顺序的平均变化，叉号为各顺序结果。"
        "95% 区间按读段配对重抽样，不覆盖训练随机性或新批次变异。",
        size=10,
        color=GREY,
    )
    export(fig, folder, "training")


if __name__ == "__main__":
    main(Path(sys.argv[1]))

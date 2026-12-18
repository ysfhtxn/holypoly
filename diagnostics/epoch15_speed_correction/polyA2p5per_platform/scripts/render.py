"""Plot selection versus coverage, head overlap and platform-only ablations."""

import sys
from pathlib import Path

import numpy as np
from followup_plot import BLUE, GREY, RED, TEAL, canvas, export, style
from plot import load


def main(folder):
    """Draw aggregate diagnostics with actual nt locations."""
    style()
    fig, (a, b, c, d) = canvas(
        "2p5per  |  无标称长度的平台质量评价",
        "第 15 轮冻结推理。文件 8、10、12 各组各 100 条，单独评估 0 nt。"
        "标称组间距按实际长度绘制。",
    )
    metrics = load(folder / "metrics.tsv")
    ci = load(folder / "standardized.tsv")
    whatif = load(folder / "counterfactuals.tsv")
    xt = [20, 40, 60, 80, 100, 150]
    a.set_title("A    各标称组的读段保留率", loc="left")
    b.set_title("B    等权 MAE 与读段覆盖率", loc="left")
    c.set_title("C    仅跨 head 的平台与近界子集", loc="left")
    d.set_title("D    相同读段的积分范围敏感性", loc="left")
    for ax in (a, c, d):
        ax.set(xticks=xt, xlabel="poly(A) 标称长度（nt）", xlim=(15, 155))
    for name, label, color in [
        ("all", "全部", GREY),
        ("unique", "唯一平台", BLUE),
        ("primary", "严格", TEAL),
        ("extended5", "严格 + 近界", RED),
    ]:
        y = [
            100
            * float(
                next(
                    r["coverage"]
                    for r in metrics
                    if r["tier"] == name and r["group"] == str(n)
                )
            )
            for n in xt
        ]
        if name != "all":
            a.plot(xt, y, marker="o", lw=2, color=color, label=label)
        row = next(
            r
            for r in ci
            if r["field"] == "mae" and r["tier"] == name and r["group"] == "macro"
        )
        val, lo, hi = [float(row[k]) for k in ("estimate", "lo", "hi")]
        b.errorbar(
            [np.mean(y)],
            [val],
            yerr=[[val - lo], [hi - val]],
            label=label,
            fmt="o",
            ms=7,
            capsize=5,
            color=color,
        )
    a.legend(loc="upper left", frameon=False, ncol=3, fontsize=9)
    b.legend(loc="best", frameon=False, ncol=2, fontsize=9)
    a.set(ylabel="保留率（%）", ylim=(0, 70))
    b.set(xlabel="正长度覆盖率（%）", ylabel="MAE（nt）", xlim=(0, 110))
    for name, label, color in [
        ("cross_only", "仅跨 head", BLUE),
        ("cross5", "近界子集", TEAL),
    ]:
        sizes = [
            int(
                next(
                    r["n"]
                    for r in metrics
                    if r["tier"] == name and r["group"] == str(n)
                )
            )
            for n in xt
        ]
        c.bar(
            xt, sizes, width=12 if name == "cross_only" else 7, label=label, color=color
        )
    c.set_ylabel("读段数（每组 300 条）")
    c.legend(frameon=False, ncol=2, loc="upper right", fontsize=9)
    c.set_ylim(0, 200)
    for method, label, color in [
        ("predicted_length_nt", "完整候选", BLUE),
        ("inside_nt", "仅平台", RED),
        ("keep_10ms", "平台 ±10 ms", TEAL),
    ]:
        y = [
            float(
                next(
                    r["mae"]
                    for r in whatif
                    if r["subset"] == "total"
                    and r["method"] == method
                    and r["group"] == str(n)
                )
            )
            for n in xt
        ]
        d.plot(xt, y, label=label, color=color, marker="o", lw=2)
    d.set_ylabel("唯一平台组 MAE（nt）")
    d.legend(loc="best", frameon=False, fontsize=9)
    fig.text(
        0.05,
        0.032,
        "B 为按文件和标称组分层重抽样的 95% 区间。"
        "近界为探索性分组。D 仅在原模型输出后拆分贡献，未调整输入或重新训练。",
        size=10,
        color=GREY,
    )
    export(fig, folder, "summary")


if __name__ == "__main__":
    main(Path(sys.argv[1]))

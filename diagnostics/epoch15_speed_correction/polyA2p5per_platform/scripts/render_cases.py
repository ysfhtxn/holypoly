"""Make a read-only review of calibrated current and accumulated prediction."""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from followup_plot import BLUE, DARK, GREY, RED, TEAL, export, style


def main():
    """Show head-relative absolute time and the unaltered total for each example."""
    style()
    data = json.load(sys.stdin)
    fig, axes = plt.subplots(3, 2, figsize=(13, 9))
    fig.subplots_adjust(
        left=0.08, right=0.97, top=0.835, bottom=0.107, wspace=0.24, hspace=0.62
    )
    fig.text(0.045, 0.94, "2p5per  |  从原始电流追踪长度积分", size=19, weight="bold")
    fig.text(
        0.045,
        0.899,
        "虚线为 head 外候选起点，浅绿色为形态支持平台。"
        "所有坐标均相对候选起点，左图保留 15 ms 的上游信号。",
        color=GREY,
    )
    titles = [
        "A   60 nt 组中平台内贡献最大的单平台样本",
        "B   60 nt 近界组中跨界深度接近中位数的样本",
        "C   距平台超过 10 ms 的积分最大的单平台样本",
    ]
    for case, (a, b), title in zip(data, axes, titles, strict=True):
        scale = 1000 / case["fs"]
        x = (np.arange(len(case["signal"])) + case["offset"]) * scale
        duration = x[-1] + scale
        y = np.asarray(case["contribution"])
        ticks = np.minimum(np.arange(len(y) + 1) * case["stride"] * scale, duration)
        for ax in (a, b):
            for start, end in case["intervals"]:
                ax.axvspan(start * scale, end * scale, color="#D1EFE6", zorder=-2)
            ax.axvline(0, ls="--", lw=1, color=RED)
            ax.set(xlim=(x[0], duration), xlabel="时间（ms）")
        a.plot(x, case["signal"], lw=0.5, c=BLUE)
        a.set_title(title, loc="left", fontsize=11)
        a.set_ylabel("电流（pA）")
        b.axhline(case["nt"], ls=":", lw=1.5, c=GREY)
        b.plot(ticks, np.r_[0, y.cumsum()], lw=2.2, c=TEAL)
        b.set_title(
            f"标称 {case['nt']} nt      预测 {case['estimate']:.1f} nt",
            loc="left",
            fontsize=11,
        )
        b.set_ylabel("累计贡献（nt）")
        b.set_ylim(0, max(case["nt"], y.sum()) * 1.12)
    fig.text(
        0.045,
        0.025,
        "单平台实例排除了跨 head 的竞争平台。点线为构建标称值。"
        "这些案例用于解释机制，不代表总体发生率或真实分子边界。",
        color=DARK,
        size=10,
    )
    export(fig, Path(sys.argv[1]), "examples")


if __name__ == "__main__":
    main()

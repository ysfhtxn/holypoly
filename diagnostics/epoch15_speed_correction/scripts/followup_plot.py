"""Visual comparison of matched cohorts, 60-nt signals, and paired fine-tuning."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from plot import METHODS, load

TEAL = "#007A78"
RED = "#BD522E"
BLUE = "#315D91"
DARK = "#163347"
GREY = "#516675"


def style():
    """Use a local Chinese font and a common scale for signed changes."""
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next(
        f
        for f in ("Noto Sans CJK SC", "Noto Sans CJK JP", "Noto Serif CJK JP")
        if f in fonts
    )
    plt.rcParams.update(
        {
            "font.family": font,
            "font.size": 10.6,
            "text.color": DARK,
            "axes.labelcolor": DARK,
            "xtick.color": GREY,
            "ytick.color": GREY,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.edgecolor": "#ACC0C7",
            "axes.titleweight": "bold",
            "axes.titlecolor": DARK,
            "axes.titlepad": 13,
            "pdf.fonttype": 42,
        }
    )


def canvas(title, note):
    """Allocate four panels and reserve space for the common caption."""
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.5))
    fig.subplots_adjust(
        left=0.09, bottom=0.125, right=0.97, top=0.817, wspace=0.27, hspace=0.52
    )
    fig.text(0.05, 0.945, title, size=18, weight="bold")
    fig.text(0.05, 0.903, note, size=11, color=GREY)
    for ax in axes.flat:
        ax.grid(axis="y", color="#E2EBED", lw=0.8)
        ax.set_axisbelow(True)
    return fig, axes.flat


def export(fig, folder, name):
    """Create PDF and high-resolution PNG variants."""
    for ext in ("pdf", "png"):
        with (folder / f"{name}.{ext}").open("xb") as stream:
            fig.savefig(stream, format=ext, dpi=170)
    plt.close(fig)


def overview(folder):
    """Separate cohort selection and denominator changes in the same plot."""
    std = load(folder / "standardized.tsv")
    pred = load(folder / "predictions.tsv")
    ci = load(folder / "paired.tsv")
    fig, (a, b, c, d) = canvas(
        "第 15 轮  |  跨来源复筛与速度中心",
        "A   polyA2p5per       B   poly0per       "
        "每批每个构建新抽 120 条，正长度分 6 组。误差均相对标称长度。",
    )
    a.set_title("A    同流程筛选前后，正长度各组等权", loc="left")
    b.set_title("B    平台筛选保留的读段比例", loc="left")
    for src, color in [("A", TEAL), ("B", RED)]:
        rows = [
            r
            for r in std
            if r["group"] == "macro"
            and r["cohort"] == src + "_fresh"
            and r["method"] == "original"
            and r["field"] == "mae"
        ]
        pts = np.array(
            [
                [
                    float(next(r[k] for r in rows if r["stage"] == st))
                    for k in ("estimate", "lo", "hi")
                ]
                for st in ("raw", "head", "qc")
            ]
        )
        y, lo, hi = pts.T
        a.errorbar(
            np.arange(3) + (-0.035 if src == "A" else 0.035),
            y,
            yerr=[y - lo, hi - y],
            label=src,
            marker="o",
            color=color,
            elinewidth=1.3,
            lw=2,
            capsize=4,
        )
        sub = [
            r
            for r in load(folder / "counts.tsv")
            if r["cohort"] == src + "_fresh" and r["nt"] != "0"
        ]
        xt = [int(r["nt"]) for r in sub]
        b.plot(
            xt,
            [100 * int(r["qc"]) / int(r["raw"]) for r in sub],
            marker="o",
            label=src,
            lw=2,
            color=color,
        )
    a.set(
        xticks=[0, 1, 2],
        xticklabels=["原始候选", "加参考片段检查", "加平台 QC"],
        ylabel="MAE（nt）",
        ylim=(5, 29),
        xlim=(-0.2, 2.2),
    )
    b.set(
        xticks=xt, ylim=(0, 50), xlabel="poly(A) 标称长度（nt）", ylabel="入选比例（%）"
    )
    for ax in (a, b):
        ax.legend(frameon=False, ncol=2, loc="upper right")
    c.set_title("C    60 nt 组的计时分布", loc="left")
    for co, label, color in [
        ("B_old", "B 旧测试", BLUE),
        ("B_fresh", "B 新抽样", RED),
        ("A_fresh", "A 新抽样", TEAL),
    ]:
        values = sorted(
            float(r["s_local"])
            for r in pred
            if r["cohort"] == co and float(r["nominal_length_nt"]) == 60
        )
        c.step(
            values,
            np.arange(1, len(values) + 1) / len(values) * 100,
            label=label,
            color=color,
            lw=2,
        )
    c.axvline(11.9375, color=GREY, ls=":", lw=1.4, label="训练中心")
    c.set(
        xlabel="局部计时（samples/nt）",
        ylabel="累积比例（%）",
        xlim=(7, 34),
        ylim=(0, 104),
    )
    c.legend(loc="lower right", frameon=False, fontsize=9.5)
    d.set_title("D    前缀中心相对固定中心的 MAE 变化", loc="left")
    for i, method in enumerate(("half", "stable")):
        pts = []
        for co, stage in [
            ("A_fresh", "raw"),
            ("A_fresh", "qc"),
            ("B_fresh", "raw"),
            ("B_fresh", "qc"),
        ]:
            r = next(
                r
                for r in ci
                if r["group"] == "positive"
                and r["method"] == method + "_run"
                and r["field"] == "mae"
                and r["cohort"] == co
                and r["stage"] == stage
            )
            pts.append([float(r[k]) for k in ("delta", "lo", "hi")])
        y, lo, hi = np.array(pts).T
        d.errorbar(
            np.arange(4) + i * 0.16 - 0.08,
            y,
            yerr=[y - lo, hi - y],
            fmt="o",
            capsize=4,
            color=METHODS[method][1],
            label=METHODS[method][0],
        )
    d.axhline(0, c=GREY, lw=1)
    d.set(
        xticks=np.arange(4),
        xticklabels=["A 筛前", "A 筛后", "B 筛前", "B 筛后"],
        ylabel="逐条平均变化（nt）",
        xlim=(-0.45, 3.4),
        ylim=(-0.9, 0.8),
    )
    d.legend(loc="lower right", frameon=False, ncol=2)
    fig.text(
        0.05,
        0.033,
        "误差棒为 2,000 次读段重抽样的 95% 区间。"
        "D 中负值表示偏差减小，中心由独立读段估计。平台 QC 使用标称时长先验。",
        size=10,
        color=GREY,
    )
    export(fig, folder, "transfer")


def audit_cases(folder):
    """Compare three pre-specified extreme mechanisms using saved valid frames."""
    rows = [r for r in load(folder / "integrals.tsv") if r["cohort"] == "B_old"]
    orig = [
        r
        for r in rows
        if r["method"] == "original"
        and r["state"] == "high"
        and float(r["supported"]) == 1
    ]
    examples = [max(orig, key=lambda r: float(r[k])) for k in ("inside", "outside")]
    examples.append(
        max(
            (r for r in rows if r["method"] == "half" and r["added"] == "True"),
            key=lambda r: float(r["nt"]) - float(r["original"]),
        )
    )
    with np.load(folder / "frames.npz", allow_pickle=False) as f:
        idx = np.r_[0, np.cumsum(f["counts"])]
        frames = {
            uid: sl
            for uid, sl in zip(
                f["ids"],
                [slice(a, b) for a, b in zip(idx, idx[1:], strict=False)],
                strict=True,
            )
        }
        g, r = f["gate"], f["rate"]
    fig, (a, *axes) = canvas(
        "60 nt 专项  |  速度与积分分别贡献了多少",
        "B 旧测试，100 条。曲线为逐帧累计积分。"
        "阴影表示唯一有形态支持的平台，虚线标出 70 nt 高估阈值。",
    )
    a.set_title("A    原分母下的原始候选时长与预测", loc="left")
    for state, color, label in [
        ("low", BLUE, "低估"),
        ("within", TEAL, "±10 内"),
        ("high", RED, "高估"),
    ]:
        data = [x for x in rows if x["method"] == "original" and x["state"] == state]
        a.scatter(
            [float(x["raw_over_speed"]) for x in data],
            [float(x["nt"]) for x in data],
            color=color,
            label=f"{label}  {len(data)}",
            s=25,
            alpha=0.78,
            edgecolor="white",
            lw=0.4,
        )
    a.set(xlabel="原始候选采样点数 / 局部计时（nt）", ylabel="预测长度（nt）")
    a.axhline(70, color=GREY, ls="--", lw=1)
    a.legend(frameon=False, loc="lower right", fontsize=9)
    for _j, (ax, row, title) in enumerate(
        zip(
            axes,
            examples,
            [
                "B    平台内积分最高",
                "C    平台外积分最高",
                "D    半强度新增高估中增幅最大",
            ],
            strict=True,
        )
    ):
        ax.set_title(title, loc="left")
        region = frames[row["read_id"]]
        samples = float(row["raw_samples"])
        points = np.minimum(6 * np.arange(1, len(g[region]) + 1), samples)
        if row["left"] != "NA":
            ax.axvspan(
                float(row["left"]) - float(row["start"]),
                float(row["right"]) - float(row["start"]),
                color="#DDF0E9",
                zorder=-1,
            )
        ax.axhline(70, color=GREY, ls="--", lw=1)
        for method, (label, color) in METHODS.items():
            rec = next(
                x
                for x in rows
                if x["read_id"] == row["read_id"] and x["method"] == method
            )
            cumul = (
                6
                * np.cumsum(g[region] * r[region], dtype=float)
                / float(rec["denominator"])
            )
            ax.plot(
                points, cumul, lw=2, color=color, label=f"{label}   {cumul[-1]:.1f}"
            )
        ax.set(
            xlabel="相对 head 外候选起点的采样点数",
            ylabel="累计长度（nt）",
            xlim=(0, samples),
        )
        ax.legend(frameon=False, loc="upper left", fontsize=9.3)
    fig.text(
        0.05,
        0.033,
        "B、C 从原模型高估且有唯一平台的 14 条中选取。"
        "D 从 20 条新增高估中选取。平台外信号仍可能包含 Poly。"
        "极端样本不代表常见程度。",
        size=10,
        color=GREY,
    )
    export(fig, folder, "cases")


if __name__ == "__main__":
    style()
    base = Path(sys.argv[1])
    overview(base / "05_transfer_qc")
    audit_cases(base / "06_sixty_audit")

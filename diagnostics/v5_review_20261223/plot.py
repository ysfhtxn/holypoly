"""Render the quantitative panels for the V5 audit and training review.

Read archived diagnostics only. Report figures 12–14 are reused from the
separate length-limits note. Its rendering script remains independent.
"""

import argparse
import csv
import json
import os
from pathlib import Path
from tempfile import mkdtemp

import numpy as np

from holypoly.core.config import load_config

NT = np.array([0, 20, 40, 60, 80, 100, 150])
INK, GRAY, GRID = "#152E43", "#536B7D", "#D9E3E9"
BLUE, TEAL, ORANGE = "#365C9C", "#00796E", "#B94F0B"
PILOT = "v5b-pilot-s20260923-"
GATE = "v5b_gate_diagnostic/full-20260923-20261219T074142Z"
NETWORK = "v5b_network_diagnostic/probe-20261219T103452Z"
RECOVERY = "v5b_status_recovery/status-20261221"
ABLATION = "v5b_status_ablation/ablation-20261221T145328Z"
STABILITY = "v5b_stability/stability-20261222T032754Z"
MECHANISM = "v5b_length_mechanism/mechanism-20261222T133805Z-full"
FOLLOW = "v5b_length_followup/followup-20261222T142441Z"
LIMITS = "v5b_length_limits/limits-20261222T161026Z"


def read(path):
    """Read a versioned JSON receipt."""
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    """Read an existing diagnostic table without touching raw data."""
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def column(table, key):
    """Return one numeric column as an array in row order."""
    return np.array([float(row[key]) for row in table])


def check(condition, detail):
    """Stop if the archived cohort differs from the documented snapshot."""
    if not condition:
        raise ValueError(detail)


def axes(plt, height=3.9, gap=0.34):
    """Make a matched pair of panels for the Markdown reading width."""
    return plt.subplots(1, 2, figsize=(11.6, height), gridspec_kw={"wspace": gap})


def panel(ax, title, x, y="", grid="y"):
    """Apply axis titles and quiet reference lines."""
    ax.set_title(title, loc="left", fontsize=12, pad=14, weight="bold")
    ax.set_xlabel(x, labelpad=7)
    ax.set_ylabel(y, labelpad=6)
    ax.set_axisbelow(True)
    ax.grid(axis=grid, linewidth=0.8, color=GRID)
    ax.tick_params(length=3, pad=5, color=GRAY)


def save(fig, out, stem):
    """Save an editable vector and an inline raster copy."""
    for ext in ("svg", "png"):
        fig.savefig(
            out / f"{stem}.{ext}", dpi=180, bbox_inches="tight", pad_inches=0.17
        )


def line(ax, x, y, c, marker, label):
    """Use shape as well as colour for trend series."""
    ax.plot(x, y, color=c, marker=marker, ms=6, lw=2, label=label)


def interval(ax, positions, data, fields, color, label=None):
    """Draw the archived 95% intervals, with a dot at each estimate."""
    value, lo, hi = (column(data, k) for k in fields)
    ax.errorbar(
        positions,
        value,
        yerr=[value - lo, hi - value],
        color=color,
        fmt="o",
        capsize=3,
        ms=6,
        lw=1.7,
        label=label,
    )


def audit(plt, out, dataset, evaluation):
    """Figs 1–2. Separate selection effects from within-length associations."""
    counts = read(dataset / "v5_a_dataset.json")["counts"]["all"]
    tables = evaluation / "v5a_epoch15_validation/tables"
    tiers = rows(tables / "tiers.tsv")
    n = [counts[f"tier_{k}"] for k in (1, 2, 3)]
    check(sum(n) == counts["reads"] == 70000, "V5-A audit size")
    pool = {(i["scope"], i["group"]): int(i["n"]) for i in tiers}
    kept = np.array([pool[str(nt), "tier_12"] for nt in NT])
    total = np.array([pool[str(nt), "all"] for nt in NT])
    check(total.sum() == 6996 and kept.sum() == 1800, "E15 cohort")
    fig, (a, b) = axes(plt)
    panel(a, "a   全部样本的分层", "read 数量", grid="x")
    bars = a.barh([2, 1, 0], n, color=[TEAL, BLUE, GRAY], height=0.52)
    a.set(
        yticks=[2, 1, 0],
        yticklabels=["Tier 1", "Tier 2", "Tier 3"],
        xlim=(0, 75800),
        xticks=[0, 20000, 40000, 60000],
    )
    a.bar_label(
        bars, labels=[f"{v:,}  ({v / sum(n):.2%})" for v in n], padding=5, size=10
    )
    panel(
        b, "b   仅保留 Tier 1 和 2", "构建标称长度 (nt)", "有效验证 read 保留比例 (%)"
    )
    bars = b.bar(
        NT,
        100 * kept / total,
        width=12,
        color=[GRAY] + [TEAL] * 3 + [ORANGE] + [TEAL] * 2,
    )
    b.bar_label(bars, fmt="%.1f", padding=4, size=10)
    b.set(xticks=NT, ylim=(0, 75), xlim=(-11, 161))
    save(fig, out, "01_tiers")

    contrasts = rows(tables / "contrasts.tsv")
    fig, (a, b) = axes(plt, 4.3, 0.49)
    panel(
        a, "a   计时波动组与稳定组的差异", "构建标称长度 (nt)", "平均绝对差的增量 (nt)"
    )
    a.axhline(0, ls=":", color=GRAY)
    data = [
        next(
            r
            for r in contrasts
            if r["flag"] == "variable_speed" and r["scope"] == str(t)
        )
        for t in NT[1:]
    ]
    interval(a, NT[1:], data, ("abs_nt", "abs_nt_lo", "abs_nt_hi"), TEAL)
    a.set(xticks=NT[1:], xlim=(8, 162), ylim=(-1.5, 8))
    model = {
        r["term"]: r
        for r in rows(tables / "coefficients.tsv")
        if r["spec"] == "main" and r["outcome"] == "abs_nt"
    }
    names = {
        "variable_speed": "计时波动",
        "excess_background": "背景过长",
        "uncertain_boundary": "边界不确定",
        "long_platform": "长平台",
        "internal_interruption": "内部中断",
        "move_anomaly": "异常 move",
        "cross_head_platform": "跨 head",
        "right_edge_unknown": "右界未知",
    }
    panel(
        b, "b   同时控制长度、文件和其他风险", "调整后的平均绝对差变化 (nt)", grid="x"
    )
    b.axvline(0, color=GRAY, ls=":")
    for j, key in enumerate(names):
        v, lo, hi = (float(model[key][k]) for k in ("coef", "lo", "hi"))
        b.errorbar(
            v,
            j,
            xerr=[[v - lo], [hi - v]],
            fmt="o",
            color=TEAL if j == 0 else BLUE,
            capsize=3,
            lw=1.7,
        )
    b.set(
        yticks=range(len(names)),
        yticklabels=list(names.values()),
        ylim=(7.6, -0.6),
        xlim=(-4, 6.6),
    )
    save(fig, out, "02_timing")


def training(plt, out, evaluation):
    """Figs 3 and 5. Compare both sides of the zero/positive trade-off."""

    def pair(name, epoch):
        """Return positive macro agreement and the count of overshoots at zero."""
        m = read(evaluation / name / f"metrics_{epoch:04d}.json")
        check(sum(m["groups"][f"nt_{x}"]["n"] for x in NT) == 6996, "Validation size")
        return (
            100 * m["equal_positive"]["within_10"],
            m["groups"]["nt_0"]["over_10_count"],
        )

    fig, (a, b) = axes(plt)
    panel(a, "a   正长度的 ±10 nt 命中比例", "训练轮次", "六个标称组等权 (%)")
    panel(b, "b   0 nt 的回归超限", "训练轮次", "预测超过 10 nt 的 read 数")
    for arm, c, m, label in zip(
        "ABC",
        [BLUE, ORANGE, TEAL],
        "so^",
        ["A  原分布", "B  仅 Tier 1+2", "C  计时降采样"],
        strict=True,
    ):
        y = np.array([pair(PILOT + arm, i) for i in (1, 2, 3)])
        for j, ax in enumerate((a, b)):
            line(ax, [1, 2, 3], y[:, j], c, m, label)
            ax.set(xlim=(0.88, 3.53), xticks=[1, 2, 3])
            ax.text(
                3.08,
                y[-1, j],
                f"{y[-1, j]:.2f}" if not j else str(int(y[-1, j])),
                va="center",
                color=c,
                weight="bold",
                size=10,
            )
    a.set_ylim(54, 65)
    a.legend(loc="lower left", fontsize=9.6)
    b.set_ylim(0, 1060)
    save(fig, out, "03_sampling")

    prefix = "v5b-extend-20261219T150416Z-"
    labels = [
        "C · 第 3 轮",
        "D1 · 第 3 轮",
        "D3 · 第 3 轮",
        "C · 第 4 轮",
        "D3 · 第 4 轮",
        "C · 第 5 轮",
        "D3 · 第 5 轮",
    ]
    values = np.array(
        [
            pair(PILOT + "C", 3),
            pair("v5b-d1-20261219T110101Z", 3),
            pair("v5b-d3-20261219T123758Z", 3),
        ]
        + [pair(prefix + arm, e) for e in (4, 5) for arm in ("C", "D3")]
    )
    fig, (a, b) = axes(plt, 4.25, 0.18)
    panel(a, "a   正长度命中比例", "六个标称组等权 (%)", grid="x")
    panel(b, "b   0 nt 超限数", "回归长度超过 10 nt 的 read 数", grid="x")
    colors = [BLUE, ORANGE, TEAL, BLUE, TEAL, BLUE, TEAL]
    for j, ax in enumerate((a, b)):
        ax.set(
            ylim=(6.6, -0.6),
            yticks=range(7),
            yticklabels=labels if j == 0 else [""] * 7,
        )
        for k in [2.5, 4.5]:
            ax.axhline(k, ls=":", color=GRAY, lw=0.8)
        for k, val in enumerate(values[:, j]):
            ax.plot(val, k, "o", ms=7, color=colors[k])
            ax.text(
                val + (0.35 if j == 0 else 10),
                k,
                f"{val:.2f}" if j == 0 else str(int(val)),
                va="center",
                color=colors[k],
                size=10,
            )
    a.set_xlim(54, 69)
    b.set_xlim(0, 520)
    save(fig, out, "05_encoder")


def gate(plt, out, results):
    """Fig 4. Compare full-cohort Gate averages and targeted module swaps."""
    data = rows(results / GATE / "02_saturation/by_length.tsv")
    cross = rows(results / NETWORK / "cross.tsv")
    check(len(cross) == 250, "Network probe size")
    fig, (a, b) = axes(plt, 3.65, 0.38)
    panel(a, "a   C 组的平均 Gate 权重", "训练轮次", "每条 read 的帧均值再取平均")
    for positive, color, marker, label in [
        (True, BLUE, "s", "正长度"),
        (False, TEAL, "o", "0 nt"),
    ]:
        values = []
        for e in (1, 2, 3):
            part = [
                r
                for r in data
                if r["model"] == f"C{e}"
                and (int(r["nominal_length_nt"]) > 0) == positive
            ]
            values.append(
                np.average(column(part, "gate_mean"), weights=column(part, "n"))
            )
        line(a, [1, 2, 3], values, color, marker, label)
        a.text(3.07, values[-1], f"{values[-1]:.3f}", va="center", color=color)
    a.set(xlim=(0.87, 3.5), ylim=(0, 1.07), xticks=[1, 2, 3])
    a.legend(loc="lower left")
    codes = ["222", "223", "232", "322", "332", "333"]
    groups = ["G1", "G2", "G4"]
    z = np.array(
        [
            [
                column([r for r in cross if r["group"] == g], "gate_" + k).mean()
                for k in codes
            ]
            for g in groups
        ]
    )
    b.set_title(
        "b   交换组件后的平均 Gate 权重", loc="left", weight="bold", size=12, pad=14
    )
    b.imshow(z, cmap="Blues", aspect="auto", vmin=0, vmax=1)
    b.set(
        xticks=range(len(codes)),
        xticklabels=codes,
        yticks=range(len(groups)),
        yticklabels=groups,
    )
    b.set_xlabel("编码器、TCN、Gate 线性层的来源轮次", labelpad=7)
    b.tick_params(length=0, pad=7)
    for spine in b.spines.values():
        spine.set_visible(False)
    for (i, j), v in np.ndenumerate(z):
        b.text(
            j,
            i,
            f"{v:.3f}",
            ha="center",
            va="center",
            size=10,
            color="white" if v > 0.58 else INK,
        )
    save(fig, out, "04_gate")


def status(plt, out, results):
    """Fig 6. Compare activation collapse with the shared status outcome."""
    tables = [
        rows(results / (RECOVERY + suffix) / "report/summary.tsv")
        for suffix in ("T091949Z-p1", "T051414Z", "T091949Z-p2")
    ]
    early = rows(results / STABILITY / "p1/summary.tsv")
    fig, (a, b) = axes(plt, 3.6, 0.16)
    panel(a, "a   Length 状态头仅输出偏置", "read 数", grid="x")
    panel(b, "b   共享状态错分", "read 数", grid="x")
    for shift, arm, c, m in [(-0.1, "sum", BLUE, "s"), (0.1, "mean", TEAL, "o")]:
        data = [next(r for r in early if r["model"] == arm + "_e3_3500")]
        data.extend(
            next(r for r in t if r["model"].endswith("_" + arm)) for t in tables
        )
        for j, ax in enumerate((a, b)):
            vals = column(data, "status_errors" if j else "bias_only")
            for i, val in enumerate(vals):
                y = i + shift
                ax.plot(
                    val,
                    y,
                    marker=m,
                    color=c,
                    ms=7,
                    label=arm.title() if i == 0 else None,
                )
                ax.text(
                    val + (4 if j else 160),
                    y,
                    f"{val:,.0f}",
                    va="center",
                    color=c,
                    fontsize=10,
                )
    labels = ["从头至第 3 轮", "C3 + 256 步", "C5 + 256 步", "C5 + 3,500 步"]
    for j, ax in enumerate((a, b)):
        ax.set(
            yticks=range(4), yticklabels=labels if not j else [""] * 4, ylim=(3.5, -0.6)
        )
    a.set_xlim(-260, 8470)
    b.set_xlim(180, 405)
    a.legend(loc="center", frameon=True, edgecolor="white", fontsize=10)
    save(fig, out, "06_status")


def stability(plt, out, source):
    """Fig 7. Show the validation trajectory and the cost of forcing zero."""
    summary = rows(source / "p0/summary.tsv")
    fig, (a, b) = axes(plt, 3.9)
    panel(a, "a   第 6 轮内的验证波动", "本轮已更新步数", "全体 ±10 nt 命中比例 (%)")
    for arm, c, m in [("lr3e-4", TEAL, "o"), ("lr1e-4", BLUE, "s")]:
        table = sorted(
            [r for r in summary if r["arm"] == arm], key=lambda r: int(r["step"])
        )
        line(a, column(table, "step"), column(table, "within_10_pct"), c, m, arm[2:])
    a.axvline(2048, ls=":", color=GRAY)
    a.set(xticks=[256, 1024, 2048, 3072, 3500], ylim=(54, 70))
    a.legend(
        title="辅助头学习率", loc="lower left", ncol=2, fontsize=9, title_fontsize=9
    )
    panel(
        b, "b   第 2,048 步快照的置零代价", "共享状态判零规则", "相对原始回归的 read 数"
    )
    policies = rows(source / "p2/summary.tsv")
    check(len(policies) == 145, "Expected 29 snapshots and 5 policies")
    selected = [r for r in policies if r["model"] == "lr3e-4_e6_2048"]
    data = [
        next(r for r in selected if r["policy"] == k)
        for k in ("argmax", "p>=0.7", "p>=0.8", "p>=0.9")
    ]
    x = np.arange(len(data))
    for offset, key, label, c in [
        (-0.185, "zero_gained", "0 nt 新增命中", TEAL),
        (0.185, "positive_lost", "正长度损失命中", ORANGE),
    ]:
        bars = b.bar(x + offset, column(data, key), width=0.35, label=label, color=c)
        b.bar_label(bars, padding=3, fontsize=10)
    b.set(xticks=x, xticklabels=["最大概率", "≥0.7", "≥0.8", "≥0.9"], ylim=(0, 170))
    b.legend(loc="upper right", fontsize=10)
    save(fig, out, "07_stability")


def mechanism(plt, out, source):
    """Figs 8–9. Reconstruct per-read lengths and simulate fixed-output changes."""
    data = rows(source / "08_summary/read_decomposition.tsv")
    check(
        len({r["read_id"] for r in data}) == len(data) == 6996
        and all(
            r["split"] == "validation" and r["shared_status"] != "failure" for r in data
        ),
        "Mechanism cohort",
    )
    target = column(data, "nominal_length_nt")
    pred = column(data, "predicted_nt")
    parts = np.array([column(data, k) for k in ("D_nt", "G_nt", "R_nt")])
    check(np.max(np.abs(parts.sum(axis=0) - pred)) < 0.001, "D+G+R reconstruction")
    fig, (a, b) = axes(plt)
    panel(a, "a   只看时长与最终预测", "构建标称长度 (nt)", "平均长度 (nt)")
    panel(b, "b   Gate 扣减与 Rate 修正", "构建标称长度 (nt)", "平均调整量 (nt)")
    for v, c, m, label in [
        (parts[0], BLUE, "s", "仅时长 D"),
        (pred, TEAL, "o", "最终预测"),
    ]:
        y = [v[target == nt].mean() for nt in NT]
        line(a, NT[1:], y[1:], c, m, label)
        a.plot([0], [y[0]], m, color=c)
    a.plot([0, 150], [0, 150], ls="--", color=GRAY, label="等于标称", lw=1.2, zorder=1)
    a.legend(loc="upper left", bbox_to_anchor=(0.145, 1), fontsize=10)
    b.axhline(0, lw=1, color=GRAY)
    for v, c, offset, label in [
        (parts[1], ORANGE, -3.5, "Gate 项 G"),
        (parts[2], TEAL, 3.5, "Rate 项 R"),
    ]:
        y = [v[target == nt].mean() for nt in NT]
        b.bar(NT + offset, y, width=6.2, color=c, label=label)
    b.legend(loc="lower center", fontsize=10)
    b.set_ylim(-44, 10)
    for ax in (a, b):
        ax.set(xticks=NT, xlim=(-12, 162))
        ax.axvline(10, ls=":", color=GRAY)
    save(fig, out, "08_length")

    long = target >= 80
    check(long.sum() == 2998, "Long cohort")
    base = np.abs(pred[long] - target[long]) <= 10
    methods = {
        "length_reliability_nt": "收缩局部计时",
        "length_head_median_nt": "前窗计时中位数",
        "fill_gate_nt": "仅填补 Gate",
        "fill_both_nt": "同时填补 Gate 和 Rate",
        "length_nearest2_nt": "最近两个前窗",
        "length_train_median_nt": "固定训练中位数",
        "without_rate_nt": "移除逐帧 Rate 修正",
        "length_whole_read_nt": "整条 read 计时",
    }
    delta = []
    for k in methods:
        val = column(data, k)[long]
        check(np.isfinite(val).all(), k)
        hit = np.abs(val - target[long]) <= 10
        delta.append((np.sum(hit & ~base), np.sum(base & ~hit)))
    gained, lost = np.array(delta).T
    fig, (a, b) = axes(plt, 4.4, 0.17)
    panel(a, "a   80–150 nt 的命中变化", "损失 ←  read 数  → 新增", grid="x")
    panel(b, "b   ±10 nt 命中比例的变化", "相对原始回归的变化 (百分点)", grid="x")
    y = np.arange(len(methods))
    for ax in (a, b):
        ax.set(
            ylim=(len(y) - 0.5, -0.6),
            yticks=y,
            yticklabels=list(methods.values()) if ax is a else [""] * len(y),
        )
        ax.axvline(0, color=GRAY, lw=1)
    a.barh(y, -lost, color=ORANGE, height=0.53, label="损失")
    a.barh(y, gained, color=TEAL, height=0.53, label="新增")
    a.set_xlim(-775, 690)
    a.set_xticks(
        [-600, -400, -200, 0, 200, 400, 600],
        ["600", "400", "200", "0", "200", "400", "600"],
    )
    change = 100 * (gained - lost) / len(base)
    b.set_xlim(-11.8, 5.8)
    for i, v in enumerate(change):
        c = TEAL if v >= 0 else ORANGE
        b.plot(v, i, "o", color=c)
        b.text(v + 0.37, i, f"{v:+.2f}", va="center", color=c, fontsize=10)
    save(fig, out, "09_long")


def followup(plt, out, source):
    """Figs 10–11. Plot archived paired effects, then synthetic interventions."""
    table = rows(source / "p0/comparison.tsv")
    paired = rows(source / "p0/paired.tsv")
    fig, (a, b) = axes(plt, 3.9, 0.34)
    panel(a, "a   四种输出规则的整体表现", "全体 ±10 nt 命中比例 (%)", grid="x")
    panel(
        b,
        "b   组合规则相对原始回归的变化",
        "构建标称长度 (nt)",
        "命中比例变化 (百分点)",
    )
    variants = [
        "predicted_nt",
        "length_p07_nt",
        "length_reliability_nt",
        "reliability_p07_nt",
    ]
    data = [
        next(
            r
            for r in table
            if r["variant"] == v and r["group"] == "all" and r["stratum"] == "all"
        )
        for v in variants
    ]
    for i, v in enumerate(column(data, "within_10_pct")):
        c = [GRAY, BLUE, BLUE, TEAL][i]
        a.plot(v, i, "o", color=c, ms=8)
        a.text(v + 0.08, i, f"{v:.2f}", va="center", color=c)
    a.set(
        yticks=range(4),
        yticklabels=["原始回归", "仅置零", "仅计时收缩", "收缩 + 置零"],
        xlim=(67, 70.85),
        ylim=(3.5, -0.5),
    )
    vals = [
        next(
            r
            for r in paired
            if r["group"] == str(nt)
            and r["before"] == variants[0]
            and r["after"] == variants[-1]
        )
        for nt in NT
    ]
    b.axhline(0, color=GRAY, ls="--", lw=1)
    b.axvline(10, color=GRAY, ls=":", lw=1)
    interval(b, NT, vals, ("delta_pp", "lo_pp", "hi_pp"), TEAL)
    b.set(xticks=NT, ylim=(-3.5, 10.8), xlim=(-10, 160))
    save(fig, out, "10_adjustment")

    fig, (a, b) = axes(plt, 4.25, 0.16)
    panel(a, "a   调换或平均相邻特征", "预测变化的绝对值均值 (nt)", grid="x")
    panel(b, "b   原信号重复插入 192 帧", "预测变化的均值 (nt)", grid="x")
    p1 = rows(source / "p1/probe_summary.tsv")
    p2 = rows(source / "p2/probe_summary.tsv")
    groups = ["80", "100", "150_to300", "150_301-350", "150_351-450", "150_above450"]
    labels = [
        "80 nt",
        "100 nt",
        "150 nt · ≤300 帧",
        "150 nt · 301–350 帧",
        "150 nt · 351–450 帧",
        "150 nt · >450 帧",
    ]
    y = np.arange(6)
    for j, ax in enumerate((a, b)):
        ax.set(yticks=y, yticklabels=labels if not j else [""] * 6, ylim=(5.65, -0.65))
        ax.axhline(1.5, color=GRAY, lw=1, ls=":")
    for arm, col, m, shift, label in [
        ("swap", BLUE, "s", -0.11, "调换"),
        ("mean", ORANGE, "o", 0.11, "平均"),
    ]:
        data = [
            next(r for r in p1 if r["panel"] == g and r["arm"] == arm) for g in groups
        ]
        for i, v in enumerate(column(data, "mean_abs_delta_nt")):
            a.plot(v, i + shift, m, color=col, ms=6, label=label if not i else None)
            a.text(v + 0.8, i + shift, f"{v:.2f}", va="center", color=col, size=10)
    a.legend(loc="upper right", fontsize=10)
    a.set_xlim(-1.4, 37)
    b.axvline(0, color=GRAY, lw=1)
    data = [
        next(r for r in p2 if r["panel"] == g and r["added_frames"] == "192")
        for g in groups
    ]
    for i, v in enumerate(column(data, "delta_nt")):
        b.barh(i, v, color=TEAL, height=0.5)
        b.text(max(0, v) + 2, i, f"{v:+.2f}", va="center", color=INK, fontsize=10)
    b.set_xlim(-10, 88)
    save(fig, out, "11_perturbation")


def fixed(plt, out, source):
    """Fig 15. Check matched training and compare observed hits with the bound."""
    training = source / "training"
    data = []
    starts = []
    for arm in ("original", "fixed"):
        path = training / arm
        receipt = read(path / "complete.json")
        check(receipt["global_step"] == 19548 and receipt["frozen_verified"], arm)
        starts.append(receipt["initial_parameters_sha256"])
        data.append(rows(path / "reads.tsv"))
    check(starts[0] == starts[1], "Different initial states")
    for i in range(1, 7):
        schedules = [
            read(training / arm / f"epoch_{i}.json")["sampling"]
            for arm in ("original", "fixed")
        ]
        check(schedules[0] == schedules[1], "Unmatched schedule")
    check(
        len({r["read_id"] for r in data[0]}) == len(data[0]) == 6996,
        "Unexpected cohort",
    )
    for x, y in zip(*data, strict=True):
        check(
            all(
                x[k] == y[k]
                for k in (
                    "read_id",
                    "nominal_length_nt",
                    "label_source",
                    "s_local",
                    "valid_frames",
                )
            )
            and "failure" not in (x["shared_status"], y["shared_status"]),
            "Unpaired read or failure",
        )
    head = read(source / "plan.json")["input_plan"]["model_config"]
    check(
        not head["use_exit_bias"] and np.allclose(column(data[1], "alpha"), 0.83),
        "Fixed control changed",
    )
    target = column(data[1], "nominal_length_nt")
    maximum = (
        head["poly_stride"]
        * column(data[1], "valid_frames")
        * head["init_alpha"]
        / np.clip(column(data[1], "s_local"), *head["s_local_clamp"])
    )
    hits = [np.abs(column(t, "predicted_nt") - target) <= 10 for t in data]
    feasible = maximum >= target - 10
    check(
        not np.any(hits[1] & ~feasible) and (~feasible).sum() == 2366,
        "Unexpected bound",
    )
    fig, (a, b) = axes(plt, 4)
    panel(a, "a   同步重训后的正长度结果", "构建标称长度 (nt)", "±10 nt 命中比例 (%)")
    panel(b, "b   两组相对标称长度的偏差", "构建标称长度 (nt)", "平均预测减标称 (nt)")
    for j, (c, m, label) in enumerate(
        [(TEAL, "o", "原始 Rate"), (ORANGE, "s", "固定 0.83")]
    ):
        line(
            a,
            NT[1:],
            [100 * hits[j][target == nt].mean() for nt in NT[1:]],
            c,
            m,
            label,
        )
        error = column(data[j], "predicted_nt") - target
        line(b, NT[1:], [error[target == nt].mean() for nt in NT[1:]], c, m, label)
        print(
            label,
            "positive hits",
            hits[j][target > 0].sum(),
            "zero hits",
            hits[j][target == 0].sum(),
        )
    a.plot(
        NT[1:],
        [100 * feasible[target == nt].mean() for nt in NT[1:]],
        ls="--",
        lw=1.6,
        color=GRAY,
        marker="^",
        label="固定组理论上限",
    )
    a.set_ylim(15, 101)
    a.legend(loc="lower left", fontsize=9.5)
    b.axhline(0, ls=":", color=GRAY)
    b.legend(loc="upper right", fontsize=9.5)
    b.set_ylim(-13.5, 3.5)
    for ax in (a, b):
        ax.set(xticks=NT[1:], xlim=(10, 160))
    save(fig, out, "15_fixed_rate")


def main():
    """Resolve configured roots and keep all generated results outside the repo."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/local.yaml"))
    paths = load_config(parser.parse_args().config).paths
    if not paths.work_root or not paths.data_root:
        raise ValueError("Set HOLYPOLY_WORK_ROOT and HOLYPOLY_DATA_ROOT")
    work = paths.work_root.resolve(strict=True)
    results = work / paths.results_dir
    excluded = [
        Path(__file__).resolve().parents[2],
        paths.data_root.resolve(strict=True),
    ]
    if paths.pod5_root:
        excluded.append(paths.pod5_root.resolve())
    check(
        results.resolve(strict=True) == results
        and results.is_relative_to(work)
        and not any(results.is_relative_to(p) for p in excluded),
        "Unsafe output path",
    )
    out = Path(mkdtemp(prefix="v5-review-figures-", dir=results))
    print(out, flush=True)
    os.environ["MPLCONFIGDIR"] = str(out / ".mpl")
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import get_font_names

    fonts = get_font_names()
    family = next(
        (
            f
            for f in [
                "Noto Sans CJK SC",
                "Noto Sans CJK JP",
                "Microsoft YaHei",
                "SimHei",
            ]
            if f in fonts
        ),
        None,
    )
    if family is None:
        raise ValueError("A CJK font such as Noto Sans CJK SC is needed")
    plt.rcParams.update(
        {
            "font.family": ["DejaVu Sans", family],
            "font.size": 11,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": GRAY,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "xtick.color": GRAY,
            "ytick.color": GRAY,
            "svg.fonttype": "none",
        }
    )
    evaluation = results / "training_evaluation"
    source = read(evaluation / "v5a_epoch15_validation/analysis.json")["dataset"]
    check(source == "metadata/polyA2p5per-v5-a-70000", "Unexpected audit source")
    audit(plt, out, work / source, evaluation)
    training(plt, out, evaluation)
    gate(plt, out, results)
    status(plt, out, results)
    stability(plt, out, results / STABILITY)
    mechanism(plt, out, results / MECHANISM)
    followup(plt, out, results / FOLLOW)
    fixed(plt, out, results / LIMITS)
    plt.close("all")


if __name__ == "__main__":
    main()

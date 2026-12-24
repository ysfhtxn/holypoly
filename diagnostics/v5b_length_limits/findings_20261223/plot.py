"""Rebuild the four aggregate illustrations for the 2026-12-23 snapshot."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from tempfile import mkdtemp

import numpy as np

from holypoly.core.config import load_config

RUN = "limits-20261222T161026Z"
REFERENCE = "mechanism-20261222T133805Z-full"
INK, GRAY, GRID = "#152E43", "#52697B", "#DAE3E8"
BLUE, TEAL, ORANGE = "#365C9C", "#00796E", "#BD540E"
NT = np.array([0, 20, 40, 60, 80, 100, 150])


def records(path):
    """Read only an existing diagnostic TSV, preserving its order."""
    with path.open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f, delimiter="\t")


def metadata(path):
    """Read an archived run or epoch receipt."""
    return json.loads(path.read_text(encoding="utf-8"))


def inputs(results):
    """Match the same validation IDs, targets and timing across both models."""
    run = results / "v5b_length_limits" / RUN
    ref = results / "v5b_length_mechanism" / REFERENCE
    plan = metadata(run / "plan.json")
    source = plan["input_plan"]
    if (
        plan["smoke"]
        or plan["test_evaluated"]
        or Path(source["output"]).name != REFERENCE
    ):
        raise ValueError("Wrong source run")
    a = list(records(run / "training/original/reads.tsv"))
    b = list(records(ref / "08_summary/read_decomposition.tsv"))
    ids = [r["read_id"] for r in a]
    digest = hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest()
    if len(set(ids)) != len(ids) or len(ids) != 6996 or digest != source["order"]:
        raise ValueError("Validation cohort changed")
    for x, y in zip(a, b, strict=True):
        if (
            x["read_id"] != y["read_id"]
            or y["split"] != "validation"
            or x["label_source"] != y["label_source"]
            or x["shared_status"] == "failure"
            or y["shared_status"] == "failure"
            or any(
                float(x[k]) != float(y[k])
                for k in ("valid_frames", "nominal_length_nt", "s_local")
            )
        ):
            raise ValueError("Unpaired validation data or unexpected failure")
    return run, source["model_config"], a, b


def panel(ax, label, title, xlabel, ylabel):
    """Use the same quantitative panel style for all four illustrations."""
    ax.set_title(label + "   " + title, loc="left", pad=13, weight="bold", size=12)
    ax.set_xlabel(xlabel, labelpad=7)
    ax.set_ylabel(ylabel, labelpad=7)
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, color=GRAY, pad=5)


def save(fig, out, name):
    """Save portable Chinese PNGs and an editable SVG in the external run."""
    for ext in ("png", "svg"):
        fig.savefig(
            out / f"{name}.{ext}", dpi=180, bbox_inches="tight", pad_inches=0.16
        )


def paired_axes(plt):
    """Lay out two charts for a full-width Markdown figure."""
    return plt.subplots(1, 2, figsize=(11.2, 4.0), gridspec_kw={"wspace": 0.32})


def duration(plt, out, frames, gates, duration_nt, prediction, target):
    """Show both Gate mass and nt estimates in the same 150-nt frame bins."""
    mask = (target == 150) & (frames >= 150) & (frames <= 600)
    bins = np.minimum((frames[mask] - 150) // 50, 8)
    n = np.bincount(bins.astype(int))
    if n.sum() != 962 or n.min() == 0:
        raise ValueError("Unexpected 150 nt bins")
    x, gate, d, pred = [
        np.bincount(bins.astype(int), weights=v[mask]) / n
        for v in (frames, gates, duration_nt, prediction)
    ]
    fig, (left, right) = paired_axes(plt)
    panel(left, "a", "Gate 总和逐渐趋平", "候选帧数", "有效帧数")
    panel(right, "b", "时长估计与最终预测逐渐分离", "候选帧数", "平均长度 (nt)")
    for ax in (left, right):
        ax.set(xlim=(145, 605), xticks=[150, 250, 350, 450, 550])
        ax.axvline(350, ls=":", color=GRAY, lw=1.2)
    left.plot([150, 600], [150, 600], ls="--", color=GRAY, label="全部开启")
    left.plot(x, gate, "o-", color=TEAL, lw=2.3, label="Gate 总和")
    left.set(ylim=(125, 620), yticks=[150, 250, 350, 450, 550])
    right.axhline(150, ls="--", color=GRAY, lw=1.1, label="标称 150 nt")
    right.plot(x, d, "s-", color=BLUE, lw=1.9, ms=5, label="仅按时长估计")
    right.plot(x, pred, "o-", color=TEAL, lw=2.3, label="最终预测")
    right.set_ylim(60, max(d) + 16)
    for ax in (left, right):
        ax.legend(loc="upper left")
    save(fig, out, "01_duration")


def interventions(plt, out, run):
    """Average over positions within read, then bootstrap by frame stratum."""
    groups = ("150_351-450", "150_above450")
    streams = []
    for phase, field, keys in [
        ("p0", "level", ("integral", "tcn", "signal")),
        ("p1", "method", ("repeat", "reverse", "stretch")),
    ]:
        table = {}
        for row in records(run / phase / "reads.tsv"):
            if row["panel"] not in groups or int(row["added_frames"]) != 192:
                continue
            key = (row["panel"], row["read_id"])
            slot = (row[field], row["position"])
            if slot in table.setdefault(key, {}):
                raise ValueError("Duplicate intervention")
            table[key][slot] = float(row["delta_nt"])
        positions = ("archive",) if phase == "p0" else ("left", "middle", "right")
        ids = sorted(table)
        if phase == "p0":
            first = ids
        elif ids != first:
            raise ValueError("P0/P1 reads differ")
        if any(sum(k[0] == g for k in ids) != 32 for g in groups):
            raise ValueError("Expected 32 paired reads per long stratum")
        streams.extend(
            [
                [np.mean([table[i][key, pos] for pos in positions]) for i in ids]
                for key in keys
            ]
        )
    y = np.array([6, 5, 4, 2, 1, 0])
    values = np.array(streams)
    rng = np.random.default_rng(20260923)
    indices = np.concatenate(
        [rng.integers(low, low + 32, (10000, 32)) for low in (0, 32)], axis=1
    )
    means = values.mean(axis=1)
    draws = values[:, indices].mean(axis=2)
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=1)
    diff = values[5] - values[3]
    print(
        "Paired stretch minus repeat",
        diff.mean(),
        (diff > 0).sum(),
        np.percentile(draws[5] - draws[3], [2.5, 97.5]),
    )
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.set(xlim=(-17, 106), ylim=(-0.65, 6.95), xticks=[0, 20, 40, 60, 80, 100])
    ax.set_xlabel("相对原始信号的预测长度变化 (nt)", labelpad=9)
    ax.set_yticks(
        y,
        [
            "复制 Gate 和 Rate",
            "复制编码器特征",
            "复制原始信号",
            "顺序重复",
            "反向重复",
            "线性拉伸",
        ],
    )
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.axvline(0, lw=1, color=GRAY)
    ax.grid(axis="x", lw=0.7, color=GRID)
    ax.text(
        104,
        6.78,
        "平均变化与 95% 区间",
        ha="right",
        va="center",
        size=10,
        color=GRAY,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 2},
    )
    for row, text in [
        (6.78, "P0    在不同计算阶段插入 192 帧"),
        (2.78, "P1    信号延长 192 帧，三个位置取平均"),
    ]:
        ax.text(
            -0.25,
            row,
            text,
            transform=ax.get_yaxis_transform(),
            weight="bold",
            va="center",
            size=11.5,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 3},
        )
    for i, v in enumerate(means):
        c = BLUE if i < 2 else ORANGE if i == 5 else TEAL
        ax.errorbar(
            v,
            y[i],
            xerr=[[v - lo[i]], [hi[i] - v]],
            fmt="o",
            color=c,
            markersize=7,
            capsize=4,
            lw=2.1,
        )
        ax.text(hi[i] + 2.4, y[i], f"{v:+.2f}", color=c, weight="bold", va="center")
    save(fig, out, "02_interventions")


def rates(plt, out, run, target, units, head):
    """Compare matched training epochs and count unreachable weak targets."""
    fig, (left, right) = paired_axes(plt)
    panel(left, "a", "相同抽样下的长度损失", "训练轮次", "训练集 Huber 损失")
    epochs = np.arange(1, 6)
    training = run / "training"
    for arm, color, desc, marker in [
        ("original", TEAL, "原始 Rate", "o"),
        ("fixed", ORANGE, "固定 0.83", "s"),
    ]:
        events = [metadata(training / arm / f"epoch_{i}.json") for i in epochs]
        if arm == "original":
            orders = [e["sampling"] for e in events]
        elif orders != [e["sampling"] for e in events] or not all(
            np.isclose(e["alpha"], head["init_alpha"]) and e["b_exit"] == 0
            for e in events
        ):
            raise ValueError("Training schedule or fixed alpha changed")
        losses = [e["losses"]["length_loss"] for e in events]
        left.plot(epochs, losses, marker=marker, lw=2.2, label=desc, color=color)
        left.text(
            5.13,
            losses[-1],
            f"{losses[-1]:.2f}",
            va="center",
            color=color,
            weight="bold",
        )
    left.set(xticks=epochs, xlim=(0.8, 5.98), ylim=(72, 138))
    left.legend()
    panel(
        right,
        "b",
        "固定系数下无法进入 ±10 nt 的比例",
        "构建标称长度 (nt)",
        "验证 read 占比 (%)",
    )
    miss = head["init_alpha"] * units < target - 10
    pct = [100 * miss[target == nt].mean() for nt in NT[1:]]
    right.bar(NT[1:], pct, width=12, color=ORANGE, alpha=0.86)
    for x, p in zip(NT[1:], pct, strict=True):
        right.text(x, p + 1.7, f"{p:.1f}", ha="center", weight="bold", size=10)
    right.set(xticks=NT[1:], ylim=(0, 67), xlim=(8, 162))
    save(fig, out, "03_rate")


def validation(plt, out, target, original, reference):
    """Keep 0 nt separate and retain real spacing between nominal lengths."""
    fig, (left, right) = paired_axes(plt)
    panel(
        left, "a", "按构建长度比较回归结果", "构建标称长度 (nt)", "±10 nt 命中比例 (%)"
    )
    panel(right, "b", "0 nt 组中预测超过 10 nt 的 read", "按共享状态分组", "read 数量")
    centers = np.arange(2)
    for arm, name, color, shift, marker in [
        (reference, "历史最佳", BLUE, -0.18, "s"),
        (original, "本次基线", TEAL, 0.18, "o"),
    ]:
        length = np.array([float(x["predicted_nt"]) for x in arm])
        statuses = np.array([x["shared_status"] for x in arm])
        hit = np.abs(length - target) <= 10
        pct = [100 * hit[target == nt].mean() for nt in NT]
        left.plot(NT[1:], pct[1:], marker=marker, color=color, label=name, lw=2)
        left.scatter([0], pct[:1], marker=marker, color=color, zorder=3)
        vals = [
            np.sum((target == 0) & (length > 10) & (statuses == s))
            for s in ("zero_nt", "poly_present")
        ]
        rects = right.bar(centers + shift, vals, width=0.33, color=color, label=name)
        right.bar_label(rects, fmt="%d", padding=4, size=10)
    left.set(xticks=NT, ylim=(25, 102), xlim=(-8, 159))
    left.axvline(10, ls=":", color=GRAY, lw=1)
    left.legend(loc="upper right")
    right.set(xticks=centers, xticklabels=["判为 0 nt", "判为有 Poly"], ylim=(0, 280))
    right.legend(loc="upper right")
    save(fig, out, "04_validation")


def main():
    """Use the parent Python environment and a new external directory per render."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/local.yaml"))
    paths = load_config(parser.parse_args().config).paths
    if not paths.work_root or not paths.data_root:
        raise ValueError("Set HOLYPOLY_WORK_ROOT and HOLYPOLY_DATA_ROOT")
    work = paths.work_root.resolve(strict=True)
    results = work / paths.results_dir
    forbidden = [
        paths.data_root.resolve(strict=True),
        Path(__file__).resolve().parents[3],
    ]
    if paths.pod5_root:
        forbidden.append(paths.pod5_root.resolve())
    if (
        results.resolve() != results
        or not results.is_relative_to(work)
        or any(results.is_relative_to(p) for p in forbidden)
    ):
        raise ValueError("Unsafe report output path")
    run, head, a, b = inputs(results)
    out = Path(mkdtemp(prefix="length-figures-", dir=results))
    print(out, flush=True)
    os.environ["MPLCONFIGDIR"] = str(out / ".mpl")
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import get_font_names

    fonts = get_font_names()
    options = ["Noto Sans CJK SC", "Noto Sans CJK JP", "Microsoft YaHei", "SimHei"]
    cjk = next((f for f in options if f in fonts), None)
    if cjk is None:
        raise RuntimeError(
            "Chinese labels require Noto Sans CJK or Microsoft YaHei/SimHei"
        )
    plt.rcParams.update(
        {
            "font.family": ["DejaVu Sans", cjk],
            "font.size": 11,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": GRAY,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": GRAY,
            "ytick.color": GRAY,
            "legend.frameon": False,
            "legend.fontsize": 10.5,
            "svg.fonttype": "none",
            "axes.unicode_minus": True,
        }
    )
    target, frames, local, gates, alpha, pred, correction = (
        np.array([float(row[k]) for row in a])
        for k in [
            "nominal_length_nt",
            "valid_frames",
            "s_local",
            "gate_sum",
            "alpha",
            "predicted_nt",
            "rate_correction_nt",
        ]
    )
    unit = head["poly_stride"] / np.clip(local, *head["s_local_clamp"])
    if head["use_exit_bias"] or not np.allclose(
        unit * gates * alpha + correction, pred, rtol=0, atol=0.001
    ):
        raise ValueError("Unexpected length decomposition")
    duration(plt, out, frames, gates, unit * frames * alpha, pred, target)
    interventions(plt, out, run)
    rates(plt, out, run, target, unit * frames, head)
    validation(plt, out, target, a, b)
    plt.close("all")


if __name__ == "__main__":
    main()

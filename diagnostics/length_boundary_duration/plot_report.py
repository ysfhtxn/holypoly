"""Plot temporary diagnostic tables and compressed signal profiles on CPU."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def main() -> None:
    """Produce a self-contained Chinese report without loading signals or weights."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if not output.is_relative_to(ROOT / "outputs"):
        raise ValueError("output must be inside diagnostic outputs/")
    os.environ["MPLCONFIGDIR"] = str(output / "cache/matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary = json.loads((output / "metadata_summary.json").read_text())
    with (output / "read_audit.tsv").open(newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    matched = [r for r in rows if r["head_samples_per_nt"]]
    validation = [r for r in matched if r["split"] == "validation"]
    lengths = sorted({float(r["nominal_length_nt"]) for r in validation})
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    colors = {60: "#D18A49", 80: "#527DB1", 150: "#5A9570"}
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
    for ax, field, label in zip(
        axes,
        ("candidate_samples", "head_samples_per_nt", "duration_proxy_nt"),
        (
            "Candidate duration (samples)",
            "Head duration (samples/base)",
            "Head-normalized duration (proxy nt)",
        ),
        strict=True,
    ):
        values = [
            [
                float(r[field])
                for r in validation
                if float(r["nominal_length_nt"]) == length
            ]
            for length in lengths
        ]
        ax.boxplot(
            values,
            positions=lengths,
            widths=8,
            whis=(5, 95),
            showfliers=False,
            manage_ticks=False,
        )
        ax.set_xticks(lengths)
        ax.set_xlabel("Construct nominal length (nt; weak label)")
        ax.set_ylabel(label)
        ax.set_yscale("log")
        if field == "duration_proxy_nt":
            ax.plot(
                [20, 150],
                [20, 150],
                "--",
                color="gray",
                label="y = nominal (not truth)",
            )
            ax.legend(fontsize=8)
    fig.suptitle(
        f"Validation: same head-matched cohort, n={len(validation)}; "
        "whiskers 5-95%, tails in TSV"
    )
    fig.savefig(figures / "01_validation_duration_and_head_speed.png", dpi=180)
    plt.close(fig)

    # Use the same matched cohort for both features to control missing head labels.
    separation = []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, field, label in zip(
        axes,
        ("candidate_samples", "duration_proxy_nt"),
        ("Candidate duration (samples)", "Head-normalized duration (proxy nt)"),
        strict=True,
    ):
        groups = []
        for length in (60, 80):
            values = np.sort(
                [
                    float(r[field])
                    for r in validation
                    if float(r["nominal_length_nt"]) == length
                ]
            )
            groups.append(values)
            ax.step(
                values,
                np.arange(1, len(values) + 1) / len(values),
                where="post",
                color=colors[length],
                label=f"{length} nt (n={len(values)})",
            )
        left = np.searchsorted(groups[0], groups[1], side="left")
        right = np.searchsorted(groups[0], groups[1], side="right")
        probability = float(np.mean((left + right) / (2 * len(groups[0]))))
        separation.append(
            {
                "feature": field,
                "probability_80_gt_60": probability,
                "counts": list(map(len, groups)),
            }
        )
        ax.set_xscale("log")
        ax.set_xlabel(label)
        ax.set_ylabel("Cumulative fraction")
        ax.set_title(f"Validation P(80 > 60), ties half: {probability:.3f}")
        ax.legend()
    fig.savefig(figures / "02_validation_60_vs_80_separation.png", dpi=180)
    plt.close(fig)
    (output / "matched_separation.json").write_text(
        json.dumps(separation, indent=2) + "\n"
    )

    test = [r for r in matched if r["split"] == "test" and r["regression_length_nt"]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for ax, field, label in zip(
        axes,
        ("candidate_samples", "duration_proxy_nt"),
        ("Candidate duration (samples)", "Head-normalized duration (proxy nt)"),
        strict=True,
    ):
        for length in (60, 80, 150):
            group = [r for r in test if float(r["nominal_length_nt"]) == length]
            ax.scatter(
                [float(r[field]) for r in group],
                [float(r["regression_length_nt"]) for r in group],
                s=7,
                alpha=0.3,
                color=colors[length],
                label=f"{length} nt",
            )
        ax.set_xscale("log")
        ax.set_xlabel(label)
        ax.set_ylabel("Network length prediction (nt)")
        ax.legend()
    fig.suptitle(
        "Existing test predictions: descriptive only, no fitting or threshold selection"
    )
    fig.savefig(figures / "03_test_predictions_vs_duration.png", dpi=180)
    plt.close(fig)

    profiles_path = output / "signal_profiles.json"
    profiles = json.loads(profiles_path.read_text()) if profiles_path.exists() else []
    for length in (60, 80, 150):
        group = [r for r in profiles if r["nominal_length_nt"] == length]
        for page_start in range(0, len(group), 5):
            page = group[page_start : page_start + 5]
            fig, axes = plt.subplots(
                len(page),
                2,
                figsize=(14, 3 * len(page)),
                squeeze=False,
                layout="constrained",
            )
            for pair, row in zip(axes, page, strict=True):
                for ax, key in zip(pair, ("full", "candidate_context"), strict=True):
                    trace = row[key]
                    ax.fill_between(
                        trace["sample"],
                        trace["min_pa"],
                        trace["max_pa"],
                        alpha=0.2,
                        color="#527DB1",
                    )
                    ax.plot(trace["sample"], trace["mean_pa"], lw=0.5, color="#527DB1")
                    ax.axvspan(
                        row["chunk_start_sample"],
                        row["chunk_end_sample"],
                        color="#D18A49",
                        alpha=0.15,
                        label="Candidate, not verified Poly",
                    )
                    ax.axvspan(
                        row["head_start_sample"],
                        row["head_end_sample"],
                        color="#5A9570",
                        alpha=0.2,
                        label="Reference-head window",
                    )
                    ax.axvline(
                        row["head_boundary_sample"],
                        color="#B45252",
                        lw=1,
                        label="Provisional head boundary",
                    )
                    ax.set_xlim(trace["sample"][0], trace["sample"][-1])
                    ax.set_ylabel("Current (pA)")
                    ax.set_xlabel("Raw sample, acquisition order")
                pair[0].set_title(
                    f"{length} nt; ID ...{row['read_id'][-8:]}; "
                    f"duration rank {row['duration_rank']}; {row['orientation']}"
                )
                pair[1].set_title(
                    f"Candidate={row['candidate_samples']} samples; "
                    f"head={row['head_samples_per_nt']:.2f} samples/base; "
                    f"proxy={row['duration_proxy_nt']:.1f}"
                )
            axes[0, 0].legend(fontsize=7, loc="upper left")
            fig.savefig(
                figures / f"signal_{length:03d}nt_page{page_start // 5 + 1}.png",
                dpi=150,
            )
            plt.close(fig)

    group_map = {(r["split"], r["nominal_length_nt"]): r for r in summary["groups"]}
    rejected = summary["upstream_audit_counts"].get(
        "head_free_signal_empty_or_exceeds_chunk", "unknown"
    )
    lines = [
        "# 长度边界与时长诊断",
        "",
        "这是可整体删除的中间检查；未修改模型、标签或已有结果。",
        "",
        "## 已确认",
        "",
        f"- 长度清单 {summary['rows']:,} 条；"
        f"配套 head {summary['sequence_matches']:,} 条。",
        f"- 区间异常计数：`{summary['interval_counts']}`。",
        "- Dataset 对超长候选报错，不会静默裁切；当前候选按完整区间读取后右侧补零。",
        f"- 制作汇总中超长/空候选拒绝计数：{rejected}。"
        "未扫描全量 audit，不能判断各长度拒绝比例。",
        "",
        "Validation 中位数（弱标称标签；head 数据缺失时只统计可匹配 read）：",
        "",
        "| 标称长度 | 候选 samples | head samples/base | 时长代理 nt |",
        "|---:|---:|---:|---:|",
    ]
    for length in (0, 20, 40, 60, 80, 100, 150):
        g = group_map[("validation", float(length))]
        lines.append(
            f"| {length} | {g['candidate_samples']['median']:.1f} | "
            f"{g['head_samples_per_nt']['median']:.2f} | "
            f"{g['duration_proxy_nt']['median']:.1f} |"
        )
    lines += [
        "",
        "60/80 nt 同一批 head-matched validation read 的分离程度"
        "（0.5≈无排序，1≈80 全部更长）：",
        "",
    ]
    for row in separation:
        lines.append(
            f"- {row['feature']}: "
            f"P(80 > 60)={row['probability_80_gt_60']:.3f}，"
            f"组样本数 {row['counts']}。"
        )
    lines += [
        "",
        "训练集拟合的两参数线性时长基线，在同一 head-matched validation 上：",
        "",
    ]
    for baseline in summary["baselines"]:
        metric = baseline["validation"]["all"]
        lines.append(
            f"- {baseline['feature']}: 平均绝对偏差 {metric['mae_nt']:.2f} nt；"
            f"±10 nt 比例 {metric['within_10nt']:.1%}；n={metric['n']}。"
        )
    lines += [
        "- 这不是网络性能上限；线性基线受背景、0 nt 和长尾值影响，不能直接替代长度头。",
        "",
        "## 支持的解释与限制",
        "",
        "- 根据上述中位数和分离统计，判断 60/80 nt 是否受时长混杂影响；"
        "head 时长不是 Poly 局部测序速度真值。",
        "- 即使时长代理较高而网络预测偏低，也不能单凭代理确定误差来源；"
        "仍需验证边界和局部速度。",
        "- 0 nt 也有较长非零候选，说明 raw-edge 候选时长不能直接当 Poly 长度。",
        f"- {len(profiles)} 条信号按 validation 时长分位数选取，"
        "刻意覆盖极端与典型样本，不代表异常发生率。",
        "- trace 只展示形态；缺少独立定位标签，"
        "不能凭平稳电流宣称 Poly 起止或完整性已确认。",
        "- 当前无 validation 网络逐 read 预测；已有 test 结果仅做描述，"
        "不拟合校正或选阈值。",
        "",
        "## 建议的后续对照",
        "",
        "1. 先审阅分布和极端 trace；如需要，再对指定 read 查询 BAM/moves，不全扫。",
        "2. 验证显式 head 速度/上下文特征或局部速度归一化；"
        "另建实验，不修改当前网络结果。",
        "3. 不直接用本次时长代理替代标签，不按 test 调参数，不据此重新定义 0 nt。",
        "",
        "## 文件",
        "",
        "- `read_audit.tsv`：全部清单的区间、时长和已有预测关联。",
        "- `metadata_summary.json`：分组统计、输入来源、train-only 基线。",
        "- `matched_separation.json`：相同 validation 队列的 60/80 分离统计。",
        "- `signal_selection.tsv`、`signal_probe_summary.tsv`：抽查清单与信号统计。",
        "- `signal_profiles.json`：降采样展示轮廓，非完整原始信号。",
        "- `figures/`：3 张统计图和 6 张信号图。",
        "",
    ]
    (output / "REPORT.md").write_text("\n".join(lines))
    print(
        json.dumps(
            {
                "report": str(output / "REPORT.md"),
                "figures": len(list(figures.glob("*.png"))),
            }
        )
    )


if __name__ == "__main__":
    main()

"""Signal review gallery, cautious verdict counts, and train-only shortcut probes."""

from __future__ import annotations

import argparse
import html
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from audit import ROOT, read_table, save_json, stratum, write_table


def finite(row: dict, name: str) -> float | None:
    """Preserve unavailable features rather than encode a biological zero."""
    try:
        value = float(row[name])
        return value if np.isfinite(value) else None
    except (KeyError, ValueError, TypeError):
        return None


def metrics(rows: list[dict], prediction: np.ndarray) -> dict:
    """Report construct-nominal agreement, never read-level accuracy."""
    error = prediction - np.asarray([float(row["nominal_length_nt"]) for row in rows])
    return {
        "n": len(rows),
        "mean_absolute_nominal_deviation_nt": float(np.abs(error).mean()),
        "bias_vs_nominal_nt": float(error.mean()),
        "within_10_nominal_fraction": float((np.abs(error) <= 10).mean()),
    }


def regression(
    train: list[dict], evaluation: list[dict], fields: list[str]
) -> tuple[np.ndarray, dict]:
    """Fit fixed ridge (0.01), imputations and scaling on train only."""
    if not train or not evaluation:
        raise ValueError("nonempty train and evaluation required")
    x = np.asarray(
        [
            [
                finite(row, field) if finite(row, field) is not None else np.nan
                for field in fields
            ]
            for row in train
        ]
    )
    z = np.asarray(
        [
            [
                finite(row, field) if finite(row, field) is not None else np.nan
                for field in fields
            ]
            for row in evaluation
        ]
    )
    medians = np.asarray(
        [
            np.nanmedian(x[:, i]) if np.isfinite(x[:, i]).any() else 0.0
            for i in range(len(fields))
        ]
    )
    x, z = np.where(np.isnan(x), medians, x), np.where(np.isnan(z), medians, z)
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-10] = 1
    x = np.column_stack([np.ones(len(x)), (x - mean) / scale])
    z = np.column_stack([np.ones(len(z)), (z - mean) / scale])
    penalty = np.eye(x.shape[1]) * 0.01
    penalty[0, 0] = 0
    target = np.asarray([float(row["nominal_length_nt"]) for row in train])
    beta = np.linalg.solve(x.T @ x + penalty, x.T @ target)
    return np.maximum(0, z @ beta), {
        "fields": fields,
        "imputation_medians": medians.tolist(),
        "train_means": mean.tolist(),
        "train_scales": scale.tolist(),
        "coefficients": beta.tolist(),
        "ridge": 0.01,
    }


def source_only(
    train: list[dict], evaluation: list[dict], field: str
) -> tuple[np.ndarray, dict]:
    """Use train source-group means; unknown sources fall back to train mean."""
    groups = defaultdict(list)
    for row in train:
        groups[row[field]].append(float(row["nominal_length_nt"]))
    global_mean = float(np.mean([float(row["nominal_length_nt"]) for row in train]))
    means = {key: float(np.mean(value)) for key, value in groups.items()}
    return np.asarray([means.get(row[field], global_mean) for row in evaluation]), {
        "source_field": field,
        "train_source_means": means,
        "unknown_evaluation_sources": sum(
            row[field] not in means for row in evaluation
        ),
    }


def baseline_comparison(
    metadata: list[dict], audited: list[dict], primary: str
) -> tuple[list[dict], list[dict], list[dict]]:
    """Compare fixed probes without cross-split read leakage or test tuning."""
    results, predictions, configurations = [], [], []
    for row in metadata + audited:
        row["candidate_samples"] = int(row["chunk_end_sample"]) - int(
            row["chunk_start_sample"]
        )
    populations = {
        "full_manifest_metadata": metadata,
        "matched_signal_sample": [
            row for row in audited if row["signal_status"] == "ok"
        ],
    }
    for population, rows in populations.items():
        train = [
            row for row in rows if row["cohort"] == primary and row["split"] == "train"
        ]
        train_ids = {row["read_id"] for row in train}
        for cohort in sorted({row["cohort"] for row in rows}):
            eligible = [
                row
                for row in rows
                if row["cohort"] == cohort and row["split"] == "validation"
            ]
            evaluation = [row for row in eligible if row["read_id"] not in train_ids]
            if not train or not evaluation:
                continue
            probes = {"duration_only": ["candidate_samples"]}
            if population == "matched_signal_sample":
                probes.update(
                    {
                        "raw_edge_only": [
                            "raw_edge_median_pa",
                            "called_raw_edge_gc_fraction",
                        ],
                        "duration_plus_edge": [
                            "candidate_samples",
                            "raw_edge_median_pa",
                            "called_raw_edge_gc_fraction",
                        ],
                    }
                )
            for name, fields in probes.items():
                predicted, config = regression(train, evaluation, fields)
                config.update(population=population, cohort=cohort, probe=name)
                configurations.append(config)
                result = {
                    "population": population,
                    "train_cohort": primary,
                    "evaluation_cohort": cohort,
                    "probe": name,
                    "train_n": len(train),
                    "excluded_train_overlap": len(eligible) - len(evaluation),
                    **metrics(evaluation, predicted),
                }
                results.append(result)
                predictions.extend(
                    {
                        "population": population,
                        "cohort": cohort,
                        "probe": name,
                        "read_id": row["read_id"],
                        "nominal_length_nt": row["nominal_length_nt"],
                        "prediction_nt": float(value),
                    }
                    for row, value in zip(evaluation, predicted, strict=True)
                )
            field = (
                "pod5_file_id"
                if population == "full_manifest_metadata"
                else "acquisition_id"
            )
            predicted, config = source_only(train, evaluation, field)
            configurations.append(
                {
                    "population": population,
                    "cohort": cohort,
                    "probe": "source_only",
                    **config,
                }
            )
            results.append(
                {
                    "population": population,
                    "train_cohort": primary,
                    "evaluation_cohort": cohort,
                    "probe": "source_only",
                    "train_n": len(train),
                    "excluded_train_overlap": len(eligible) - len(evaluation),
                    **metrics(evaluation, predicted),
                }
            )
    return results, predictions, configurations


def review_counts(rows: list[dict], annotations: list[dict]) -> list[dict]:
    """Keep reviewer judgments separate from automatic risk flags and abstentions."""
    mapping = {row["audit_key"]: row for row in annotations}
    if len(mapping) != len(annotations) or set(mapping) != {
        row["audit_key"] for row in rows
    }:
        raise ValueError(
            "annotations must contain each selected audit key exactly once"
        )
    groups = defaultdict(list)
    for row in rows:
        value = mapping[row["audit_key"]]
        if value["review_verdict"] not in {"", "可信", "存疑", "无法判断"}:
            raise ValueError("unknown manual review verdict")
        if value["review_verdict"] and not value["reviewer"].strip():
            raise ValueError("manual verdict requires reviewer attribution")
        groups[row["cohort"], stratum(row), row["split"]].append(row)
    summaries = []
    for (cohort, group, split), selected in sorted(groups.items()):
        reviewed = sum(
            bool(mapping[row["audit_key"]]["review_verdict"]) for row in selected
        )
        counts = Counter(
            mapping[row["audit_key"]]["review_verdict"] or row["automatic_assessment"]
            for row in selected
        )
        summaries.append(
            {
                "cohort": cohort,
                "stratum": group,
                "split": split,
                "n": len(selected),
                "manually_reviewed": reviewed,
                "credible": counts["可信"],
                "suspect": counts["存疑"],
                "undetermined": counts["无法判断"],
                "credible_fraction": counts["可信"] / len(selected),
                "suspect_fraction": counts["存疑"] / len(selected),
                "undetermined_fraction": counts["无法判断"] / len(selected),
                "scope": "provisional_signal_suitability_not_read_length_truth",
            }
        )
    return summaries


def plot_gallery(directory: Path, rows: list[dict], waveforms: list[dict]) -> None:
    """Show every sampled read without revealing nominal labels by default."""
    os.environ["MPLCONFIGDIR"] = str(ROOT / "outputs/cache/matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures = directory / "figures"
    figures.mkdir(exist_ok=False)
    mapping = {row["audit_key"]: row for row in waveforms}
    for i, row in enumerate(rows):
        if row["audit_key"] not in mapping:
            continue
        fig, axes = plt.subplots(1, 3, figsize=(14, 2.6), layout="constrained")
        for axis, kind in zip(axes, ("full", "boundary", "candidate"), strict=True):
            values = mapping[row["audit_key"]][kind]
            x = values["sample"]
            axis.fill_between(
                x,
                values["min_pa"],
                values["max_pa"],
                color="#94a3b8",
                alpha=0.4,
                linewidth=0,
            )
            axis.plot(x, values["median_pa"], color="#334155", linewidth=0.7)
            a, b = int(row["chunk_start_sample"]), int(row["chunk_end_sample"])
            axis.axvspan(a, b, color="#0d9488", alpha=0.12)
            axis.axvline(
                int(row["head_boundary_sample"]),
                color="#d97706",
                linestyle="--",
                linewidth=0.8,
            )
            axis.set(
                xlim=(min(x), max(x)) if len(x) > 1 else (x[0] - 1, x[0] + 1),
                xlabel="Original raw sample",
                ylabel="Current (pA)",
                title=kind,
            )
        fig.suptitle(
            (
                f"{row['audit_key']} | acquisition orientation: "
                f"{row['orientation']} | provisional candidate in green"
            ),
            fontsize=10,
        )
        fig.savefig(figures / f"{row['audit_key']}.svg")
        plt.close(fig)
        if (i + 1) % 100 == 0:
            print(f"Gallery: {i + 1}/{len(rows)}", flush=True)
    cards = []
    for row in rows:
        alias = row["audit_key"]
        image = (
            f'<img loading="lazy" src="figures/{alias}.svg" alt="{alias} waveform">'
            if alias in mapping
            else "<p>Signal unavailable</p>"
        )
        card = (
            (ROOT / "review_card.html")
            .read_text()
            .format(
                alias=alias,
                image=image,
                cohort=html.escape(row["cohort"]),
                stratum=html.escape(stratum(row)),
                split=row["split"],
                flags=html.escape(
                    row.get("automatic_flags", row.get("failure_reason", ""))
                ),
                observed=row.get("observed_sequence_length_nt", ""),
            )
        )
        cards.append(card)
    content = (
        (ROOT / "review_template.html")
        .read_text()
        .replace("__CARDS__", "\n".join(cards))
    )
    (directory / "review.html").write_text(content)


def main() -> None:
    """Analyze only extracted tables; never reopen raw data or use a GPU."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--primary-cohort", required=True)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--report-name", default="analysis")
    parser.add_argument("--no-gallery", action="store_true")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve(strict=True)
    if not run_dir.is_relative_to(ROOT / "outputs"):
        raise ValueError("analysis inputs must remain inside this diagnostic outputs")
    output = (run_dir / args.report_name).resolve()
    if not output.is_relative_to(run_dir) or output == run_dir or output.exists():
        raise ValueError("choose a new report directory inside this audit run")
    rows = read_table(run_dir / "read_audit.tsv")
    annotations_path = args.annotations or run_dir / "review_annotations.tsv"
    if not annotations_path.resolve().is_relative_to(ROOT / "outputs"):
        raise ValueError("review annotations must stay inside diagnostic outputs")
    counts = review_counts(rows, read_table(annotations_path))
    metadata = read_table(run_dir / "baseline_metadata.tsv")
    comparison, predictions, configurations = baseline_comparison(
        metadata, rows, args.primary_cohort
    )
    output.mkdir()
    write_table(output / "review_counts.tsv", counts)
    write_table(output / "baseline_comparison.tsv", comparison)
    write_table(output / "baseline_predictions.tsv", predictions)
    save_json(output / "baseline_configuration.json", configurations)
    sources = Counter(
        (row["cohort"], row.get("acquisition_id", "unknown"), stratum(row))
        for row in rows
    )
    write_table(
        output / "source_strata.tsv",
        [
            {"cohort": key[0], "acquisition_id": key[1], "stratum": key[2], "n": n}
            for key, n in sorted(sources.items())
        ],
    )
    by_cohort = {}
    for cohort in sorted({row["cohort"] for row in rows}):
        selected = [row for row in rows if row["cohort"] == cohort]
        runs = sorted(
            {row["acquisition_id"] for row in selected if row.get("acquisition_id")}
        )
        by_cohort[cohort] = {
            "n": len(selected),
            "signal_failures": sum(row["signal_status"] != "ok" for row in selected),
            "automatic_suspect": sum(
                row["automatic_assessment"] == "存疑" for row in selected
            ),
            "called_nominal_discordance": sum(
                row.get("called_nominal_discordance") == "True" for row in selected
            ),
            "acquisition_ids": runs,
            "independent_lengths_available": 0,
        }
    summary = {
        "cohorts": by_cohort,
        "manually_reviewed": sum(row["manually_reviewed"] for row in counts),
        "independent_length_validation": "not_available_user_confirmed",
        "neural_model_causal_shortcut_test": "not_performed_no_model_loaded",
        "review_counts_scope": (
            "mixed automatic flags and manual verdicts, attribution "
            "explicit; unknown does not mean clean"
        ),
        "baseline_target": "construct_nominal_weak_labels",
        "source_overlap": {
            cohort: sorted(
                set(values["acquisition_ids"])
                & set(by_cohort[args.primary_cohort]["acquisition_ids"])
            )
            for cohort, values in by_cohort.items()
            if cohort != args.primary_cohort
        },
    }
    save_json(output / "summary.json", summary)
    gallery = "review.html" if not args.no_gallery else "../analysis/review.html"
    lines = [
        "# 数据集质量审计",
        "",
        "## 范围与判读",
        "",
        (
            "按长度×Poly 类型、0 nt 两方向分层，每组原 tr"
            "ain/validation 各抽10条；不足单列。未使用 te"
            "st。"
        ),
        (
            "自动标记为风险分流，不认证边界、生物学完整性"
            "或真实长度；没有自动异常的样本暂列无法判断，"
            "等待人工复核。"
        ),
        (
            "可信/存疑/无法判断均限于信号适用性，人工复核"
            "人及比例见 review_counts.tsv；比例仅描述本次"
            "分层样本。"
        ),
        (
            "用户确认没有独立逐 read 长度测量；Dorado 观"
            "察值与标称值分开记录，不计算真值准确率或标签"
            "错误率。"
        ),
        "",
        "## 本轮结果",
        "",
        "| Cohort | 抽查 | 自动存疑 | 信号读取失败 | 独立长度测量 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, values in by_cohort.items():
        lines.append(
            f"| {name} | {values['n']} | {values['automatic_suspect']} | "
            f"{values['signal_failures']} | 0 |"
        )
    lines += [
        "",
        f"已人工标注：{summary['manually_reviewed']} 条。",
        "",
        "## 时长及来源/边缘对照",
        "",
        (
            "只在指定主 cohort 的 train 拟合；所有比较使"
            "用 validation，并排除与该模型 train 重叠的 r"
            "ead ID。"
        ),
        (
            "完整 manifest 的时长/文件来源对照，与信号抽"
            "样子集的边缘对照分开报告，不能跨表直接归因。"
        ),
        "raw_edge_only 使用 raw edge 64 samples 电流中位数与末端32个叫出碱基 GC 比例；",
        "没有已知接头参考，不能把该区段叫作接头；长 Poly 也可能到达 raw edge。",
        (
            "这是线索筛查，不能证明生产神经网络依赖该特征"
            "。独立批次是否存在按 acquisition ID 判断，不"
            "以目录名代替。"
        ),
        "",
        (
            "| Population | Evaluation | Probe | Train n | Eval n | "
            "平均绝对标称偏差 nt | 标称±10 nt比例 |"
        ),
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for result in comparison:
        lines.append(
            f"| {result['population']} | {result['evaluation_cohort']} | "
            f"{result['probe']} | {result['train_n']} | {result['n']} | "
            f"{result['mean_absolute_nominal_deviation_nt']:.2f} | "
            f"{result['within_10_nominal_fraction']:.1%} |"
        )
    lines += [
        "",
        "## 风险与后续",
        "",
        (
            "- 已输出异常电流分位数、ADC数值极限比例、相"
            "邻跳变、首尾电流差和分块跃迁；阈值为预先固定"
            "的技术启发式。"
        ),
        (
            "- 未执行低方差删除。电流跨度/跳变也可能是真"
            "实分子状态，不自动删除、不重写标签。"
        ),
        (
            "- 补充比对仅在投影到主序列后与 head 后缀重叠"
            "时记风险；同一 BAM 的边界重现不是独立验证。"
        ),
        (
            "- 接头身份、截断原因、逐 read 真值和模型的因"
            "果捷径仍未确认；需要独立实验、接头参考或模型"
            "干预实验。"
        ),
        (
            "- 所有原始输入只读，实际读取和文件 size/mtim"
            "e 核对见上级 extraction_summary.json。"
        ),
        "",
        f"[逐 read 盲审画廊]({gallery})；"
        "[分层比例](review_counts.tsv)；"
        "[来源分层](source_strata.tsv)。",
        "",
    ]
    (output / "REPORT.md").write_text("\n".join(lines))
    if not args.no_gallery:
        plot_gallery(output, rows, json.loads((run_dir / "waveforms.json").read_text()))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

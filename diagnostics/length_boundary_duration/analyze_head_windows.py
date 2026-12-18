"""Summarize head-window consistency without fitting models or touching test data."""

from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np
from probe_head_windows import OFFSETS, save_table, table

ROOT = Path(__file__).resolve().parent


def quantiles(values: list[float]) -> dict:
    """Describe finite observations; preserve an explicit empty state."""
    array = np.asarray(values, dtype=float)
    if not len(array):
        return {"n": 0, "p10": None, "median": None, "p90": None}
    return {
        "n": len(array),
        **dict(
            zip(
                ("p10", "median", "p90"),
                map(float, np.quantile(array, [0.1, 0.5, 0.9])),
                strict=True,
            )
        ),
    }


def ranks(values: np.ndarray) -> np.ndarray:
    """Compute average ranks, including ties, for descriptive Spearman rho."""
    order = np.argsort(values, kind="stable")
    ordered = values[order]
    edges = np.r_[0, np.flatnonzero(np.diff(ordered)) + 1, len(values)]
    result = np.empty(len(values))
    for start, end in zip(edges[:-1], edges[1:], strict=True):
        result[order[start:end]] = (start + end - 1) / 2
    return result


def spearman(first: list[float], second: list[float]) -> float | None:
    """Return no correlation for insufficient or constant paired observations."""
    if len(first) < 3:
        return None
    left, right = ranks(np.asarray(first)), ranks(np.asarray(second))
    if np.std(left) == 0 or np.std(right) == 0:
        return None
    return float(np.corrcoef(left, right)[0, 1])


def order_probability(low: np.ndarray, high: np.ndarray) -> float:
    """P(high>low)+half ties; a descriptive ordering probability, not accuracy."""
    ordered = np.sort(low)
    return float(
        np.mean(
            (
                np.searchsorted(ordered, high, side="left")
                + np.searchsorted(ordered, high, side="right")
            )
            / (2 * len(low))
        )
    )


def paired_separation(
    low_raw: np.ndarray,
    high_raw: np.ndarray,
    low_rate: np.ndarray,
    high_rate: np.ndarray,
    *,
    rng: np.random.Generator,
    replicates: int,
) -> dict:
    """Compare normalization on identical reads, bootstrapping paired read rows.

    The bootstrap describes sampling uncertainty within these selected groups;
    it does not resolve context, shared-run dependence or label uncertainty.
    """
    raw = order_probability(low_raw, high_raw)
    normalized = order_probability(low_raw / low_rate, high_raw / high_rate)
    differences = []
    for _ in range(replicates):
        low = rng.integers(len(low_raw), size=len(low_raw))
        high = rng.integers(len(high_raw), size=len(high_raw))
        differences.append(
            order_probability(
                low_raw[low] / low_rate[low], high_raw[high] / high_rate[high]
            )
            - order_probability(low_raw[low], high_raw[high])
        )
    return {
        "n60": len(low_raw),
        "n80": len(high_raw),
        "raw_order_probability": raw,
        "normalized_order_probability": normalized,
        "ordering_change": normalized - raw,
        "ordering_change_bootstrap_p025": float(np.quantile(differences, 0.025)),
        "ordering_change_bootstrap_p975": float(np.quantile(differences, 0.975)),
        "median_rate_60": float(np.median(low_rate)),
        "median_rate_80": float(np.median(high_rate)),
        "median_rate_ratio_60_over_80": float(
            np.median(low_rate) / np.median(high_rate)
        ),
    }


def main() -> None:
    """Write tables/reports entirely in the existing disposable diagnostic tree."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", required=True, type=Path)
    parser.add_argument("--bootstrap-replicates", type=int, default=1000)
    parser.add_argument("--random-seed", type=int, default=20260923)
    args = parser.parse_args()
    output = args.audit_dir.resolve()
    if not output.is_relative_to(ROOT / "outputs"):
        raise ValueError("audit directory must be local diagnostic output")
    if not 100 <= args.bootstrap_replicates <= 2000:
        raise ValueError("bootstrap replicates must be 100..2000")
    plan = json.loads((output / "plan.json").read_text())
    scan = json.loads((output / "scan_summary.json").read_text())
    reads = table(output / "read_metadata.tsv")
    rows = table(output / "window_metrics.tsv")
    if any(r["split"] != "validation" for r in [*reads, *rows]):
        raise ValueError("only validation metadata is permitted")
    accepted = {r["read_id"]: r for r in reads if not r["failure_reason"]}
    valid = [r for r in rows if r["status"] == "ok" and r["read_id"] in accepted]
    lookup = {(r["read_id"], r["window_id"]): r for r in valid}
    window_ids = sorted({r["window_id"] for r in rows})
    summary_rows = []
    for window_id in window_ids:
        for nominal in (60, 80, 150):
            all_rows = [
                r
                for r in rows
                if r["window_id"] == window_id
                and float(r["nominal_length_nt"]) == nominal
            ]
            group = [r for r in all_rows if r["status"] == "ok"]
            if not all_rows:
                continue
            stats = quantiles([float(r["samples_per_base"]) for r in group])
            summary_rows.append(
                {
                    "window_id": window_id,
                    "nominal_length_nt": nominal,
                    "attempted": len(all_rows),
                    "n": len(group),
                    "coverage_fraction": len(group) / len(all_rows),
                    "rate_p10": stats["p10"],
                    "rate_median": stats["median"],
                    "rate_p90": stats["p90"],
                    "median_base_dwell": quantiles(
                        [float(r["median_base_dwell_samples"]) for r in group]
                    )["median"],
                    "median_maximum_base_dwell_fraction": quantiles(
                        [float(r["maximum_base_dwell_fraction"]) for r in group]
                    )["median"],
                    "failures": json.dumps(
                        dict(
                            Counter(
                                r["failure_reason"]
                                for r in all_rows
                                if r["status"] != "ok"
                            )
                        )
                    ),
                }
            )
    consistency = []
    for width in (96, 32):
        fixed_ids = [
            f"fixed{width}_offset{offset + (32 if width == 32 else 0)}"
            for offset in OFFSETS
        ]
        for first, second in itertools.combinations(fixed_ids, 2):
            for nominal in (60, 80, 150):
                paired_ids = [
                    read_id
                    for read_id, r in accepted.items()
                    if float(r["nominal_length_nt"]) == nominal
                    and (read_id, first) in lookup
                    and (read_id, second) in lookup
                ]
                left = [
                    float(lookup[(read_id, first)]["samples_per_base"])
                    for read_id in paired_ids
                ]
                right = [
                    float(lookup[(read_id, second)]["samples_per_base"])
                    for read_id in paired_ids
                ]
                ratio = quantiles(list(np.asarray(left) / np.asarray(right)))
                consistency.append(
                    {
                        "window_bases": width,
                        "first": first,
                        "second": second,
                        "nominal_length_nt": nominal,
                        "n": len(paired_ids),
                        "within_group_spearman": spearman(left, right),
                        "within_read_rate_ratio_p10": ratio["p10"],
                        "within_read_rate_ratio_median": ratio["median"],
                        "within_read_rate_ratio_p90": ratio["p90"],
                    }
                )
    speed_features = []
    for read_id, source in accepted.items():
        feature = {
            "read_id": read_id,
            "nominal_length_nt": float(source["nominal_length_nt"]),
            "split": "validation",
            "candidate_samples": int(source["candidate_samples"]),
        }
        for window_id in window_ids:
            row = lookup.get((read_id, window_id))
            feature[window_id] = float(row["samples_per_base"]) if row else None
        for width in (96, 32):
            values = [
                feature[f"fixed{width}_offset{offset + (32 if width == 32 else 0)}"]
                for offset in OFFSETS
            ]
            usable = [v for v in values if v is not None]
            feature[f"fixed{width}_count"] = len(usable)
            feature[f"fixed{width}_all4_median"] = (
                float(np.median(usable)) if len(usable) == 4 else None
            )
            feature[f"fixed{width}_atleast2_median"] = (
                float(np.median(usable)) if len(usable) >= 2 else None
            )
        speed_features.append(feature)
    comparisons = []
    rng = np.random.default_rng(args.random_seed)
    feature_names = [
        *window_ids,
        *[
            f"fixed{w}_{policy}_median"
            for w in (96, 32)
            for policy in ("all4", "atleast2")
        ],
    ]
    for feature in feature_names:
        low = [
            r
            for r in speed_features
            if r["nominal_length_nt"] == 60 and r[feature] is not None
        ]
        high = [
            r
            for r in speed_features
            if r["nominal_length_nt"] == 80 and r[feature] is not None
        ]
        if len(low) < 10 or len(high) < 10:
            continue
        comparisons.append(
            {
                "feature": feature,
                **paired_separation(
                    np.asarray([r["candidate_samples"] for r in low]),
                    np.asarray([r["candidate_samples"] for r in high]),
                    np.asarray([r[feature] for r in low]),
                    np.asarray([r[feature] for r in high]),
                    rng=rng,
                    replicates=args.bootstrap_replicates,
                ),
            }
        )
    # Compare each disjoint fixed window with the existing adaptive window only
    # where raw-sample intervals do not overlap, avoiding tautological correlation.
    adaptive_consistency = []
    for window_id in [w for w in window_ids if w.startswith("fixed")]:
        for nominal in (60, 80, 150):
            paired = []
            overlapping = 0
            for read_id, source in accepted.items():
                if float(source["nominal_length_nt"]) != nominal:
                    continue
                fixed = lookup.get((read_id, window_id))
                adaptive = lookup.get((read_id, "existing_adaptive96"))
                if fixed is None or adaptive is None:
                    continue
                if max(
                    int(fixed["raw_start_sample"]), int(adaptive["raw_start_sample"])
                ) < min(int(fixed["raw_end_sample"]), int(adaptive["raw_end_sample"])):
                    overlapping += 1
                    continue
                paired.append(
                    (
                        float(fixed["samples_per_base"]),
                        float(adaptive["samples_per_base"]),
                    )
                )
            adaptive_consistency.append(
                {
                    "window_id": window_id,
                    "nominal_length_nt": nominal,
                    "n_nonoverlapping": len(paired),
                    "n_overlap_excluded": overlapping,
                    "spearman_nonoverlapping": spearman(
                        [a for a, _ in paired], [b for _, b in paired]
                    ),
                }
            )
    save_table(output / "window_summary.tsv", summary_rows)
    save_table(output / "paired_window_consistency.tsv", consistency)
    save_table(output / "adaptive_window_consistency.tsv", adaptive_consistency)
    save_table(output / "normalization_comparison.tsv", comparisons)
    save_table(output / "read_speed_features.tsv", speed_features)
    summary = {
        "selected_reads": len(reads),
        "usable_reads": len(accepted),
        "random_seed": args.random_seed,
        "bootstrap_replicates": args.bootstrap_replicates,
        "scan": scan,
        "windows": summary_rows,
        "within_group_consistency": consistency,
        "adaptive_disjoint_consistency": adaptive_consistency,
        "normalization": comparisons,
        "limitations": [
            "Validation-only diagnosis; no training, test selection or model fitting.",
            "Per-base dwell is move allocation, not independent speed or pauses.",
            "Fixed windows retain reference-context confounding across constructs.",
            "Matched motifs are short, sometimes at edges; context remains uncertain.",
            "Exact/quality filtering changes coverage; each comparison pairs reads.",
            "Bootstrap does not resolve shared runs or weak-label uncertainty.",
            "Length ordering is descriptive, not accuracy or Poly speed truth.",
        ],
    }
    (output / "analysis_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    lines = [
        "# 第二步：head 速度参照的窗口一致性",
        "",
        f"仅 {len(reads)} 条 validation read；可用 {len(accepted)} 条。"
        "没有训练、模型加载或 test 拟合。",
        "",
        "## 参考中共享的 motif（按参考预先选定，非按时长挑选）",
        "",
        "| motif | 完整长度 / 去两端4bp后长度 | 各参考起点 |",
        "|---|---:|---|",
    ]
    for motif in plan["motifs"]:
        lines.append(
            f"| {motif['window_id']} | {motif['full_bases']} / "
            f"{motif['core_bases']} | {motif['positions']} |"
        )
    lines += [
        "",
        "## 各窗口可用率与 samples/base 中位数",
        "",
        "| 窗口 | 标称 nt | 可用/尝试 | samples/base | "
        "单base分配时长中位数 | 最大单base分配占比中位数 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['window_id']} | {row['nominal_length_nt']} | "
            f"{row['n']}/{row['attempted']} | {row['rate_median']} | "
            f"{row['median_base_dwell']} | "
            f"{row['median_maximum_base_dwell_fraction']} |"
        )
    lines += [
        "",
        "## 互不重叠的内部窗口：组内相关",
        "",
        "| 窗口宽度 | 标称 nt | 各窗口对 n 范围 | 各窗口对 Spearman 范围 |",
        "|---|---:|---:|---:|",
    ]
    for width, nominal in itertools.product((96, 32), (60, 80, 150)):
        selected = [
            r
            for r in consistency
            if r["window_bases"] == width and r["nominal_length_nt"] == nominal
        ]
        correlations = [
            r["within_group_spearman"]
            for r in selected
            if r["within_group_spearman"] is not None
        ]
        counts = [r["n"] for r in selected]
        lines.append(
            f"| {width} | {nominal} | {min(counts)}–{max(counts)} | "
            f"{min(correlations) if correlations else None}–"
            f"{max(correlations) if correlations else None} |"
        )
    lines += [
        "",
        "## 相同 read 上的 60/80 排序比较",
        "",
        "P 为 P(80组值>60组值)+半数并列值，**不是准确率**。"
        "不同特征的可用 read 不完全相同，不能跨行直接比较优劣。",
        "all4 要求四窗口都可用；atleast2 允许窗口组合不同，仅作次要敏感性分析。",
        "",
        "| 特征 | n60/n80 | 原始时长 P | 归一化 P | "
        "变化的 bootstrap 95%区间 | 60/80 时长率中位数之比 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in comparisons:
        lines.append(
            f"| {row['feature']} | {row['n60']}/{row['n80']} | "
            f"{row['raw_order_probability']:.3f} | "
            f"{row['normalized_order_probability']:.3f} | "
            f"[{row['ordering_change_bootstrap_p025']:.3f}, "
            f"{row['ordering_change_bootstrap_p975']:.3f}] | "
            f"{row['median_rate_ratio_60_over_80']:.3f} |"
        )
    lines += [
        "",
        "## 解释边界",
        "",
        *[f"- {item}" for item in summary["limitations"]],
        "",
        "按 base 分配的时长集中并不等于真实停顿："
        "homopolymer undercall 与 move table 也会集中分配。",
        "固定内部窗口之间的组内一致性，可支持 read 层面的共同时间因素；"
        "不能独立证明该因素就是 Poly 局部速度。",
        "完整数值见 analysis_summary.json，"
        "其余表格保留失败、覆盖率和每个窗口对；没有重新定义任何标签。",
        "",
    ]
    (output / "REPORT.md").write_text("\n".join(lines))
    print(
        json.dumps(
            {
                "output": str(output),
                "selected_reads": len(reads),
                "comparisons": len(comparisons),
            }
        )
    )


if __name__ == "__main__":
    main()

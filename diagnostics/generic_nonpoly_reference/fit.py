"""Compare generic timing and quality-only controls without neural training."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from common import output_path, provenance, save_json, save_table, table
from regression import RobustSpline, metrics

MODELS = {
    "A_duration": (0,),
    "D_quality_only": (0, 1, 2, 3, 4),
    "B_generic_reference": (0, 1, 2, 3, 4, 5, 6),
    "C_generic_ratio": (0, 1, 2, 3, 4, 5, 6, 7),
}


def number(value) -> float:
    """Convert missing values to NaN for train-only imputation."""
    return float(value) if value not in (None, "") else float("nan")


def input_matrix(rows: list[dict]) -> np.ndarray:
    """Build a label/reference-blind matrix, recomputing every derived ratio."""
    result = []
    for row in rows:
        duration = number(row["candidate_samples"])
        rate = number(row["reference_samples_per_base"])
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("invalid fixed candidate duration")
        if math.isfinite(rate) and rate <= 0:
            raise ValueError("invalid generic timing rate")
        result.append(
            [
                np.log1p(duration),
                number(row["window_valid_count"]),
                number(row["window_mean_q"]),
                number(row["window_attempt_count"]),
                number(row["reference_available"]),
                np.log(rate),
                number(row["reference_log_rate_sd"]),
                np.log1p(duration / rate),
            ]
        )
    return np.asarray(result, dtype=float)


def strata(rows: list[dict]) -> list[list[int]]:
    """Artificial shuffle groups: nominal label, valid count and fixed Q bins.

    Labels are used only to preserve group association in this diagnostic control,
    never by window extraction or ordinary prediction. Bins were not tuned to data.
    """
    grouped = defaultdict(list)
    for index, row in enumerate(rows):
        quality = number(row["window_mean_q"])
        quality_bin = int(np.searchsorted([10, 15, 20, 25, 30], quality))
        if not math.isfinite(quality):
            quality_bin = -1
        key = (
            number(row["nominal_length_nt"]),
            int(row["window_valid_count"]),
            int(row["reference_available"]),
            quality_bin,
        )
        grouped[key].append(index)
    return list(grouped.values())


def shuffle_rates(rows: list[dict], rng: np.random.Generator) -> list[dict]:
    """Shuffle rate and dispersion jointly, retaining candidate and QC evidence."""
    shuffled = [dict(row) for row in rows]
    for group in strata(rows):
        for destination, donor in zip(group, rng.permutation(group), strict=True):
            for field in ("reference_samples_per_base", "reference_log_rate_sd"):
                shuffled[destination][field] = rows[donor][field]
    return shuffled


def bootstrap(predictions: dict, nominal: np.ndarray, seed: int, repeats: int) -> dict:
    """Paired read-bootstrap, stratified by nominal group; not biological repeats."""
    names = list(predictions)
    errors = np.asarray([np.abs(predictions[name] - nominal) for name in names])
    groups = [np.flatnonzero(nominal == value) for value in sorted(set(nominal))]
    rng, samples = np.random.default_rng(seed), []
    for _ in range(repeats):
        indices = np.concatenate([rng.choice(group, len(group)) for group in groups])
        samples.append(errors[:, indices].mean(axis=1))
    samples = np.asarray(samples)
    output = {}
    for index, name in enumerate(names):
        output[name] = {
            "deviation_read_bootstrap_95ci_nt": np.quantile(
                samples[:, index], [0.025, 0.975]
            ).tolist(),
        }
        for baseline in ("A_duration", "D_quality_only"):
            output[name][f"improvement_over_{baseline}_95ci_nt"] = np.quantile(
                samples[:, names.index(baseline)] - samples[:, index],
                [0.025, 0.975],
            ).tolist()
    return output


def main() -> None:
    """Fit fixed CPU models, retain every validation read and report coverage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=20260923)
    parser.add_argument("--bootstrap-repeats", type=int, default=1000)
    parser.add_argument("--shuffle-repeats", type=int, default=50)
    args = parser.parse_args()
    output = output_path(args.audit_dir)
    if args.bootstrap_repeats < 1 or args.shuffle_repeats < 1:
        raise ValueError("resampling counts must be positive")
    result_dir = output / f"fit-seed-{args.seed}"
    if result_dir.exists():
        raise ValueError("fit already exists; use a new experiment or seed")
    rows = table(output / "features.tsv")
    if not rows or len({row["read_id"] for row in rows}) != len(rows):
        raise ValueError("empty or duplicate read cohort")
    if {row["split"] for row in rows} != {"train", "validation"}:
        raise ValueError("test prohibited; require train and validation")
    train = [row for row in rows if row["split"] == "train"]
    valid = [row for row in rows if row["split"] == "validation"]
    train_x, valid_x = input_matrix(train), input_matrix(valid)
    train_y = np.asarray([number(row["nominal_length_nt"]) for row in train])
    valid_y = np.asarray([number(row["nominal_length_nt"]) for row in valid])
    if not np.isfinite(train_y).all() or not np.isfinite(valid_y).all():
        raise ValueError("invalid nominal targets")
    if not np.isfinite(train_x[:, 5]).any():
        raise ValueError("no usable train reference; inspect coverage before fitting")
    predictions, models, train_metrics, grouped = {}, {}, {}, []
    for name, columns in MODELS.items():
        model = RobustSpline(columns).fit(train_x, train_y)
        if not model.converged:
            raise ValueError(f"{name} did not converge; no success result written")
        models[name] = model
        predictions[name] = model.predict(valid_x)
        train_metrics[name] = metrics(model.predict(train_x), train_y)
        for nominal in sorted(set(valid_y)):
            mask = valid_y == nominal
            grouped.append(
                {
                    "model": name,
                    "nominal_length_nt": nominal,
                    **metrics(predictions[name][mask], valid_y[mask]),
                }
            )
    uncertainty = bootstrap(predictions, valid_y, args.seed, args.bootstrap_repeats)
    rng, shuffles = np.random.default_rng(args.seed + 1), []
    for repeat in range(args.shuffle_repeats):
        shuffled = input_matrix(shuffle_rates(valid, rng))
        for name in ("B_generic_reference", "C_generic_ratio"):
            prediction = models[name].predict(shuffled)
            for group in ("all", *sorted(set(valid_y))):
                mask = (
                    np.ones(len(valid_y), dtype=bool)
                    if group == "all"
                    else valid_y == group
                )
                shuffles.append(
                    {
                        "repeat": repeat,
                        "model": name,
                        "nominal_length_nt": group,
                        **metrics(prediction[mask], valid_y[mask]),
                    }
                )
    summary = {
        "schema": "generic-nonpoly-reference-fit-v1",
        "finished_utc": datetime.now(UTC).isoformat(),
        "command": sys.argv,
        "seed": args.seed,
        "shuffle_seed": args.seed + 1,
        "bootstrap_repeats": args.bootstrap_repeats,
        "shuffle_repeats": args.shuffle_repeats,
        "train_rows": len(train),
        "validation_rows": len(valid),
        "test_used": False,
        "neural_model_loaded": False,
        "gpu_used": False,
        "numpy_version": np.__version__,
        "validation_metrics": {
            name: {**metrics(values, valid_y), **uncertainty[name]}
            for name, values in predictions.items()
        },
        "train_metrics": train_metrics,
        "model_states": {name: model.state() for name, model in models.items()},
        "shuffle_strata": {
            "groups": len(strata(valid)),
            "singleton_reads": sum(len(group) == 1 for group in strata(valid)),
            "available_reads_in_permutable_groups": sum(
                len(group)
                for group in strata(valid)
                if len(group) > 1 and int(valid[group[0]]["reference_available"])
            ),
        },
        "limitations": [
            "Construct nominal weak labels, not independent per-read truth.",
            "Diagnostic validation is reused; no untouched final test claim.",
            "Cohort previously selected for known-head pairing; not all cDNA.",
            "Fixed old candidate durations isolate features, not end-to-end recall.",
            "Unaligned BAM supported; sequence/moves still contain calling errors.",
            "Models have different parameter counts; not capacity matched.",
            "Read-bootstrap excludes shared sequencing batch dependence.",
            "Shuffle is an artificial control, not a causal effect decomposition.",
            "Same seed changes resampling only; no train-seed robustness claim.",
        ],
        **provenance(),
    }
    result_dir.mkdir()
    save_table(
        result_dir / "predictions.tsv",
        [
            {
                "read_id": row["read_id"],
                "split": "validation",
                "nominal_length_nt": valid_y[index],
                **{name: values[index] for name, values in predictions.items()},
            }
            for index, row in enumerate(valid)
        ],
    )
    save_table(result_dir / "by_length.tsv", grouped)
    save_table(result_dir / "within_group_shuffle.tsv", shuffles)
    save_json(result_dir / "summary.json", summary)
    lines = [
        "# 通用非 Poly 窗口参照：小规模验证",
        "",
        "构建标称弱标签；本结果不是正式逐 read 准确率。",
        "",
        "| 对照 | 平均绝对标称偏差 nt | ±10 nt 内比例 |",
        "|---|---:|---:|",
    ]
    for name, values in summary["validation_metrics"].items():
        lines.append(
            f"| {name} | {values['mean_absolute_nominal_deviation_nt']:.3f} "
            f"| {100 * values['within_10nt_nominal_fraction']:.2f}% |"
        )
    lines.extend(
        [
            "",
            "先比较 C 与 A、D，再查看逐长度结果、覆盖率和配对打乱。",
            "改变 --seed 只改变 bootstrap/shuffle，不表示更换了 train 抽样。",
            "\n提取和缺失原因见上级 features.tsv、coverage.tsv、window_metrics.tsv。",
            "完整拟合参数、区间、限制和代码版本见 summary.json。",
        ]
    )
    (result_dir / "REPORT.md").write_text("\n".join(lines) + "\n")
    print(
        json.dumps(
            {
                "result_dir": str(result_dir),
                "validation_metrics": summary["validation_metrics"],
            }
        )
    )


if __name__ == "__main__":
    main()

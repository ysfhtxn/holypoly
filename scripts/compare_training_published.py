"""Compare saved test predictions with unchanged reference-figure cohorts.

Only existing result tables and provenance JSON are read. No signal, training
manifest, checkpoint, model, or GPU is loaded. All lengths are in nucleotides.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from holypoly.core.config import load_config
from holypoly.evaluation.fixed_len import fingerprint


def read_tsv(path: Path) -> list[dict[str, str]]:
    """Read an existing result table, preserving native values and statuses."""
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def normalize_predictions(
    path: Path, length_field: str
) -> tuple[list[dict], list[dict]]:
    """Keep all test reads while selecting finite positive lengths for boxes.

    Raw regression and status-decoded lengths are separate views. Neither
    missing values nor failed estimates are imputed as zero; zero is valid.
    """
    if length_field not in {"regression_length_nt", "decoded_length_nt"}:
        raise ValueError("unsupported length field")
    rows = read_tsv(path)
    required = {
        "read_id",
        "split",
        "nominal_length_nt",
        "label_source",
        "label_status",
        "poly_type",
        "prediction_status",
        "length_head_status",
        length_field,
    }
    if not rows or not required <= rows[0].keys():
        raise ValueError("test predictions are empty or missing required columns")
    seen = set()
    normalized, counts = [], defaultdict(Counter)
    for row in rows:
        identifier = row["read_id"]
        if not identifier or identifier in seen:
            raise ValueError("empty or duplicate prediction read_id")
        seen.add(identifier)
        if row["split"] != "test":
            raise ValueError("only test predictions are allowed")
        nominal = float(row["nominal_length_nt"])
        if not math.isfinite(nominal) or nominal < 0 or not nominal.is_integer():
            raise ValueError("expected nonnegative integer nominal length in nt")
        nominal = int(nominal)
        if (nominal and row["poly_type"] != "polyA") or (
            not nominal and row["label_status"] != "zero_nt"
        ):
            raise ValueError("expected polyA constructs and explicit zero_nt labels")
        if not row["label_source"]:
            raise ValueError("missing label_source")
        value = None
        if row["prediction_status"] != "ok":
            category = "prediction_failure"
        elif length_field == "decoded_length_nt" and (
            row["length_head_status"] == "failure"
        ):
            category = "status_failure"
        elif not row[length_field].strip():
            category = "missing_value"
        else:
            value = float(row[length_field])
            if not math.isfinite(value):
                category, value = "nonfinite_value", None
            elif value < 0:
                raise ValueError("negative predicted length")
            else:
                category = "positive_length" if value > 0 else "zero_output"
        counts[nominal][category] += 1
        normalized.append(
            {
                "read_id": identifier,
                "nominal_length_nt": nominal,
                "label_source": row["label_source"],
                "tool": "Holypoly",
                "native_status": row["prediction_status"],
                "status_category": category,
                "reported_length_nt": value,
                "positive_length_nt": value if category == "positive_length" else None,
                "length_field": length_field,
                "length_head_status": row["length_head_status"],
                "shared_status": row.get("shared_status", ""),
                "failure_reason": row.get("failure_reason", ""),
            }
        )
    coverage = [
        {
            "nominal_length_nt": nominal,
            "total_reads": sum(values.values()),
            **{
                key: values[key]
                for key in (
                    "positive_length",
                    "zero_output",
                    "prediction_failure",
                    "status_failure",
                    "missing_value",
                    "nonfinite_value",
                )
            },
        }
        for nominal, values in sorted(counts.items())
    ]
    return normalized, coverage


def read_joined_dna(path: Path) -> dict[str, dict]:
    """Reuse the reference figure's audited DNA join and native selection flags."""
    groups = {}
    seen = set()
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        required = {
            "read_id",
            "replicate",
            "nominal_length_nt",
            "read_type",
            "barcode_read_type",
            "tail_is_valid",
            "tail_length",
            "selection_status",
        }
        if not required <= set(reader.fieldnames or []):
            raise ValueError("missing joined DNA columns")
        for row in reader:
            key = row["replicate"], row["read_id"]
            if not all(key) or key in seen:
                raise ValueError("empty or duplicate joined DNA identity")
            seen.add(key)
            poly_type = row["read_type"]
            if poly_type != row["barcode_read_type"] or poly_type not in {
                "polyA",
                "polyT",
            }:
                if row["selection_status"] == "positive_length":
                    raise ValueError("accepted DNA direction conflict")
                continue
            nominal = int(row["nominal_length_nt"])
            if nominal not in {10, 30, 40, 60, 100, 150}:
                raise ValueError("unexpected DNA nominal construct")
            name = f"DNA {nominal}nt {poly_type} rep1+rep2"
            group = groups.setdefault(
                name,
                {
                    "values": [],
                    "status_counts": Counter(),
                    "molecule": "DNA",
                    "cohort": "tailfindr_DNA_LSK108_109",
                    "poly_type": poly_type,
                    "nominal_length_nt": nominal,
                    "replicate": "1+2",
                    "label_source": "decoded barcode; flipflop basecalling",
                },
            )
            status = row["selection_status"]
            group["status_counts"][status] += 1
            if status == "positive_length":
                value = float(row["tail_length"])
                if (
                    row["tail_is_valid"] != "TRUE"
                    or not math.isfinite(value)
                    or value <= 0
                ):
                    raise ValueError("invalid accepted DNA length")
                group["values"].append(value)
    if not groups:
        raise ValueError("no joined DNA groups")
    return dict(
        sorted(
            groups.items(),
            key=lambda item: (
                item[1]["nominal_length_nt"],
                item[1]["poly_type"],
            ),
        )
    )


def verify_reference_groups(records: list[dict], summary_path: Path) -> int:
    """Require every reference-tool group to retain its original statistics."""
    with summary_path.open(newline="") as stream:
        original = list(csv.DictReader(stream))

    def key(row: dict) -> tuple[str, str, str]:
        """Identify source groups without merging tool names across cohorts."""
        return row["cohort"], row["tool"], row["group"]

    expected = {key(row): row for row in original if row["tool"] != "Holypoly"}
    actual = {key(row): row for row in records if row["tool"] != "Holypoly"}
    if actual.keys() != expected.keys():
        raise ValueError("reference group identities changed")
    for identity, reference in expected.items():
        for field in (
            "reported_rows",
            "zero_rows",
            "positive_rows",
            "mean_nt",
            "q25_nt",
            "median_nt",
            "q75_nt",
        ):
            if reference[field] == "":
                continue
            if not math.isclose(
                float(actual[identity][field]),
                float(reference[field]),
                rel_tol=1e-12,
                abs_tol=1e-9,
            ):
                raise ValueError(f"reference statistic changed: {identity}, {field}")
    return len(expected)


def write_table(path: Path, rows: list[dict], *, delimiter: str = "\t") -> None:
    """Create a source or count table, refusing to overwrite an existing file."""
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter=delimiter)
        writer.writeheader()
        writer.writerows(rows)


def safe_output(run: Path, name: str, work: Path, data: Path) -> Path:
    """Require a new output under the configured work root, outside raw data."""
    project = Path(__file__).resolve().parents[1]
    output = (run / name).resolve()
    if (
        Path(name).name != name
        or name in {".", ".."}
        or not run.is_dir()
        or not output.is_relative_to(work)
        or output.is_relative_to(data)
        or output.is_relative_to(project)
    ):
        raise ValueError("output must be a new external work-root subdirectory")
    if output.exists() or (run / name).is_symlink():
        raise ValueError("comparison output already exists")
    return output


def main() -> None:
    """Render raw and status-decoded comparisons for explicitly selected runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/local.yaml"))
    parser.add_argument("--reference-comparison", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, action="append", required=True)
    parser.add_argument("--evaluation-subdir", action="append", required=True)
    parser.add_argument("--run-label", action="append", required=True)
    parser.add_argument("--output-name", required=True)
    parser.add_argument("--focus-max-nt", type=float, default=220)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    if not len(args.run_dir) == len(args.evaluation_subdir) == len(args.run_label):
        parser.error("each run needs one evaluation-subdir and run-label")
    if not math.isfinite(args.focus_max_nt) or args.focus_max_nt <= 0:
        parser.error("focus-max-nt must be finite and positive")
    config = load_config(args.config)
    if config.paths.work_root is None or config.paths.data_root is None:
        raise ValueError("configure work_root and data_root")
    work = config.paths.work_root.resolve(strict=True)
    data = config.paths.data_root.resolve(strict=True)
    reference = args.reference_comparison.resolve(strict=True)
    contract_path = reference / "figure_contract_and_qa.json"
    contract = json.loads(contract_path.read_text())
    source_inputs = contract["inputs"]

    def source_named(suffix: str) -> Path:
        """Resolve a single source recorded by the supplied reference figure."""
        matching = [item for item in source_inputs if item["path"].endswith(suffix)]
        if len(matching) != 1:
            raise ValueError(f"expected one reference source ending in {suffix}")
        return Path(matching[0]["path"]).resolve(strict=True)

    local = source_named("/per_read_comparison.tsv")
    nano = source_named("/02_Fig3c.csv")
    rna = source_named(
        "/rna-krause-rna001-standard_basecalling-tailfindr_estimates-"
        "two_replicates-with_filepaths.csv"
    )
    dna = reference / "tailfindr_dna_six_lengths/barcode_matched_lengths.tsv"
    original_summary = (
        reference / "fixed_len_with_tailfindr/group_distribution_summary.csv"
    )
    paths = [contract_path, local, nano, rna, dna, original_summary]
    runs = []
    for run_path, subdir, label in zip(
        args.run_dir, args.evaluation_subdir, args.run_label, strict=True
    ):
        run = run_path.resolve(strict=True)
        evaluation = (run / subdir).resolve(strict=True)
        if not evaluation.is_relative_to(run):
            raise ValueError("evaluation must belong to the selected run")
        output = safe_output(run, args.output_name, work, data)
        predictions = evaluation / "predictions.tsv"
        summary_path = evaluation / "summary.json"
        summary = json.loads(summary_path.read_text())
        best_path = run / "best_checkpoint.json"
        best = json.loads(best_path.read_text())
        run_summary_path = run / "run_summary.json"
        run_summary = json.loads(run_summary_path.read_text())
        if summary["split"] != "test" or summary["epoch"] != best["epoch"]:
            raise ValueError("expected test results from the validation-selected epoch")
        if Path(summary["checkpoint"]).resolve() != Path(best["checkpoint"]).resolve():
            raise ValueError("evaluation checkpoint differs from validation selection")
        training_lengths = None
        dataset_note = None
        manifest = Path(run_summary["joint_config"]["length_manifest"])
        metadata = manifest.parent.parent / "length_generalization_dataset.json"
        if metadata.is_file():
            dataset_note = json.loads(metadata.read_text())
            training_lengths = tuple(
                sorted(
                    int(n)
                    for n in dataset_note["counts_by_split_and_nominal_length"]["train"]
                )
            )
            paths.append(metadata)
        views = {}
        for field in ("regression_length_nt", "decoded_length_nt"):
            normalized, coverage = normalize_predictions(predictions, field)
            if len(normalized) != summary["selected_reads"]:
                raise ValueError("prediction count differs from evaluation summary")
            views[field] = normalized, coverage
        runs.append(
            {
                "run": run,
                "evaluation": evaluation,
                "output": output,
                "label": label,
                "summary": summary,
                "best": best,
                "views": views,
                "training_lengths": training_lengths,
                "dataset_note": dataset_note,
            }
        )
        paths.extend([predictions, summary_path, best_path, run_summary_path])
    paths = list(dict.fromkeys(paths))
    for path in paths:
        if (
            not path.is_file()
            or not path.resolve().is_relative_to(work)
            or path.resolve().is_relative_to(data)
        ):
            raise ValueError(
                "all selected results must exist inside external work_root"
            )
    plan = {
        "input_bytes": sum(path.stat().st_size for path in paths),
        "outputs": [str(run["output"]) for run in runs],
        "views": ["raw_regression", "status_decoded"],
        "gpu_or_raw_signal_used": False,
        "apply": args.apply,
    }
    print(json.dumps(plan, indent=2), flush=True)
    if not args.apply:
        return
    cache = work / "cache" / "matplotlib"
    if cache.resolve().is_relative_to(data):
        raise ValueError("matplotlib cache must be outside data_root")
    os.environ["MPLCONFIGDIR"] = str(cache)
    cache.mkdir(parents=True, exist_ok=True)
    import matplotlib.pyplot as plt
    from plot_nano3p_context import plot_context
    from refresh_tool_comparison import read_tailfindr

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    started = datetime.now(UTC).isoformat()
    print("Verifying selected result-table fingerprints...", flush=True)
    fingerprints = [fingerprint(path) for path in paths]
    recorded_hashes = {item["path"]: item["sha256"] for item in source_inputs}
    for item in fingerprints:
        if item["path"] in recorded_hashes and (
            item["sha256"] != recorded_hashes[item["path"]]
        ):
            raise ValueError("reference source differs from its recorded SHA256")
    initial_stats = {
        path: (path.stat().st_size, path.stat().st_mtime_ns) for path in paths
    }
    print(
        "Reading reference RNA results once and reusing audited DNA groups...",
        flush=True,
    )
    tail = {
        name: {**group, "display_label": f"RNA\n{name}"}
        for name, group in read_tailfindr(rna).items()
    } | read_joined_dna(dna)
    dorado = [row for row in read_tsv(local) if row["tool"] == "Dorado"]
    git_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip()
    for run in runs:
        output = run["output"]
        output.mkdir()
        own_ids = {row["read_id"] for row in run["views"]["regression_length_nt"][0]}
        overlap = len(own_ids & {row["read_id"] for row in dorado})
        verified_views = {}
        for field, (rows, coverage) in run["views"].items():
            target = (
                output if field == "regression_length_nt" else output / "status_decoded"
            )
            if target != output:
                target.mkdir()
            print(f"Plotting {run['label']}: {field}", flush=True)
            combined = rows + [
                {key: row.get(key, "") for key in rows[0]} for row in dorado
            ]
            local_table = target / "local_plot_inputs.tsv"
            write_table(local_table, combined)
            write_table(target / "holypoly_output_counts.tsv", coverage)
            semantics = (
                "Holypoly: raw regression_length_nt "
                "(same field as training length metrics)."
                if field == "regression_length_nt"
                else "Holypoly: decoded_length_nt "
                "(zero_nt -> 0; length-head failure -> missing)."
            )
            group_counts = {row["total_reads"] for row in coverage}
            group_size_note = (
                f", {next(iter(group_counts)):,} per construct"
                if len(group_counts) == 1
                else ""
            )
            training_note = (
                "Holypoly training lengths: "
                + ", ".join(str(n) for n in run["training_lengths"])
                + " nt; shaded 60/150 nt groups were unseen in training/validation."
                if run["training_lengths"] is not None
                else "All Holypoly points are held-out test reads "
                "at the validation-selected epoch."
            )
            notes = (
                f"Holypoly: {len(rows):,} test reads{group_size_note}; "
                f"epoch {run['summary']['epoch']}. {semantics}",
                "Dorado retains the original figure's holdout, "
                "not a matched test cohort. "
                "Nano3P-seq and tailfindr are independent published datasets.",
                "Numeric nt spacing retained; source/type offsets -2/-1/0/+1/+2 nt. "
                "Boxes: positive outputs, median/IQR; whiskers: 1.5 IQR; "
                "circles: mean; dots: all outliers.",
                "DNA: barcode nominal constructs, "
                "replicates pooled within length/type. "
                "RNA: replicate mixtures, no read-to-construct assignments.",
                training_note,
                "Nominal labels are weak supervision, not per-read truth. "
                "Zeros/failures are counted separately; "
                "no cross-dataset accuracy ranking.",
            )
            records = plot_context(
                local_table,
                nano,
                target,
                combined=True,
                focus_max_nt=args.focus_max_nt,
                tailfindr_groups=tail,
                local_tools=("Holypoly", "Dorado"),
                run_label=f"{run['label']} (epoch {run['summary']['epoch']})",
                comparison_notes=notes,
                training_lengths_nt=run["training_lengths"],
                output_stem="holypoly_vs_reference_tools",
            )
            verified = verify_reference_groups(records, original_summary)
            verified_views[field] = {
                "reference_groups_verified_unchanged": verified,
                "counts": coverage,
            }
        audit = {
            "started_utc": started,
            "finished_utc": datetime.now(UTC).isoformat(),
            "claim": "Saved Holypoly test-length distributions alongside unchanged "
            "independent reference-tool cohorts; descriptive comparison only.",
            "archetype": "quantitative grid",
            "backend": "python",
            "exports": "PNG (300 dpi), PDF, SVG; full range and 0-220 nt focus",
            "source_inputs": fingerprints,
            "plot_script": fingerprint(Path(__file__).resolve()),
            "context_script": fingerprint(
                Path(__file__).with_name("plot_nano3p_context.py")
            ),
            "git_commit": git_commit,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "command": sys.argv,
            "selected_evaluation": str(run["evaluation"]),
            "selected_epoch": run["summary"]["epoch"],
            "checkpoint_selection": run["best"]["selection_rule"],
            "label_sources": run["summary"]["label_sources"],
            "reference_dorado_read_overlap": overlap,
            "reference_dorado_is_matched": False,
            "training_lengths_nt": run["training_lengths"],
            "length_generalization_metadata": run["dataset_note"],
            "views": verified_views,
            "input_sources_unchanged": all(
                (path.stat().st_size, path.stat().st_mtime_ns) == initial_stats[path]
                for path in paths
            ),
            "no_gpu_model_checkpoint_manifest_or_raw_signal_loaded": True,
            "random_sampling": False,
            "full_positive_values_used": True,
            "visual_qa": "pending",
        }
        if not audit["input_sources_unchanged"]:
            raise ValueError("an input changed while plotting")
        (output / "comparison_provenance.json").write_text(
            json.dumps(audit, indent=2, ensure_ascii=False) + "\n"
        )
        (output / "README.md").write_text(
            f"# {run['label']} 与原图工具数据比较\n\n"
            "主图：`holypoly_vs_reference_tools_focus_0_220nt.png`；"
            "完整范围：`holypoly_vs_reference_tools.png`，均有 PDF/SVG。\n\n"
            "主图使用正的原始回归长度，与训练评估长度指标的字段一致。"
            "`status_decoded/` 提供状态判定后的长度，便于与原图正输出口径核对；"
            "原始回归与状态判定结果不可混用。\n\n"
            f"Holypoly 共 {len(own_ids):,} 条 test read，逐组数量见计数表；"
            f"validation 选定 epoch {run['summary']['epoch']}。"
            "0 nt 为合法负标签，零值和失败保留在计数表中。\n\n"
            "Dorado、Nano3P-seq、tailfindr 的原图分组、正值数量、均值和四分位数"
            f"均逐项核对不变；Dorado 与本次测试重合 {overlap} 条 read，"
            "保留其完整原队列，不作为配对比较。"
            "DNA A/T 分开；RNA 保留重复混合组，不从预测长度反推构建标签。\n\n"
            + (
                "60 nt 为未见长度插值，150 nt 为外推；"
                "训练/validation 仅含 0、20、40、80、100 nt。\n\n"
                if run["training_lengths"] is not None
                else ""
            )
            + "各来源和状态计数见 `comparison_provenance.json`、"
            "`holypoly_output_counts.tsv` 与 `group_distribution_summary.csv`。"
            "不同数据集仅作分布背景，标称弱标签不等于逐 read 真值，"
            "不能据此进行正式准确率排名。"
            "未读取信号、模型、checkpoint 或训练 manifest。\n"
        )
        print(f"Completed: {output}", flush=True)


if __name__ == "__main__":
    main()

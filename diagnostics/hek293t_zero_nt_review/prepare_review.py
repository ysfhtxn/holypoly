"""Prepare a targeted review list from predictions; no BAM/POD5/model access."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

QUOTAS = {
    "exact_zero": 6,
    "near_zero_status_zero_nt": 34,
    "near_zero_status_poly_present": 40,
    "one_to_five_nt": 20,
}


def stratum(row: dict[str, str]) -> str | None:
    """Separate regression values from status; neither becomes a truth label."""
    if row["status"] != "candidate_predicted" or row["poly_type"] != "polyA":
        return None
    value = float(row["predicted_length_nt"])
    if not math.isfinite(value) or value < 0:
        raise ValueError("invalid successful prediction")
    if value == 0:
        return "exact_zero"
    if value < 1 and row["model_status"] in ("zero_nt", "poly_present"):
        return f"near_zero_status_{row['model_status']}"
    if 1 <= value < 5:
        return "one_to_five_nt"
    return None


def prepare(source: Path, output: Path, seed: int) -> dict[str, object]:
    """Write a new local review directory, retaining immutable source fields."""
    source, output = source.resolve(strict=True), output.resolve()
    allowed = Path(__file__).resolve().parent / "outputs"
    if (
        not output.is_relative_to(allowed)
        or output == allowed
        or output.exists()
        or output.is_symlink()
        or source.is_relative_to(output)
    ):
        raise ValueError("choose a new child of this diagnostic's outputs directory")
    path = source / "prediction/predictions.tsv"
    source_summary = source / "prediction/summary.json"
    before = path.stat()
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fields, rows = reader.fieldnames, list(reader)
    if not fields or any(None in row or None in row.values() for row in rows):
        raise ValueError("malformed predictions table")
    if len({row["read_id"] for row in rows}) != len(rows):
        raise ValueError("duplicate prediction read IDs")
    pools: dict[str, list[dict[str, str]]] = {name: [] for name in QUOTAS}
    for row in rows:
        name = stratum(row)
        if name is not None:
            pools[name].append(row)
    selected = []
    rng = random.Random(seed)
    for name, count in QUOTAS.items():
        if len(pools[name]) < count:
            raise ValueError(f"insufficient {name} reads; selection not written")
        chosen = rng.sample(sorted(pools[name], key=lambda row: row["read_id"]), count)
        selected.extend(
            {**row, "review_stratum": name, "review_outcome": "not_reviewed"}
            for row in sorted(chosen, key=lambda row: row["read_id"])
        )
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("source predictions changed during selection")
    summary: dict[str, object] = {
        "created_utc": datetime.now(UTC).isoformat(),
        "source_results": str(source),
        "source_predictions_bytes": before.st_size,
        "source_predictions_sha256": digest,
        "seed": seed,
        "source_rows": len(rows),
        "source_status_counts": dict(Counter(row["status"] for row in rows)),
        "eligible_by_stratum": {name: len(pool) for name, pool in pools.items()},
        "selected_by_stratum": QUOTAS,
        "selected_reads": len(selected),
        "reviewed_reads": 0,
        "bam_scanned": False,
        "pod5_signals_read": 0,
        "gpu_used": False,
        "limitations": (
            "Targeted stratified review, not representative prevalence. "
            "No confirmed negative labels."
        ),
    }
    for name in (
        "selection",
        "metadata",
        "reports",
        "bam_audit",
        "signal_audit",
        "figures",
        "logs",
        "cache",
    ):
        (output / name).mkdir(parents=True, exist_ok=False)
    with (output / "selection/selected_reads.tsv").open("x", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[*fields, "review_stratum", "review_outcome"],
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(selected)
    (output / "selection/read_ids.txt").write_text(
        "".join(f"{row['read_id']}\n" for row in selected)
    )
    (output / "metadata/selection_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    inputs = json.loads(source_summary.read_text())
    (output / "metadata/source_run_summary.json").write_text(
        json.dumps(inputs, indent=2) + "\n"
    )
    (output / "reports/STATUS.md").write_text(
        "# 抽查进度\n\n"
        "已整理100条分层抽查清单，尚未进行序列、move边界或信号核查。\n\n"
        "所有入选read均为not_reviewed，未确认任何训练用0 nt负例。\n"
        "严格为零6条、近零且状态zero_nt 34条、近零且状态poly_present 40条、"
        "1–5 nt 20条。各组抽样比例不同，不能直接估计总体误判率。\n\n"
        "未扫描BAM/POD5、未读取信号、未加载模型、未使用GPU。\n"
        "后续序列/moves核查与信号抽查结果均继续写入本运行目录。\n"
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-results", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260923)
    args = parser.parse_args()
    print(
        json.dumps(prepare(args.source_results, args.output_dir, args.seed), indent=2)
    )

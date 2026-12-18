"""Audit saved paired checkpoints and report nominal validation agreement only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from run_experiment import digest, table, write_json


def checkpoint_audit(root: Path, plan: dict) -> dict:
    """Verify architecture, frozen CRF/encoder tensors and paired initialization."""
    source = torch.load(
        plan["source_checkpoint"], map_location="cpu", mmap=True, weights_only=False
    )
    state = source["model_state_dict"]
    result = {}
    allowed = (
        "multitask.basecaller.encoder.transformer_encoder.17.",
        "multitask.location_head.",
        "multitask.length_head.",
    )
    for name in ("baseline", "pseudo"):
        payload = torch.load(
            root / name / "heads.epoch_0001.pt",
            map_location="cpu",
            mmap=True,
            weights_only=False,
        )
        saved = payload["model_state_dict"]
        if (
            saved.keys() != state.keys()
            or payload["head_config"] != source["head_config"]
        ):
            raise ValueError("network architecture changed")
        changed = []
        for key in state:
            if state[key].shape != saved[key].shape:
                raise ValueError("tensor shape changed")
            if not torch.equal(state[key], saved[key]):
                if not key.startswith(allowed):
                    raise ValueError(f"unexpected frozen tensor change: {key}")
                changed.append(key)
        if not any("transformer_encoder.17." in key for key in changed):
            raise ValueError("last encoder layer did not update")
        if not any("length_regressor" in key for key in changed):
            raise ValueError("length regressor did not update")
        result[name] = {
            "architecture_unchanged": True,
            "frozen_tensors_unchanged": True,
            "changed_tensor_count": len(changed),
            "changed_keys": changed,
        }
    return result


def report(root: Path) -> None:
    """Create one final report without rerunning, selecting or tuning any model."""
    plan = json.loads((root / "plan.json").read_text())
    comparison = json.loads((root / "comparison.json").read_text())
    for path, expected in plan["input_fingerprints"].items():
        if digest(Path(path)) != expected:
            raise ValueError("experiment input changed")
    if digest(Path(plan["source_checkpoint"])) != plan["source_checkpoint_sha256"]:
        raise ValueError("historical source checkpoint changed")
    initial = json.loads((root / "initial_validation_metrics.json").read_text())
    arms = {name: comparison[name]["validation"] for name in ("baseline", "pseudo")}
    predictions = {
        name: table(root / name / "validation_predictions.tsv") for name in arms
    }
    baseline_ids = [r["read_id"] for r in predictions["baseline"]]
    if baseline_ids != [r["read_id"] for r in predictions["pseudo"]]:
        raise ValueError("validation IDs/order differ")
    train_ids = {
        r["read_id"]
        for r in table(root / "original_manifest.tsv")
        if r["split"] == "train"
    }
    pseudo_ids = {r["read_id"] for r in table(root / "pseudo_candidates.tsv")}
    if (train_ids | pseudo_ids) & set(baseline_ids):
        raise ValueError("validation leakage")
    audit = checkpoint_audit(root, plan)
    write_json(
        root / "final_integrity_audit.json",
        {
            "validation_reads": len(baseline_ids),
            "validation_train_overlap": 0,
            "paired_order_identical": comparison["paired_orders_identical"],
            "source_checkpoint_unchanged": True,
            "input_fingerprints_unchanged": True,
            "checkpoint_audit": audit,
        },
    )
    rows = [
        "# HEK293T低权重伪标签：一轮配对对照",
        "",
        "仅报告构建弱标签一致性。没有逐read真值，不使用test调参。",
        "",
        "| Validation指标 | 起始checkpoint | 仅原数据 | 原数据+伪标签 |",
        "| --- | ---: | ---: | ---: |",
    ]
    all_metrics = [initial, arms["baseline"], arms["pseudo"]]
    groups = [m["by_nominal_length_nt"] for m in all_metrics]
    for length, label in (("0", "0组zero_nt召回"), ("20", "20 nt组误判zero_nt")):
        values = [
            f"{g[length]['shared_zero_nt_count']}/{g[length]['n']}"
            f" ({100 * g[length]['shared_zero_nt_fraction']:.1f}%)"
            for g in groups
        ]
        rows.append(f"| {label} | " + " | ".join(values) + " |")
    values = [f"{100 * g['20']['regression_lt5_fraction']:.1f}%" for g in groups]
    rows.append("| 20 nt组回归长度低于5 nt | " + " | ".join(values) + " |")
    for length in ("100", "150"):
        values = [f"{g[length]['nominal_bias_nt']:+.2f} nt" for g in groups]
        rows.append(
            f"| {length} nt组平均偏差（预测−标称） | " + " | ".join(values) + " |"
        )
        values = [
            f"{100 * g[length]['under_nominal_by_gt10_fraction']:.1f}%" for g in groups
        ]
        rows.append(f"| {length} nt组低于标称超过10 nt | " + " | ".join(values) + " |")
    values = [f"{m['nominal_mean_absolute_deviation_nt']:.2f} nt" for m in all_metrics]
    rows.append("| 全体平均绝对标称偏差 | " + " | ".join(values) + " |")
    values = [str(m["failed"]) for m in all_metrics]
    rows.append("| 预测失败数 | " + " | ".join(values) + " |")
    before, after = groups[1], groups[2]
    zero_delta = (
        after["0"]["shared_zero_nt_fraction"] - before["0"]["shared_zero_nt_fraction"]
    )
    twenty_delta = (
        after["20"]["shared_zero_nt_fraction"] - before["20"]["shared_zero_nt_fraction"]
    )
    rows += [
        "",
        f"伪标签相对仅原数据：0组召回变化{100 * zero_delta:+.1f}个百分点，"
        f"20 nt误判零率变化{100 * twenty_delta:+.1f}个百分点。",
    ]
    for length in ("100", "150"):
        delta = after[length]["nominal_bias_nt"] - before[length]["nominal_bias_nt"]
        rows.append(
            f"{length} nt组平均预测变化{delta:+.2f} nt；"
            "需同时看偏差方向与低估比例，不能仅凭整体绝对偏差判断改善。"
        )
    rows += [
        "",
        "固定方案与完整性：",
        "",
        f"- 原训练1400条（7组各200），伪标签{plan['pseudo_train']}条，"
        "validation3500条；两组各1轮、1400次更新。",
        "- 种子20260923；同一epoch 5 checkpoint、相同原训练/序列顺序及新optimizer；"
        "伪标签每条一次，每条权重0.1。",
        "- 单GPU；训练batch=1、验证batch=8；length/status/basecalling系数1/1/0.1。",
        "- basecalling使用相同原参考head数据；未为HEK293T制造参考序列标签。",
        "- 未改网络结构、原CRF参数、冻结encoder参数或正式标签；未读取test信号。",
        "- 完整审计见final_integrity_audit.json；逐read预测及逐步loss均已保存。",
        "",
        "证据限制：",
        "",
        "此前100条复核未确认任何可靠负例。本轮200条仅按模型预测选入，"
        "label_source=model_pseudo_label；实验目标zero_nt/0不等于真实尾长或尾身份。",
        "当前缺少可靠1–4 nt对照，不能据此宣称验证了5 nt分界。"
        "仅一次种子、一次短训练，不能宣称正式准确率或泛化改善。",
        "建议保留为诊断性对照，先取得独立短尾/无尾对照，再决定是否扩大伪标签训练。",
    ]
    with (root / "REPORT.md").open("x") as handle:
        handle.write("\n".join(rows) + "\n")
    print("\n".join(rows[:18]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report(args.output_dir.resolve(strict=True))

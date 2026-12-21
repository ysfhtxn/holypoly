"""Compare the two short controls using the original validation definitions."""

import pandas as pd
from calibration import branch_metrics
from cohort import NT, check, read_json, sha, table
from measures import save_table
from run import write_json

from holypoly.training.v5b_sampling import fingerprint


def summary(rows, mode):
    """Report agreement against construct labels, without forcing any length to zero."""
    ref = rows[NT]
    zero = ref.eq(0)
    valid = rows.shared_status.ne("failure")
    diff = (rows.saved_nt - ref).abs().where(valid)
    positive = diff[~zero]
    return dict(
        model=rows.model.iloc[0],
        pooling=mode,
        n=len(rows),
        failure=int((~valid).sum()),
        within_10_pct=float(100 * diff.le(10).mean()),
        mean_abs_nt=float(diff.mean()),
        positive_within_10_pct=float(100 * positive.le(10).groupby(ref).mean().mean()),
        positive_mean_abs_nt=float(positive.groupby(ref).mean().mean()),
        zero_over_10=int((zero & diff.gt(10)).sum()),
        positive_low=int((~zero & valid & rows.saved_nt.le(10)).sum()),
        status_errors=int(rows.shared_status.ne(rows.label_status).sum()),
        gelu_zero=int(rows.gelu_zero.sum()),
        bias_only=int(rows.bias_only.sum()),
    )


def advice(replay, baseline, control, candidate, experiment=None):
    """Explain a conservative follow-up recommendation without launching training."""
    reasons = []
    if not replay:
        reasons.append(
            "至少一个模型的回放未通过原始复现检查，请先查看 exceptions.tsv。"
        )
    if candidate["failure"] > 0:
        reasons.append("均值组仍有失败状态。")
    if candidate["bias_only"] >= control["bias_only"]:
        reasons.append("均值组只输出末层偏置的读段数没有减少。")
    if candidate["status_errors"] >= control["status_errors"]:
        reasons.append("均值组的共享状态错分数没有减少。")
    if candidate["within_10_pct"] < control["within_10_pct"] or (
        candidate["mean_abs_nt"] > control["mean_abs_nt"]
    ):
        reasons.append("均值组全体 ±10 nt 一致率或平均绝对差较求和组退步。")
    if candidate["positive_within_10_pct"] < control["positive_within_10_pct"] or (
        candidate["zero_over_10"] > control["zero_over_10"]
    ):
        reasons.append("均值组的正长度一致率或标称零长度超限数较求和组退步。")
    if candidate["within_10_pct"] < baseline["within_10_pct"]:
        reasons.append("均值组全体 ±10 nt 一致率仍低于配对实验起点。")
    if candidate["edit_pct"] > control["edit_pct"]:
        reasons.append("均值组参考 head 子集编辑率较高，需要扩大复核。")
    if reasons:
        return "建议暂缓续训到第 8 轮，先复核以下差异。", reasons
    if experiment == "p2":
        return "第 6 轮配对结果支持进一步复核。", [
            "先检查中间轨迹及分支校准，再决定是否延长到第 8 轮。"
        ]
    return (
        "短对照支持继续做配对实验，建议先验证第 6 轮稳定性，再决定是否延长到第 8 轮。",
        ["偏置输出和状态错分均减少，所检查的长度与参考序列指标没有退步。"],
    )


def report(out):
    """Verify receipts, paired IDs and summaries before publishing the P4 report."""
    plan = read_json(out / "plan.json")
    prep = read_json(out / "prepare.json")
    probe = read_json(out / "probe.json")
    train = read_json(out / "train.json")
    check(
        all(x["status"] == "complete" for x in (prep, probe, train))
        and prep["plan_sha256"] == sha(out / "plan.json")
        and train["matched_rng"],
        "inconsistent receipts",
    )
    records = []
    epoch = plan.get("start_epoch", 5)
    baseline = f"C_e{epoch}"
    branches, bins = [], []
    all_policies = []
    truth = None
    message = ["# V5-B 状态池化诊断", "", "## 回放复现", ""]
    for tag in plan["models"] + ["control_sum", "control_mean"]:
        folder = out / tag
        branch = tag.startswith("control_")
        mode = tag.split("_")[-1] if branch else "sum"
        stats = train["arms"][mode] if branch else probe["models"][tag]
        for name, digest in stats["sha256"].items():
            check(sha(folder / name) == digest, f"changed {tag}/{name}")
        rows = table(folder / "reads.tsv")
        check(
            fingerprint(rows.index) == plan["order_sha256"]
            and rows.label_source.eq(plan["label_source"]).all()
            and rows.split.eq("validation").all(),
            "validation membership mismatch",
        )
        if truth is None:
            truth = rows[NT]
        check(truth.equals(rows[NT]), "different nominal labels")
        record = summary(rows, mode)
        if plan.get("experiment"):
            scores, hist = branch_metrics(rows, mode)
            branches.extend(scores)
            bins.extend(hist)
        if branch:
            check(
                stats["frozen_verified"]
                and stats["global_step"]
                == probe["models"][baseline]["global_step"] + plan["steps"],
                "invalid paired control",
            )
            record["edit_pct"] = 100 * stats["sequence"]["reference_edit_rate"]
            gradients = pd.read_csv(folder / "gradients.tsv", sep="\t")
            check(len(gradients) == plan["steps"], "missing gradient records")
            if plan.get("experiment"):
                check(
                    gradients.n.sum() == plan["streams"]["length_train"]["n"]
                    and stats["status_pooling"] == mode
                    and train["checkpoint_sha256"] == plan["checkpoint_sha256"],
                    "training input mismatch",
                )
                if plan["experiment"] == "p2":
                    required = {f"step_{i:04d}.pt" for i in plan["save_steps"]}
                    required.add("epoch_0006.pt")
                    check(required <= stats["sha256"].keys(), "missing P2 checkpoints")
            record["active_gradient_steps"] = int(gradients.grad_norm.gt(0).sum())
        else:
            audit = stats["audit"]
            message.append(
                f"- {tag} 最大偏差 {audit['max_delta_nt']:.6f} nt，"
                f"超差 {audit['above_atol']} 条，分组变化 {audit['group_changed']} 条，"
                f"状态变化 {audit['status_changed']} 条。"
            )
            if tag == baseline:
                record["edit_pct"] = (
                    100 * train["reference_before"]["reference_edit_rate"]
                )
        records.append(record)
        all_policies.append(pd.read_csv(folder / "thresholds.tsv", sep="\t"))
    decision, reasons = advice(
        probe["strict_pass"],
        records[0],
        records[-2],
        records[-1],
        plan.get("experiment"),
    )
    message.extend(
        [
            "",
            "## 第 8 轮建议",
            "",
            decision,
            "",
            *["- " + s for s in reasons],
            "",
            f"本次从 C 第 {epoch} 轮各续训 {plan['steps']} 步，未启动第 8 轮。",
            "建议基于单种子的配对实验，使用保守的逐项比较，没有显著性检验。",
            "",
            "## 原始回归与共享状态",
            "",
            "|模型|±10 nt %|平均绝对差 nt|正长度 ±10 nt %|0 nt 超限|状态错分|"
            "GELU 全零|仅偏置|参考编辑率 %|",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in records:
        edit = f"{row['edit_pct']:.3f}" if "edit_pct" in row else "—"
        message.append(
            f"|{row['model']}|{row['within_10_pct']:.3f}|"
            f"{row['mean_abs_nt']:.3f}|{row['positive_within_10_pct']:.3f}|"
            f"{row['zero_over_10']}|{row['status_errors']}|{row['gelu_zero']}|"
            f"{row['bias_only']}|{edit}|"
        )
    message.extend(
        [
            "",
            "正长度按标称长度等权，全体按读段等权。0 nt 超限指原始回归超过 10 nt。",
            "仅衡量与构建弱标签的一致性。当前结果不能证明逐条真实准确率。",
            f"编辑率采用 {plan['streams']['sequence_validation']['n']} 条参考 head。",
            "thresholds.tsv 为诊断模拟，actual_forward 标注实际使用的池化方式。",
            "若复现有偏差，回放表沿用归档长度，概率取自本次前向，须结合异常表解读。",
        ]
    )
    dest = out / "report"
    dest.mkdir()
    if branches:
        save_table(pd.DataFrame(branches), dest / "branches.tsv")
        save_table(pd.DataFrame(bins), dest / "calibration.tsv")
        message.append("三路状态比较见 branches.tsv，判零概率分箱见 calibration.tsv。")
    save_table(pd.DataFrame(records), dest / "summary.tsv")
    save_table(pd.concat(all_policies, ignore_index=True), dest / "thresholds.tsv")
    (dest / "REPORT.md").write_text("\n".join(message) + "\n")
    write_json(
        out / "complete.json",
        dict(
            status="complete",
            strict_replay=probe["strict_pass"],
            decision=decision,
            reasons=reasons,
            sha256={p.name: sha(p) for p in dest.iterdir()},
        ),
    )
    print(decision, dest / "REPORT.md")

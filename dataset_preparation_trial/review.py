"""Local, self-contained review pages; automatic risk flags are not human verdicts."""

from __future__ import annotations

import html
import json
from pathlib import Path


def waveform_svg(view: dict, row: dict) -> str:
    """Render pA envelopes and provisional candidate limits in absolute raw samples."""
    coordinates = view["sample"]
    if not coordinates:
        return "<p>No signal</p>"
    low, high = min(view["min_pa"]), max(view["max_pa"])
    span = max(high - low, 1.0)
    left, right = min(coordinates), max(coordinates)

    def x(value):
        return 55 + (value - left) * 900 / max(1.0, right - left)

    def y(value):
        return 145 - (value - low) * 115 / span

    points = " ".join(
        f"{x(s):.2f},{y(v):.2f}"
        for s, v in zip(coordinates, view["median_pa"], strict=True)
    )
    envelope = " ".join(
        f"{x(s):.2f},{y(v):.2f}"
        for s, v in zip(coordinates, view["min_pa"], strict=True)
    )
    envelope += " " + " ".join(
        f"{x(s):.2f},{y(v):.2f}"
        for s, v in reversed(list(zip(coordinates, view["max_pa"], strict=True)))
    )
    marks = ""
    for key in ("candidate_start_sample", "candidate_end_sample"):
        value = row.get(key)
        if value is not None and left <= value <= right:
            marks += (
                f'<line x1="{x(value)}" x2="{x(value)}" y1="25" y2="150" stroke="red"/>'
            )
    return (
        '<svg viewBox="0 0 1000 180" role="img" '
        'aria-label="Current pA versus absolute sample">'
        f'<polygon points="{envelope}" fill="#dce8ef"/>'
        f'<polyline points="{points}" fill="none" stroke="#164f75"/>{marks}'
        f'<text x="3" y="30">{high:.1f}</text><text x="3" y="148">{low:.1f}</text>'
        f'<text x="55" y="172">{left:.0f} sample</text>'
        f'<text x="850" y="172">{right:.0f} sample</text></svg>'
    )


def render_gallery(output: Path, evidence: list[dict]) -> None:
    """Show all sampled reads, including failures; leave review verdicts unfilled."""
    waves = {
        r["audit_key"]: r for r in json.loads((output / "waveforms.json").read_text())
    }
    content = [
        '<!doctype html><meta charset="utf-8"><title>信号审阅</title>',
        (
            "<style>body{max-width:1200px;margin:24px auto"
            ";font:16px sans-serif}article{border-top:1px "
            "solid #aaa;padding:16px}svg{width:100%}pre{wh"
            "ite-space:pre-wrap}</style>"
        ),
        "<h1>分层信号审阅：自动风险标记，尚未人工确认</h1>",
        (
            "<p>红线仅为候选边界；不是已验证 Poly 端点。信号压缩为 min/max/media"
            "n 包络，不能证明单 sample 无尖峰。低方差不作为删除依据。</p>"
        ),
        (
            "<p>请在 review_template.tsv 填写可信／存疑／无法判断，以及接头、截"
            "断和边界观察；当前流程不自动将审阅意见改成真值。</p>"
        ),
    ]
    for row in evidence:
        key = row["audit_key"]
        title = (
            f"{key} | {row['source']} | {row['nominal_length_nt']} nt | "
            f"{row['orientation']} | {row['pool']}"
        )
        content.append("<article><h2>" + html.escape(title) + "</h2>")
        if key in waves:
            for view in ("full", "boundary", "candidate"):
                content.append(
                    "<b>" + view + "</b>" + waveform_svg(waves[key][view], row)
                )
        content.append(
            "<details><summary>证据与风险</summary><pre>"
            + html.escape(json.dumps(row, ensure_ascii=False, indent=2))
            + "</pre></details></article>"
        )
    with (output / "review.html").open("x") as stream:
        stream.write("\n".join(content))


def render_report(output: Path, summary: dict, coverage: list[dict]) -> None:
    """Explain output views without equating an automated pass with high SNR."""
    lines = [
        "# 本次数据集制作结果",
        "",
        (
            "完成了全量元数据建表、有限信号审计和兼容 manifest 导出；"
            "尚未完成科学有效性认证。"
        ),
        "",
        (
            f"- 弱标签主池：{summary['main_weak_reads']} reads；"
            f"分层均衡视图：{summary['balanced_length_reads']}。"
        ),
        f"- 与主池配套的独立 head 序列窗口：{summary['paired_sequence_reads']} reads。",
        f"- 各池：{summary['pools']}。",
        "- 所有标称长度都是构建级弱标签；没有独立逐 read 真值。",
        "- 主池表示通过当前自动筛选，不表示人工判定“可信”、完整 Poly 或高信噪比。",
        (
            "- test 只建立注册表，未读取其原始信号。训练/验证继承"
            "一致历史 split，历史冲突"
            "隔离。"
        ),
        "",
        "## 入口",
        "",
        ("- `length_manifest.tsv`：排除 head 的原始候选、右侧 padding、未监督位置。"),
        (
            "- `sequence_manifest.tsv`：独立 head 内部序列窗口，与长度输"
            "入不重叠，记录源 manifest SHA256。"
        ),
        (
            "- `challenge.tsv` / `long_candidate.tsv` / `t"
            "echnical_failure.tsv`：保留风险、超长和失败，不悄悄删除或截断。"
        ),
        ("- `split_registry.tsv` / `catalog.sqlite`：完整元数据与未审计状态。"),
        ("- `review.html` / `review_template.tsv`：逐 read 包络与待填写审阅表。"),
        (
            "- `duration_probe.json`：train 拟合、validation 比"
            "较时长基线，仅报告与标称值偏差。"
        ),
        (
            "- `coverage.tsv`：按来源、长度、方向及 split 统计缺额；全层均衡可能"
            "因缺组而为空。"
        ),
        "",
        "## 尚待解决",
        "",
        (
            "7 种 head 与 7 个标称长度一一对应，head/构建身份与长度混杂。排除 head"
            " 可降低直接泄漏，但不能排除接头、来源、电流尺度和切割边界携带的信息。"
            "150 nt 参考末"
            "端与其余构建不同；未假定它是接头，也未自动修补。"
        ),
        "",
        (
            "每层约 20 条信号抽样中先保留 train/validation 各 10 条，再执行 "
            "anchor 和信号 QC；失败保留、不补样。因此此小试不能代表"
            "完整原始数据的通过率。元数"
            "据未被抽中的 read 一律 not_audited，不能进入已审计训练池。"
        ),
        "",
        (
            "正式扩大前：人工确认候选边界与构建结构；单独处理超长和截断；获得独立长度证据；按独立测序批"
            "次验证。当前没有自动启动训练。"
        ),
        "",
        "## 覆盖",
        "",
        "|来源|长度 nt|方向|split|主池|均衡视图|",
        "|---|---:|---|---|---:|---:|",
    ]
    for row in coverage:
        lines.append(
            "|"
            + "|".join(
                str(row[k])
                for k in (
                    "source",
                    "nominal_length_nt",
                    "orientation",
                    "split",
                    "main_weak_reads",
                    "balanced_reads",
                )
            )
            + "|"
        )
    with (output / "REPORT.md").open("x") as stream:
        stream.write("\n".join(lines) + "\n")

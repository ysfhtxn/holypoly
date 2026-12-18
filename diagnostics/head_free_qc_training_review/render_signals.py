"""Render recorded display envelopes in the parent plotting environment."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import matplotlib
import numpy as np
from audit import ROOT, number, table, unique

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402


def make_figure(display: dict, row: dict):
    """Plot full calibrated signal and head-free input with 30-ms left/right context."""
    fs = display["sample_rate_hz"]
    start, end, boundary = (
        int(row[k])
        for k in ("chunk_start_sample", "chunk_end_sample", "head_boundary_sample")
    )
    ps, pe = (
        int(row[k])
        for k in (
            "platform_qc_candidate_start_sample",
            "platform_qc_candidate_end_sample",
        )
    )
    fig, axes = plt.subplots(2, 1, figsize=(13, 6), layout="constrained")
    for axis, key in zip(axes, ("full", "context"), strict=True):
        envelope = display[key]
        times = np.asarray(envelope["sample"]) / fs
        axis.vlines(
            times,
            envelope["min_pa"],
            envelope["max_pa"],
            color="0.4",
            alpha=0.7,
            linewidth=0.5,
            label="Raw current min/max display envelope",
        )
        axis.plot(times, envelope["median_pa"], color="0.25", linewidth=0.5)
        axis.axvspan(
            start / fs,
            end / fs,
            color="C0",
            alpha=0.12,
            label="Full head-free training input",
        )
        axis.axvspan(
            ps / fs,
            pe / fs,
            color="C2",
            alpha=0.25,
            label="Stored QC platform (not verified Poly)",
        )
        axis.axvline(
            boundary / fs,
            color="C3",
            linestyle="--",
            linewidth=1,
            label="Provisional head boundary",
        )
        axis.set_xlim(times[0], times[-1])
        axis.set_ylabel("Current (pA)")
        axis.set_xlabel("Acquisition time (s)")
    axes[0].legend(fontsize=8, loc="upper left")
    raw, decoded = (
        number(row.get("regression_length_nt")),
        number(row.get("decoded_length_nt")),
    )
    prediction = (
        (
            f"raw={raw:.2f}, decoded={decoded:.2f} nt; "
            f"length-status={row['length_head_status']}, shared={row['shared_status']}"
        )
        if raw is not None and decoded is not None
        else "No saved prediction (validation; no inference run)"
    )
    fig.suptitle(
        f"{row['audit_id']} | {row['split']} | "
        f"nominal {float(row['nominal_length_nt']):g} nt (weak label)\n"
        f"{row['selection']}\n{prediction}",
        fontsize=10,
    )
    return fig


def main() -> None:
    """Render saved envelopes only; do not re-read POD5 or load a model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if not output.is_relative_to(ROOT / "outputs"):
        raise ValueError("unsafe diagnostic output directory")
    signal_dir = output / "signals"
    selected = unique(table(output / "metadata/signal_selection.tsv"))
    results = table(signal_dir / "measurements.tsv")
    profiles = json.loads((signal_dir / "profiles.json").read_text())
    if (signal_dir / "index.html").exists():
        raise FileExistsError("signal gallery already exists")
    with PdfPages(signal_dir / "signal_review.pdf") as pdf:
        for display in sorted(profiles, key=lambda r: r["audit_id"]):
            row = selected[display["read_id"]]
            fig = make_figure(display, row)
            fig.savefig(signal_dir / f"{row['audit_id']}.png", dpi=140)
            pdf.savefig(fig)
            plt.close(fig)
    lines = [
        '<!doctype html><meta charset="utf-8"><title>Bounded signal audit</title>',
        "<style>body{font:16px sans-serif;max-width:1250px;margin:auto}"
        "img{width:100%}</style>",
        "<h1>Signal audit / 信号抽查</h1>",
        "<p>构建标称弱标签；平台仅为 QC 证据。"
        "测试错误案例为定向抽样，不能估计总体发生率。</p>",
        "<p>蓝色：完整 head 外训练输入；绿色：已有 QC 平台；"
        "红线：暂定 head 边界。时间为原始采集顺序。</p>",
        "<p>灰色为分箱 min/max 原始电流显示包络，细线为分箱中位数；"
        "统计使用未降采样原信号。</p>",
    ]
    for result in results:
        row = selected[result["read_id"]]
        label = (
            f"{row['audit_id']} | {row['split']} | "
            f"{row['nominal_length_nt']} nt | {row['selection']}"
        )
        lines.append(
            f"<h2>{html.escape(label)}</h2><p>{html.escape(row['read_id'])}</p>"
        )
        if result["status"] == "ok":
            lines.append(f'<img loading="lazy" src="{row["audit_id"]}.png">')
        else:
            lines.append(f"<p>{html.escape(result['failure_reason'])}</p>")
    (signal_dir / "index.html").write_text("\n".join(lines))
    print(json.dumps({"rendered_signals": len(profiles)}))


if __name__ == "__main__":
    main()

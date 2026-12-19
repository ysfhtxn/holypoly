"""Read-only planning or explicit validation-only replay of V5-B gates."""

import argparse
import io
import json
import os
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from cohort import ARCHIVE, HERE, LABEL, PROJECT, check, prepare, sha
from measures import PREDICTION_ATOL_NT, measure, outputs, reference_frames

from holypoly.core.config import ConfigError

DIRECTORIES = (
    "01_frames",
    "02_saturation",
    "03_decomposition",
    "04_read_comparison",
    "05_status_conflict",
    "06_quality_association",
    "07_report",
)


def options():
    """Default to a read-only plan, with separate small and complete cohorts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/local.yaml"))
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--prefix", default="v5b-pilot")
    parser.add_argument("--seed", type=int, default=20260923)
    parser.add_argument(
        "--name", help="new directory name inside results/v5b_gate_diagnostic"
    )
    parser.add_argument("--threshold-nt", type=float, default=10.0)
    parser.add_argument(
        "--edge",
        type=float,
        default=0.01,
        help="gate tail width and rate delta tolerance",
    )
    scale = parser.add_mutually_exclusive_group()
    scale.add_argument(
        "--smoke",
        action="store_true",
        help="selected cases and matched controls (default)",
    )
    scale.add_argument(
        "--full", action="store_true", help="all valid validation reads and epochs"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run", action="store_true", help="plan without writes or GPU (default)"
    )
    mode.add_argument(
        "--run", action="store_true", help="write a new validation run on one GPU"
    )
    args = parser.parse_args()
    check(
        np.isfinite(args.threshold_nt)
        and args.threshold_nt > 0
        and 0 < args.edge < 0.5,
        "invalid diagnostic thresholds",
    )
    if args.name is None:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        args.name = f"{'full' if args.full else 'smoke'}-{args.seed}-{stamp}"
    return args


def configure(out):
    """Create an exclusive destination and keep library caches inside it."""
    out.mkdir(parents=True, exist_ok=False)
    for name in DIRECTORIES:
        (out / name).mkdir()
    for key in (
        "MPLCONFIGDIR",
        "XDG_CACHE_HOME",
        "TORCH_HOME",
        "TRITON_CACHE_DIR",
        "TORCHINDUCTOR_CACHE_DIR",
        "CUDA_CACHE_PATH",
        "NUMBA_CACHE_DIR",
        "TORCH_EXTENSIONS_DIR",
        "TMPDIR",
    ):
        cache = out / "cache" / key.lower()
        cache.mkdir(parents=True)
        os.environ[key] = str(cache)
    os.environ["MPLBACKEND"] = "Agg"


def write_json(path, body):
    """Refuse to replace a prior run or write nonfinite JSON."""
    with path.open("x") as stream:
        json.dump(
            body, stream, indent=2, allow_nan=False, default=str, ensure_ascii=False
        )


def render(out, examples, df, review, meta):
    """Stream calibrated pA review windows to the plotting process, never a raw file."""
    norm = meta["standardisation"]
    traces = {}
    for uid in review.index:
        ex = examples[df.index.get_loc(uid)]
        check(ex.record.read_id == uid, "signal order mismatch")
        signal = ex.signal[: ex.record.chunk_length_samples].numpy()
        traces[uid] = signal * norm["stdev"] + norm["mean"]
    buffer = io.BytesIO()
    np.savez(buffer, **traces)
    subprocess.run(
        [str(PROJECT / ".venv/bin/python"), "-B", str(HERE / "plot.py")],
        input=buffer.getvalue(),
        cwd=out,
        check=True,
    )


def report(out, plan, frames, paired):
    """Summarize only measured quantities, keeping selected cases separate."""
    title = "完整验证集" if plan["mode"] == "full" else "定向小样本"
    lines = [
        f"# V5-B 门控诊断 · {title}",
        "",
        f"本次共 {plan['selected']} 条验证读段。标称长度为构建级弱标签。",
        "小样本按异常与对照定向选取，各类占比不能外推。"
        "E15 来自逐帧归档，缺少分支 logits。",
        "",
        "| 模型 | 0 nt 平均 gate | 正长度平均 gate |"
        " 0 nt 超限数 | 正长度低值数 | 分支状态不一致数 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, df in frames.items():
        zero = df.nominal_length_nt.eq(0)
        different = int(df.heads_disagree.sum()) if name != "E15" else "NA"
        lines.append(
            f"| {name} | {df.gate_mean[zero].mean():.4f} | "
            f"{df.gate_mean[~zero].mean():.4f} | {sum(zero & ~df.low_length)} | "
            f"{sum(~zero & df.low_length)} | {different} |"
        )
    lines.extend(
        [
            "",
            f"低值指原始回归 ≤ {plan['threshold_nt']:g} nt，超限指超过该阈值。",
            "",
            "## 同一读段的变化",
            "",
        ]
    )
    for key, label in [
        ("zero_improved", "0 nt 从超限降至低值"),
        ("positive_drop", "正长度从超限降至低值"),
    ]:
        subset = paired.loc[paired[key]]
        if len(subset):
            lines.append(
                f"- {label}共 {len(subset)} 条。"
                f"平均 gate 变化为 {subset.C3_minus_C2_gate_mean.mean():+.4f}，"
                f"其中 {sum(subset.C3_minus_C2_gate_mean <= -0.5)} 条下降至少 0.5。"
            )
    lines.extend(
        [
            "",
            "[汇总图](summary.pdf) · [逐条对照图册](../04_read_comparison/reads.pdf)"
            " · [页码与配对](../04_read_comparison/pages.tsv)",
            "",
            "报告只描述验证样本，不推断逐条真实长度或因果关系。",
        ]
    )
    (out / "07_report/REPORT.md").write_text("\n".join(lines) + "\n")


def main():
    """Verify archives before opening outputs. Mark complete only after all checks."""
    args = options()
    started = datetime.now(UTC).isoformat()
    df, review, masks, index, meta, summaries, raw, checkpoints, plan = prepare(args)
    out = Path(plan["output"])
    check(
        (PROJECT / ".venv/bin/python").is_file(), "missing parent Python for plotting"
    )
    reference = reference_frames(
        args.archive / "frames.npz", index, df, meta["scalars"]["alpha"]
    )
    old = measure(
        df,
        "E15",
        reference,
        meta["head"],
        meta["scalars"]["alpha"],
        args.threshold_nt,
        args.edge,
    )
    plan.update(
        started=started,
        seed=args.seed,
        threshold_nt=args.threshold_nt,
        prediction_atol_nt=PREDICTION_ATOL_NT,
        edge=args.edge,
        archive=str(args.archive),
        config=str(args.config),
        label_source=LABEL,
        coordinates="raw samples, 0-based half-open",
        stride=meta["head"]["poly_stride"],
        max_E15_error_nt=float(old.replay_error_nt.abs().max()),
        run=args.run,
    )
    print(json.dumps({k: v for k, v in plan.items() if k != "input_sha256"}, indent=2))
    if not args.run:
        print("Dry run complete. No checkpoint, POD5, GPU or output opened.")
        return
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    check(re.fullmatch("[0-9]+", device), "set GPU_ID to one physical GPU")
    configure(out)
    plan.update(
        command=sys.argv,
        physical_gpu=device,
        python=sys.version,
        numpy=np.__version__,
        pandas=pd.__version__,
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        bonito=subprocess.check_output(
            ["git", "-C", "src/bonito", "rev-parse", "HEAD"], text=True
        ).strip(),
        code_sha256={p.name: sha(p) for p in [*HERE.glob("*.py"), HERE / "run.sh"]},
        E15=dict(
            scalars=meta["scalars"],
            git=meta["git"],
            loss=meta["loss"],
            checkpoint_sha256=meta["sha256"]["checkpoint"],
        ),
        model_config=meta["head"],
        model_source=meta["files"]["model_config"],
        manifest=meta["files"]["length_manifest"],
        manifest_schema=meta["manifest_schema"],
        source_sha256=meta["sha256"],
    )
    write_json(out / "plan.json", plan)
    try:
        from frames import replay

        store = out / "01_frames"
        examples, details = replay(
            df, meta, summaries, raw, checkpoints, store, args.threshold_nt
        )
        np.savez_compressed(store / "E15.npz", **reference)
        frames = {}
        for tag, info in details["models"].items():
            with np.load(store / f"{tag}.npz", allow_pickle=False) as arrays:
                frames[tag] = measure(
                    df,
                    tag,
                    arrays,
                    meta["head"],
                    info["alpha"],
                    args.threshold_nt,
                    args.edge,
                )
        frames["E15"] = old
        paired = outputs(out, df, masks, review, frames)
        print("Rendering plots", len(review))
        render(out, examples, df, review, meta)
        report(out, plan, frames, paired)
        errors = {k: float(v.replay_error_nt.abs().max()) for k, v in frames.items()}
        files = [
            p for name in DIRECTORIES for p in (out / name).iterdir() if p.is_file()
        ]
        check(all(p.stat().st_size for p in files), "empty diagnostic artifact")
        write_json(
            out / "complete.json",
            dict(
                status="complete",
                **details,
                max_replay_error_nt=errors,
                finished=datetime.now(UTC).isoformat(),
                sha256={
                    str(p.relative_to(out)): sha(p) for p in [out / "plan.json", *files]
                },
            ),
        )
        print("Completed", out / "07_report/REPORT.md")
    except Exception as error:
        write_json(
            out / "failure.json", dict(status="failure", failure_reason=str(error))
        )
        raise


if __name__ == "__main__":
    try:
        main()
    except ConfigError as exc:
        raise SystemExit(f"配置错误 — {exc}") from None

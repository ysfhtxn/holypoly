"""P0 timing, P1 Rate phase and P2 Gate duration diagnostics for V5-B."""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from cohort import (
    FILE,
    LABEL,
    NT,
    PROJECT,
    check,
    local_roots,
    read_json,
    relocated,
    sha,
    table,
)
from effects import (
    BOTH,
    RAW,
    SHRUNK,
    ZERO,
    gate_comparison,
    rate_comparison,
    timing_comparison,
)
from interventions import INSERTIONS, select_panel
from measures import save_table
from mechanism import utc, verify
from mechanism_inputs import NAME, TAG
from run import write_json

from holypoly.training.v5b_sampling import fingerprint

HERE = Path(__file__).resolve().parent
STAGES = ("p0", "p1", "p2")


def arguments():
    """Use a new run name and require explicit opt-in for interventions."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", choices=(*STAGES, "all"))
    parser.add_argument("--config", type=Path, default=Path("configs/local.yaml"))
    parser.add_argument(
        "--source", required=True, help="completed v5b_length_mechanism full run"
    )
    parser.add_argument("--name", required=True)
    parser.add_argument("--seed", type=int, default=20260923)
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument(
        "--probe", action="store_true", help="also run frozen P1/P2 GPU probes"
    )
    parser.add_argument("--per-group", type=int, default=32)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--run", action="store_true")
    modes.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    check(args.seed >= 0 and args.draws > 0 and args.per_group > 0, "invalid settings")
    check(not (args.probe and args.stage == "p0"), "P0 is CPU-only, omit --probe")
    return args


def archive(src):
    """Require a full verified validation replay, aligned IDs and the selected model."""
    receipt = read_json(src / "complete.json")
    check(
        {
            "plan.json",
            "08_summary/read_decomposition.tsv",
            "00_replay/frames.npz",
            "07_read_atlas/pages.tsv",
        }
        <= receipt["sha256"].keys(),
        "missing replay hashes",
    )
    verify(src, receipt)
    plan = read_json(src / "plan.json")
    df = table(src / "08_summary/read_decomposition.tsv").copy()
    head = plan["model_config"]
    check(
        plan["mode"] == "full"
        and not plan["test_evaluated"]
        and plan["model"] == TAG
        and df.model.eq(TAG).all()
        and plan["global_step"] == 19548
        and plan["label_source"] == LABEL
        and plan["schedule"]["streams"]["length_validation"]
        == {"n": len(df), "order": fingerprint(df.index)}
        and head["length_head_type"] == "gated_rate_integral"
        and not head["use_exit_bias"]
        and head["poly_stride"] == 6
        and plan["coordinates"] == "raw sample [start,end)"
        and np.allclose(df.alpha, receipt["alpha"])
        and receipt["b_exit"] == 0
        and df.status_failure.equals(df.shared_status.eq("failure"))
        and df[FILE].notna().all()
        and df[NT].ge(0).all()
        and df.s_used.gt(0).all(),
        "wrong checkpoint, cohort, or head",
    )
    with np.load(src / "00_replay/frames.npz", allow_pickle=False) as f:
        gate, rate, ix = f["gate"].astype(float), f["rate"].astype(float), f["offsets"]
    frames = {
        uid: (gate[i:j], rate[i:j])
        for uid, i, j in zip(df.index, ix[:-1], ix[1:], strict=True)
    }
    return df, frames, plan


def probe_paths(plan, paths, work):
    """Relocate trusted archive paths without changing their checksums."""
    old = Path(plan["output"]).parents[2]
    files = dict(plan["files"])
    for key in ("length_manifest", "model_config", "bonito_weights"):
        files[key] = str(relocated(files[key], old, work))
    ckpt = relocated(plan["checkpoint"], old, work)
    raw = paths.resolve_pod5_root() or Path(plan["raw_root"]).resolve(strict=True)
    check(raw.is_dir() and not work.is_relative_to(raw), "invalid POD5 root")
    return dict(plan, files=files, checkpoint=str(ckpt), raw_root=str(raw))


def prepare(args):
    """Check roots, source and intervention sample sizes without opening any POD5."""
    paths, work, data = local_roots(args.config)
    check(NAME.fullmatch(args.source) and NAME.fullmatch(args.name), "unsafe run name")
    results = work / paths.results_dir
    src = results / "v5b_length_mechanism" / args.source
    out = results / "v5b_length_followup" / args.name
    excluded = [PROJECT, data, work / "metadata", work / "inputs", work / "models"]
    if paths.pod5_root:
        excluded.append(paths.pod5_root.resolve())
    for path in (src, out):
        check(
            path == path.resolve()
            and path.is_relative_to(work)
            and not any(path.is_relative_to(root) for root in excluded),
            f"unsafe path {path}",
        )
    check(
        not out.exists() and not out.is_symlink(), f"choose a new --name, {out} exists"
    )
    df, frames, plan = archive(src)
    check(not out.is_relative_to(Path(plan["raw_root"]).resolve()), "unsafe raw root")
    panel = None
    if args.probe:
        plan = probe_paths(plan, paths, work)
        panel = select_panel(df, plan, args.seed, args.per_group)
        print("Probe panel", panel.panel.value_counts().to_dict())
        print(
            f"{len(panel)} validation reads,"
            f" {4 * panel.raw_signal_length.sum() / 2**20:.2f} MiB pA,"
            f" {plan['model_mib']} MiB model, GPU {os.getenv('CUDA_VISIBLE_DEVICES')}"
        )
    print("Model", plan["model"], "stage", args.stage, "output", out)
    return src, out, df, frames, plan, panel


def report(outputs, n, probe):
    """Render a compact summary with clear denominators and limits."""
    lines = [
        "# V5-B 长度机制复核",
        "",
        f"检查点 `{TAG}`，{n} 条验证 read，未评估 test。"
        "所有容差指标比较构建标称弱标签。",
        "",
    ]
    for key, tables in outputs.items():
        if key == "p0":
            lines.extend(
                [
                    "## P0 计时收缩及共享状态置零",
                    "",
                    "|分组|方案|数量|±10 nt|平均绝对差 nt|相对原始新增|损失|",
                    "|---|---|---:|---:|---:|---:|---:|",
                ]
            )
            for r in tables["comparison"].itertuples():
                if (
                    r.stratum == "all"
                    and r.group in ("all", "positive", "long", "0", "150")
                    and r.variant in (RAW, SHRUNK, ZERO, BOTH)
                ):
                    lines.append(
                        f"|{r.group}|{r.variant}|{r.n}|{r.within_10_pct:.2f}%|"
                        f"{r.mean_abs_nt:.2f}|{r.gained}|{r.lost}|"
                    )
            lines.extend(
                [
                    "",
                    "配对变化及分层重采样区间见 p0/paired.tsv。"
                    "区间仅反映已观察文件内的抽样波动。",
                    "",
                ]
            )
        elif key == "p1":
            lines.extend(["## P1 Rate 帧相位和边缘贡献", ""])
            for r in tables["phase"].itertuples():
                if r.group == "long":
                    lines.append(
                        f"- 两端各去掉 {r.margin} 帧后，中段 {r.pairs} 对相邻活跃帧"
                        f"中有 {r.flips_pct:.2f}% 跨过 α。两端合计平均修正"
                        f" {r.mean_left_nt + r.mean_right_nt:.3f} nt，"
                        f"中段 {r.mean_middle_nt:.3f} nt。"
                    )
            lines.extend(
                ["", "固定补偿 4 nt 仅作事后对照，详见 p1/comparison.tsv。", ""]
            )
        else:
            lines.extend(["## P2 有效帧数与候选持续时间", ""])
            for r in tables["slopes"].itertuples():
                if r.group == "150" and r.stratum == "all":
                    lines.append(
                        f"- 150 nt 组以 {r.knot} 帧分段，两侧斜率为 "
                        f"{r.slope_left:.3f} 和 {r.slope_right:.3f}，"
                        f"分母分别为 {r.n_left} 和 {r.n_right} 条。"
                    )
            lines.extend(
                [
                    "",
                    "斜率为候选每增加一帧时 Gate 总和的组间变化，"
                    "无法由此证明真实长尾的计数上限。",
                    "",
                ]
            )
        if probe and "probe_summary" in tables:
            if key == "p1":
                lines.extend(
                    [
                        "|组|操作|条数|相邻帧交替|相对原相位翻转|平均绝对长度变化 nt|",
                        "|---|---|---:|---:|---:|---:|",
                    ]
                )
                for r in tables["probe_summary"].itertuples():
                    lines.append(
                        f"|{r.panel}|{r.arm}|{r.n}|{r.flips_pct:.2f}%|"
                        f"{r.switched_pct:.2f}%|{r.mean_abs_delta_nt:.2f}|"
                    )
            if key == "p2":
                lines.extend(
                    [
                        "|组|新增帧|条数|平均响应|中位响应|平均长度变化 nt|",
                        "|---|---:|---:|---:|---:|---:|",
                    ]
                )
                for r in tables["probe_summary"].itertuples():
                    lines.append(
                        f"|{r.panel}|{r.added_frames}|{r.n}|{r.response:.3f}|"
                        f"{r.median_response:.3f}|{r.delta_nt:.2f}|"
                    )
                lines.extend(["", "响应为 Gate 总和的净增量除以新增帧数。"])
            lines.append("")
            lines.append(
                f"单卡干预结果见 [{key}/probe_summary.tsv]({key}/probe_summary.tsv)。"
            )
            lines.append("")
    if probe:
        lines.extend(
            [
                "",
                "特征和信号干预只测模型响应。改动后的输入没有真实长度，"
                "不用于计算准确率或推断真实超长 Poly 的表现。",
            ]
        )
    else:
        lines.append("本次仅离线复核。奇偶相关性和时长分层不能建立因果关系。")
    return "\n".join(lines) + "\n"


def offline(stages, df, frames, plan, args):
    """Reuse the same validation reads for the selected CPU analyses."""
    results = {}
    if "p0" in stages:
        results["p0"] = timing_comparison(df, plan, args.seed, args.draws)
    if "p1" in stages:
        results["p1"] = rate_comparison(df, frames, plan)
    if "p2" in stages:
        results["p2"] = gate_comparison(df, frames, plan)
    return results


def main():
    """Publish checksummed stages into a fresh external directory only on --run."""
    args = arguments()
    src, out, df, frames, plan, panel = prepare(args)
    if not args.run:
        print("Dry run complete. No weights, signals or GPU loaded. No output written.")
        return
    stages = STAGES if args.stage == "all" else (args.stage,)
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if args.probe:
        check(re.fullmatch("[0-9]+", gpu), "set GPU_ID to one physical device")
    record = dict(
        started=utc(),
        source=str(src),
        output=str(out),
        source_sha256=sha(src / "complete.json"),
        stages=stages,
        model=TAG,
        selected=len(df),
        test_evaluated=False,
        command=sys.argv,
        options=vars(args),
        python=sys.version,
        numpy=np.__version__,
        pandas=pd.__version__,
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        bonito=subprocess.check_output(
            ["git", "-C", "src/bonito", "rev-parse", "HEAD"], text=True
        ).strip(),
        code={p.name: sha(p) for p in [*HERE.glob("*.py"), HERE / "run.sh"]},
        input_plan=plan,
        physical_gpu=gpu if args.probe else None,
    )
    out.mkdir(parents=True)
    try:
        if args.probe:
            for key in (
                "TMPDIR",
                "TORCH_HOME",
                "XDG_CACHE_HOME",
                "CUDA_CACHE_PATH",
                "TRITON_CACHE_DIR",
                "TORCHINDUCTOR_CACHE_DIR",
                "TORCH_EXTENSIONS_DIR",
                "NUMBA_CACHE_DIR",
            ):
                path = out / "cache" / key
                path.mkdir(parents=True)
                os.environ[key] = str(path)
            record.update(panel_order=fingerprint(panel.index), insertions=INSERTIONS)
        write_json(out / "plan.json", record)
        files = [out / "plan.json"]
        results = offline(stages, df, frames, plan, args)

        def save(stage, tables):
            """Check nonempty outputs and retain all selected read IDs."""
            for name, frame in tables.items():
                check(not frame.empty, f"empty {stage}/{name}")
                if name == "reads":
                    check(set(frame.read_id) == set(df.index), "missing validation ID")
                if name == "probe":
                    check(
                        set(frame.read_id) == set(panel.index),
                        "missing intervention ID",
                    )
                path = out / stage / f"{name}.tsv"
                save_table(frame, path)
                files.append(path)

        for stage, tables in results.items():
            (out / stage).mkdir()
            save(stage, tables)
            print(stage, "offline complete")
        device = {}
        if args.probe:
            from interventions import run_probes

            save(
                "",
                {
                    "panel": panel[
                        [NT, FILE, "panel", "cut_frame", "valid_frames"]
                    ].reset_index()
                },
            )
            probes, device = run_probes(panel, frames, plan, stages, out)
            check(probes.keys() == set(stages) - {"p0"}, "missing probe stage")
            for stage, tables in probes.items():
                save(stage, tables)
                results[stage].update(tables)
        dest = out / "REPORT.md"
        dest.write_text(report(results, len(df), args.probe))
        files.append(dest)
        write_json(
            out / "complete.json",
            dict(
                status="complete",
                finished=utc(),
                selected=len(df),
                probe_reads=len(panel) if args.probe else 0,
                test_evaluated=False,
                stages=stages,
                **device,
                sha256={str(p.relative_to(out)): sha(p) for p in files},
            ),
        )
        print("Completed", dest)
    except BaseException as error:
        write_json(
            out / "failure.json",
            dict(status="failure", finished=utc(), reason=str(error)),
        )
        raise


if __name__ == "__main__":
    main()

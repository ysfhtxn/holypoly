"""Six independent Gate plateau diagnostics on linked validation archives."""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from audit import ALL, archived_inputs, check_window, intact, setup
from cohort import LABEL, NT, PROJECT, check, local_roots, read_json, sha, table
from curves import SPEED_EDGES, TIME_EDGES, bands, curves
from encoder_trace import PREFIX
from main import parent
from mechanism import utc
from mechanism_inputs import NAME
from physics import cache_size
from plateau_replay import GPU, run_batches
from probe import checked
from run import write_json

from holypoly.training.v5b_sampling import fingerprint

HERE = Path(__file__).resolve().parent
GROUPS = dict(all=ALL, cpu=("p0", "p5"), gpu=GPU)


def options():
    """Require an explicit run, a safe new name and an aligned step."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", choices=(*GROUPS, *ALL))
    parser.add_argument("--source", required=True)
    parser.add_argument("--name", required=True)
    local = Path("configs/local.yaml")
    parser.add_argument(
        "--config",
        type=Path,
        default=local if local.is_file() else Path("configs/default.yaml"),
    )
    parser.add_argument(
        "--bonito-model", type=Path, default=os.getenv("HOLYPOLY_BONITO_MODEL")
    )
    parser.add_argument("--step-samples", type=int, default=48)
    parser.add_argument("--smoke", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if not (
        NAME.fullmatch(args.name)
        and NAME.fullmatch(args.source)
        and args.step_samples > 0
        and PREFIX % args.step_samples == 0
    ):
        parser.error("use safe names and a positive step dividing 384")
    return args, GROUPS.get(args.stage, (args.stage,))


def initializer(plan, work, override):
    """Relocate archived Bonito files by work-root suffix, never by guessing a model."""
    previous = Path(plan["output"]).parents[2]
    files = {}
    for key in ("model_config", "bonito_weights"):
        old = Path(plan["files"][key])
        path = override / old.name if override else work / old.relative_to(previous)
        check(path.is_file(), f"missing {key}: {path}, pass --bonito-model")
        files[key] = path.resolve(strict=True)
    check(
        files["model_config"] == files["bonito_weights"].parent / "config.toml",
        "training initializer split across directories",
    )
    return files


def cohorts(source, done, old, full, plan, stages, smoke):
    """Keep the exact original batches, paired IDs and left-shift controls."""
    panel = pd.read_csv(
        checked(source, "p3_reads.tsv", done),
        sep="\t",
        dtype={"read_id": str},
        float_precision="round_trip",
    )
    panel = panel[panel.condition.eq(f"earlier_{PREFIX}")].set_index("read_id")
    group = table(checked(source, "p0_reads.tsv", done))
    batch = plan["batch"]
    check(
        panel.index.is_unique
        and fingerprint(panel.index) == old["panel_order"]
        and panel.index.equals(intact(full, panel.index, batch).index)
        and fingerprint(group.index) == old["comparison_order"]
        and group[NT].equals(full.loc[group.index, NT])
        and panel[NT].equals(full.loc[panel.index, NT])
        and np.allclose(
            panel.original_nt, full.loc[panel.index, "prediction_nt"], atol=0.01, rtol=0
        ),
        "panel, pairs or validation order changed",
    )
    group = group[group.pair.notna()]
    counts = group.groupby(["pair", NT]).size().unstack(fill_value=0)
    check(
        set(counts) == {100, 150} and counts.eq(1).all().all(), "broken boundary pairs"
    )
    group = full.loc[group.index].assign(pair=group.pair.astype(int))
    if smoke:
        panel = panel[panel[NT].eq(150)].iloc[:batch]
        group = group[group.pair.le(8)]
        check(
            len(panel) == batch
            and panel.index.equals(intact(full, panel.index, batch).index),
            "smoke requires a full 150 nt batch",
        )
    if not set(stages).intersection(("p2", "p3", "p4")):
        panel = panel.iloc[:0]
    if "p5" not in stages:
        group = group.iloc[:0]
    long = full[(full[NT] > 0) & (full.duration_ms > 300)]
    if smoke:
        long = (
            long[long.index.isin(group.index.union(panel.index))]
            if len(panel)
            else long.iloc[:batch]
        )
    target = long.index if set(stages).intersection(("p1", "p3")) else full.index[:0]
    return group, panel, target


def prepare(args, stages):
    """Preflight the full chain using archive tables and file metadata only."""
    paths, work, data = local_roots(args.config)
    results = work / paths.results_dir
    out = results / HERE.name / args.name
    source, done = parent(results, "v5b_boundary_audit", args.source)
    old = read_json(checked(source, "plan.json", done))
    plan = old["input_plan"]
    excluded = [
        data,
        PROJECT,
        work / "inputs",
        work / "models",
        work / "metadata",
        Path(plan["raw_root"]).resolve(),
    ]
    if paths.pod5_root:
        excluded.append(paths.pod5_root.resolve())
    check(
        out.resolve() == out
        and out.is_relative_to(work)
        and not any(out.is_relative_to(root) for root in excluded),
        "unsafe output",
    )
    check(not out.exists() and not out.is_symlink(), f"use a new name, {out} exists")
    check(
        not done["smoke"]
        and not old["smoke"]
        and not old["test_evaluated"]
        and not plan["test_evaluated"]
        and set(done["stages"]) == set(ALL)
        and old["prefix_samples"] == PREFIX
        and plan["coordinates"] == "raw sample [start,end)"
        and plan["model_config"]["length_head_type"] == "gated_rate_integral"
        and not plan["model_config"]["use_exit_bias"],
        "use a complete boundary audit",
    )
    prior, receipt = parent(
        results, "v5b_speed_validation", old["source"], old["source_sha256"]
    )
    speed = read_json(checked(prior, "plan.json", receipt))
    observed = table(checked(prior, "p0_reads.tsv", receipt))
    check(
        not receipt["smoke"]
        and speed["input_plan"] == plan
        and speed["original_sha256"] == old["original_sha256"]
        and fingerprint(observed.index) == plan["order"]
        and observed.label_source.eq(LABEL).all(),
        "different original model or validation cohort",
    )
    src, rc, ref, full = archived_inputs(results, speed, observed, plan)
    stride = plan["model_config"]["poly_stride"]
    check(
        np.array_equal(
            (full.chunk_end_sample - full.chunk_start_sample + stride - 1) // stride,
            full.valid_frames,
        ),
        "wrong frame alignment",
    )
    full = full.assign(
        duration_band=bands(full.duration_ms, TIME_EDGES),
        speed_band=bands(full.s_local, SPEED_EDGES),
    )
    group, panel, target = cohorts(source, done, old, full, plan, stages, args.smoke)
    curve = full.groupby(NT).head(8) if args.smoke else full
    if len(panel):
        check_window(full.loc[panel.index], plan, stages)
        if "p4" in stages:
            check(
                args.step_samples % (2 * stride) == 0,
                "step must align with pre-upsampling frames",
            )
    gpu = bool(set(stages).intersection(GPU))
    frozen = None
    files = {}
    if gpu or "p5" in stages:
        ids = target.union(panel.index).union(group.index)
        rows = intact(full, ids, plan["batch"]) if gpu else full.loc[group.index]
        entries = read_json(checked(src, "signals.json", rc))["entries"]
        print(
            "Cache MiB",
            cache_size(src, entries),
            "selected rows including batch context",
            len(rows),
        )
        frozen = src, rc, entries, ref, rows
    if gpu:
        path = src / "training/original/final.pt"
        check(
            path.is_file() and path.resolve() == path,
            "missing or unsafe trained checkpoint",
        )
        print("Tuned MiB", round(path.stat().st_size / 2**20, 1))
    if "p3" in stages:
        files = initializer(plan, work, args.bonito_model)
        print(
            "Pretrained MiB", round(files["bonito_weights"].stat().st_size / 2**20, 1)
        )
    print(
        "Stages",
        stages,
        "P0",
        len(curve) if "p0" in stages else 0,
        "long",
        len(target),
        "panel",
        len(panel),
        "pairs",
        len(group) // 2,
        "prefix steps",
        PREFIX // args.step_samples if "p4" in stages else 0,
    )
    print("Output", out)
    return out, source, old, curve, group, panel, target, frozen, files


def execute(args, stages, inputs):
    """Publish only in an exclusive work directory with receipts and stage checksums."""
    out, source, old, curve, group, panel, target, frozen, files = inputs
    plan = old["input_plan"]
    gpu = bool(set(stages).intersection(GPU))
    physical = os.getenv("CUDA_VISIBLE_DEVICES", "")
    check(
        not gpu or re.fullmatch("[0-9]+", physical),
        "export GPU_ID as one physical GPU index",
    )
    out.mkdir(parents=True)
    try:
        record = dict(
            started=utc(),
            source=source,
            source_sha256=sha(source / "complete.json"),
            stages=stages,
            smoke=args.smoke,
            test_evaluated=False,
            input_plan=plan,
            options=vars(args),
            config_sha256=sha(args.config),
            command=sys.argv,
            original_sha256=old["original_sha256"],
            initializer=files,
            prefix_samples=PREFIX,
            duration_edges_ms=TIME_EDGES[:-1],
            speed_edges=SPEED_EDGES[:-1],
            panel_order=fingerprint(panel.index),
            target_order=fingerprint(target),
            pair_order=fingerprint(group.index),
            replay_order=fingerprint(frozen[-1].index) if frozen else None,
            python=sys.version,
            pandas=pd.__version__,
            numpy=np.__version__,
            git=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            bonito=subprocess.check_output(
                ["git", "-C", "src/bonito", "rev-parse", "HEAD"], text=True
            ).strip(),
            code={p.name: sha(p) for p in [*HERE.glob("*.py"), HERE / "run.sh"]},
        )
        device = setup(out, plan, record, physical) if gpu else None
        write_json(out / "plan.json", record)
        if "p0" in stages:
            curves(curve, plan, out)
        if frozen:
            run_batches(
                frozen,
                group,
                target,
                panel,
                plan,
                stages,
                args.step_samples,
                files,
                out,
                device,
            )
        peak = None
        if gpu:
            import torch

            peak = torch.cuda.max_memory_allocated() / 2**20
        hashes = {p.name: sha(p) for p in out.iterdir() if p.is_file()}
        check(
            all(stage + "_summary.tsv" in hashes for stage in stages),
            "incomplete summaries",
        )
        write_json(
            out / "complete.json",
            dict(
                status="complete",
                stages=stages,
                smoke=args.smoke,
                test_evaluated=False,
                finished=utc(),
                peak_gpu_mib=peak,
                sha256=hashes,
            ),
        )
        print("Completed", out)
    except BaseException as exc:
        write_json(
            out / "failure.json",
            dict(status="failure", finished=utc(), reason=str(exc)),
        )
        raise


if __name__ == "__main__":
    args, stages = options()
    prepared = prepare(args, stages)
    if args.run:
        execute(args, stages, prepared)
    else:
        print("Preflight only. No signal, weights, manifests, GPU or output.")

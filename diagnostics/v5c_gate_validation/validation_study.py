"""Stage VIII. Validate early zero calls and probe the frozen length mechanism."""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from archives import PRIORITIES, read_long
from audit import setup
from cohort import (
    CLASSES,
    FILE,
    LABEL,
    NT,
    PROJECT,
    check,
    local_roots,
    read_json,
    sha,
    table,
)
from duration_tables import MODELS
from main import parent
from measures import save_table
from mechanism import utc
from mechanism_inputs import NAME
from physics import cache_size
from probe import checked
from readout_study import split_panel
from run import write_json
from window_metrics import ID

from holypoly.core.config import ConfigError
from holypoly.training.v5b_sampling import fingerprint

HERE = Path(__file__).resolve().parent
CPU = ("p0", "p2", "p4")
GPU = ("p1", "p3", "p5")


def options():
    """Preflight by default. Require separate output names for every invocation."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "stage", type=str.lower, choices=(*PRIORITIES, "cpu", "gpu", "all")
    )
    parser.add_argument("--source", required=True)
    parser.add_argument("--name", required=True)
    local = Path("configs/local.yaml")
    parser.add_argument(
        "--config",
        type=Path,
        default=local if local.is_file() else Path("configs/default.yaml"),
    )
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--smoke", action="store_true")
    size.add_argument("--full-validation", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not all(NAME.fullmatch(x) for x in (args.source, args.name)):
        parser.error("use simple --name and --source")
    return args


def endpoints(job, results, meta):
    """Check trusted checkpoint and cache metadata without opening the tensors."""
    job.trace_root, job.receipt = parent(
        results, "v5c_prefix_suppression", meta["trace"], meta["trace_sha256"]
    )
    job.meta = read_json(checked(job.trace_root, "plan.json", job.receipt))
    check(
        not job.meta["smoke"]
        and job.meta["input_plan"] == job.plan
        and all(job.meta["controls"][m] == meta["controls"][m] for m in MODELS),
        "wrong trajectory endpoints",
    )
    cl, receipt = parent(
        results, "v5c_gate_closure", job.meta["source"], job.meta["source_sha256"]
    )
    source = read_json(checked(cl, "plan.json", receipt))["sources"]["length_limits"]
    job.src, rc = parent(
        results, "v5b_length_limits", source["source"], source["sha256"]
    )
    job.entries = read_json(checked(job.src, "signals.json", rc))["entries"]
    check(
        job.selected[FILE].isin([Path(e["path"]).name for e in job.entries]).all(),
        "missing cached file",
    )
    weights = 0
    for tag, mode in job.arms:
        key = f"{tag}_{mode}/final.pt"
        path = job.trace_root / key
        check(
            key in job.receipt["sha256"] and path.resolve() == path and path.is_file(),
            f"missing endpoint {path}",
        )
        weights += path.stat().st_size
    print(
        "Unique cached chunks",
        len(job.selected),
        "cache MiB",
        cache_size(job.src, job.entries),
        "weights MiB",
        round(weights / 2**20, 1),
    )


def gradient_panel(full, pairs, count, seed):
    """Retain matched pairs, then add distinct native 20 and 150 nt controls."""
    check(
        len(pairs) >= 2 * count
        and pairs.index.isin(full.index).all()
        and pairs[[NT, FILE, "samples", "s_local"]].equals(
            full.loc[pairs.index, [NT, FILE, "samples", "s_local"]]
        ),
        "invalid matched controls",
    )
    rows = full.loc[pairs.index[: 2 * count]]
    a, b = rows.iloc[::2], rows.iloc[1::2]
    check(
        a[NT].eq(0).all()
        and b[NT].gt(0).all()
        and np.array_equal(a.samples, b.samples)
        and np.array_equal(a.sample_rate_hz, b.sample_rate_hz)
        and (abs(a.s_local.to_numpy() - b.s_local.to_numpy()) <= 1).all(),
        "unmatched stage VII controls",
    )
    pieces = [
        rows.assign(
            group=np.where(rows[NT].eq(0), "matched_zero", "matched_positive"),
            pair=np.repeat(np.arange(count), 2),
        )
    ]
    for nt in (20, 150):
        pool = full[
            full[NT].eq(nt) & ~full.index.isin(pairs.index) & full.role.eq("evaluation")
        ]
        sample = pool.sample(n=max(1, count // 4), random_state=seed + nt)
        pieces.append(sample.assign(group=f"natural_{nt}", pair=-1))
    return pd.concat(pieces, verify_integrity=True)


def time_tables(job, results, meta, receipt, smoke):
    """Pair retained frames from VII with the complete stage V duration sweep."""
    root, done = parent(
        results, "v5c_gate_saturation", meta["source"], meta["source_sha256"]
    )
    previous = read_json(checked(root, "plan.json", done))
    root, done = parent(
        results, "v5c_gate_transition", previous["source"], previous["source_sha256"]
    )
    sweep = read_json(checked(root, "plan.json", done))
    panel = table(checked(job.root, "panel.tsv", receipt))
    check(
        sweep["input_plan"] == job.plan
        and not sweep["smoke"]
        and sweep["trace_sha256"] == meta["trace_sha256"]
        and fingerprint(panel.index) == sweep["panel_order"]
        and panel[NT].equals(job.full.loc[panel.index, NT]),
        "changed duration panel",
    )
    ids = panel.index[: job.plan["batch"]] if smoke else panel.index
    frames = read_long(checked(job.root, "p0_frames.tsv", receipt))
    grid = read_long(checked(root, "p1_reads.tsv", done))
    job.frames = frames[frames[ID].isin(ids)].copy()
    job.grid = grid[grid[ID].isin(ids)].copy()
    check(set(job.frames[ID]) == set(job.grid[ID]) == set(ids), "missing panel IDs")
    print("P4 archived long reads per model", len(ids))


def prepare(args):
    """Check coverage, split roles, loss and external output before execution."""
    paths, work, data = local_roots(args.config)
    results = work / paths.results_dir
    root, done = parent(results, "v5c_gate_readout", args.source)
    meta = read_json(checked(root, "plan.json", done))
    plan = meta["input_plan"]
    check(
        meta["options"]["full_validation"]
        and not done["smoke"]
        and not meta["smoke"]
        and not meta["training"]
        and not meta["test_evaluated"]
        and meta["stages"] == done["stages"] == list(PRIORITIES)
        and meta["arms"] == [[m, "tuned"] for m in MODELS]
        and all(meta["controls"][m]["rate_beta"] == 0 for m in MODELS)
        and plan["coordinates"] == "raw sample [start,end)"
        and plan["model_config"]["poly_stride"] == 6
        and not plan["model_config"]["use_exit_bias"]
        and plan["loss"]["length_loss"] == "huber",
        "use a completed stage VII all --full-validation run",
    )
    out = results / HERE.name / args.name
    deny = [
        PROJECT,
        data,
        Path(plan["raw_root"]).resolve(),
        work / "inputs",
        work / "metadata",
        work / "models",
    ]
    if paths.pod5_root:
        deny.append(paths.pod5_root.resolve())
    check(
        out.resolve() == out
        and out.is_relative_to(work)
        and not any(out.is_relative_to(p) for p in deny)
        and not out.exists()
        and not out.is_symlink(),
        "unsafe or existing output, use a fresh --name",
    )
    stages = {"all": PRIORITIES, "cpu": CPU, "gpu": GPU}.get(args.stage, (args.stage,))
    full = table(checked(root, "natural.tsv", done))
    check(
        len(full) == meta["natural_n"] == meta["validation_n"] == plan["selected"]
        and fingerprint(full.index) == plan["order"]
        and full.split.eq("validation").all()
        and full.label_source.eq(LABEL).all()
        and full[NT].ge(0).all()
        and full[FILE].notna().all()
        and full.quality_tier.notna().all()
        and full.s_local.gt(0).all()
        and full.samples.between(1, plan["settings"]["chunk_size_samples"]).all()
        and full.samples.eq(full.chunk_end_sample - full.chunk_start_sample).all()
        and full.valid_frames.eq((full.samples + 5) // 6).all()
        and all(
            full[m + "_status"].isin(CLASSES).all()
            and np.isfinite(full[m + "_predicted_nt"]).all()
            for m in MODELS
        )
        and split_panel(full, meta["seed"], None).role.equals(full.role),
        "incomplete or misaligned validation archive",
    )
    limit = 8 if args.smoke else (None if args.full_validation else 128)
    natural = split_panel(full, meta["seed"], limit)
    job = SimpleNamespace(
        stages=stages,
        out=out,
        root=root,
        plan=plan,
        full=full,
        natural=natural,
        seed=meta["seed"],
        arms=tuple(map(tuple, meta["arms"])),
        source_hash=sha(root / "complete.json"),
        controls=meta["controls"],
        trace_hash=meta["trace_sha256"],
        gradients=None,
        gpu=bool(set(stages) & set(GPU)),
        early=bool(set(stages) & {"p1", "p3"}),
    )
    print("Stage VII", root, "stages", stages, "output", out)
    ids = natural.index[:0]
    if set(stages) & {"p0", "p1", "p2", "p3"}:
        job.calls = read_long(checked(root, "p3_reads.tsv", done))
        print(
            "Natural reads",
            natural.role.value_counts().to_dict(),
            "POD5 files",
            natural[FILE].nunique(),
        )
    if job.early:
        from zero_probes import file_splits

        list(file_splits(natural))
        ids = natural.index
    if "p4" in stages:
        time_tables(job, results, meta, done, args.smoke)
    if "p5" in stages:
        pairs = table(checked(root, "p2_controls.tsv", done))
        count = 2 if args.smoke else (meta["pair_n"] if args.full_validation else 16)
        job.gradients = gradient_panel(full, pairs, count, job.seed)
        ids = ids.union(job.gradients.index, sort=False)
        print(
            "P5 loss gradients per endpoint",
            job.gradients.group.value_counts().to_dict(),
        )
    job.selected = full.loc[ids]
    if job.gpu:
        endpoints(job, results, meta)
    return job


def execute(job, args):
    """Write a fresh run and publish the receipt only after all requested outputs."""
    gpu = os.getenv("CUDA_VISIBLE_DEVICES", "")
    check(
        not job.gpu or re.fullmatch("[0-9]+", gpu),
        "export GPU_ID as one physical GPU index",
    )
    out = job.out
    out.mkdir(parents=True)
    try:
        record = dict(
            started=utc(),
            options=vars(args),
            command=sys.argv,
            stages=job.stages,
            config_sha256=sha(args.config),
            source=job.root,
            source_sha256=job.source_hash,
            input_plan=job.plan,
            seed=job.seed,
            arms=job.arms,
            controls=job.controls,
            trace_sha256=job.trace_hash,
            smoke=args.smoke,
            training=False,
            test_evaluated=False,
            label_source=LABEL,
            validation_n=len(job.full),
            natural_n=len(job.natural),
            natural_order=fingerprint(job.natural.index),
            selected_order=fingerprint(job.selected.index),
            gradient_n=len(job.gradients) if job.gradients is not None else 0,
            git=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            bonito=subprocess.check_output(
                ["git", "-C", "src/bonito", "rev-parse", "HEAD"], text=True
            ).strip(),
            python=sys.version,
            numpy=np.__version__,
            pandas=pd.__version__,
            code={p.name: sha(p) for p in HERE.iterdir() if p.suffix in (".py", ".sh")},
        )
        device = setup(out, job.plan, record, gpu) if job.gpu else None
        write_json(out / "plan.json", record)
        if set(job.stages) & {"p0", "p1", "p2", "p3"}:
            save_table(job.natural.reset_index(), out / "natural.tsv")
        if set(job.stages) & {"p0", "p2"}:
            from zero_probes import archived

            archived(job)
        if "p4" in job.stages:
            from integration_window import analyze

            analyze(job)
        if job.gpu:
            from loss_replay import replay

            replay(job, device)
        files = {p.name: sha(p) for p in out.iterdir() if p.is_file()}
        check(all(f"{s}_summary.tsv" in files for s in job.stages), "missing stage")
        write_json(
            out / "complete.json",
            dict(
                status="complete",
                smoke=args.smoke,
                finished=utc(),
                stages=job.stages,
                test_evaluated=False,
                sha256=files,
            ),
        )
        print("Completed", out)
    except BaseException as exc:
        write_json(
            out / "failure.json",
            dict(status="failure", reason=str(exc), finished=utc()),
        )
        raise


if __name__ == "__main__":
    args = options()
    try:
        job = prepare(args)
        if args.run:
            execute(job, args)
        else:
            print(
                "Preflight only. No signal, weights, training manifest, GPU or output."
            )
    except (ValueError, ConfigError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc

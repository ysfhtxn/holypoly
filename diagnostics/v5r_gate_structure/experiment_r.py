"""V5-R. Frame, pair and token Gate training on V5-D schedules."""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from archives import PRIORITIES
from audit import setup
from cohort import (
    LABEL,
    PROJECT,
    check,
    local_roots,
    read_json,
    relocated,
    sha,
    table,
)
from d_metrics import ARMS, FOCUS
from experiment_d import bind_training
from experiment_h import archive
from main import parent
from mechanism import utc
from mechanism_inputs import NAME
from probe import checked
from r_metrics import arms
from run import write_json

from holypoly.core.config import ConfigError
from holypoly.training.v5b_sampling import fingerprint

HERE = Path(__file__).resolve().parent
MODELS = PROJECT / "src/holypoly/models"


def options():
    """Select a predeclared budget and reject paths in place of simple run names."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", type=str.lower, choices=("all", *PRIORITIES))
    parser.add_argument("--source", required=True, help="completed V5-Q all run")
    parser.add_argument("--name", required=True)
    local = Path("configs/local.yaml")
    parser.add_argument(
        "--config",
        type=Path,
        default=local if local.is_file() else Path("configs/default.yaml"),
    )
    parser.add_argument(
        "--dataset-dir", type=Path, default=Path("metadata/polyA2p5per-v5-a-70000")
    )
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--steps", type=int, choices=(128, 512))
    budget.add_argument("--smoke", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if not all(NAME.fullmatch(v) for v in (args.source, args.name)):
        parser.error("use simple run names")
    return args, PRIORITIES if args.stage == "all" else (args.stage,)


def prior(results, group, path, digest, *, training=True):
    """Check the training receipt and the plan before following any upstream link."""
    root, done = parent(results, group, path, digest)
    plan = read_json(checked(root, "plan.json", done))
    check(
        plan["training"] == training
        and done.get("training", training) == training
        and all(
            not p["test_evaluated"]
            and not p["smoke"]
            and p["stages"] == list(PRIORITIES)
            for p in (done, plan)
        ),
        f"need a complete {group} all run",
    )
    return root, done, plan


def prepare(args, stages):
    """Resolve the Q/P/O/N/D chain and reproduce D's training and validation splits."""
    paths, work, data = local_roots(args.config)
    results = work / paths.results_dir
    source, _, q = archive(results, "v5q_adaptive_gate", args.source)
    _, _, p = archive(results, "v5p_gate_phase", q["source"], q["source_sha256"])
    _, _, o = prior(results, "v5o_gate_transfer", p["source"], p["source_sha256"])
    n_root, n_done, n = prior(
        results, "v5n_frozen_rate", o["source"], o["source_sha256"]
    )
    folder, _, d = prior(results, "v5d_controls", n["d_source"], n["d_receipt_sha256"])
    plan = q["input_plan"]
    out = results / HERE.name / args.name
    deny = [
        PROJECT,
        data,
        Path(plan["raw_root"]).resolve(),
        work / "inputs",
        work / paths.metadata_dir,
        work / paths.models_dir,
    ]
    if paths.pod5_root:
        deny.append(paths.pod5_root.resolve())
    check(
        out.resolve() == out
        and out.is_relative_to(work)
        and not any(out.is_relative_to(p) for p in deny)
        and not out.exists()
        and not out.is_symlink(),
        f"unsafe or existing output {out}",
    )
    root, rc, x = prior(
        results,
        "v5c_length_generalization",
        d["source"],
        d["source_sha256"],
        training=False,
    )
    check(
        p["nearest"]
        and q["origin_sha256"] == p["source_sha256"]
        and o["source_sha256"] == p["rate_receipt_sha256"]
        and p["d_receipt_sha256"] == o["d_receipt_sha256"] == n["d_receipt_sha256"]
        and all(
            t["input_plan"] == plan
            and t["seed"] == plan["training_seed"]
            and t["label_source"] == plan["label_source"] == LABEL
            and t["validation_order"] == plan["order"]
            for t in (q, p, o, n, d)
        )
        and d["steps"] == 2048
        and all(d["arms"][k] == ARMS[k] for k in ("d4", "d10"))
        and x["order"] == plan["order"]
        and x["input_plan"] == plan
        and not plan["test_evaluated"]
        and not plan["model_config"]["use_exit_bias"]
        and plan["model_config"]["poly_stride"] == 6,
        "inconsistent upstream plans or D4/D10 controls",
    )
    long = table(checked(root, "p5_reads.tsv", rc))
    focus = long.index[long.mechanism.eq(FOCUS)]
    check(len(focus) == d["focus_n"], "prior short cohort drift")
    job = SimpleNamespace(
        out=out,
        work=work,
        data=data,
        plan=plan,
        source=source,
        source_hash=sha(source / "complete.json"),
        d_source=folder,
        d_hash=n["d_receipt_sha256"],
        stages=stages,
        timing_source=n_root,
        timing_hash=o["source_sha256"],
        smoke=args.smoke,
        steps=2 if args.smoke else args.steps or 512,
        arms=arms(stages),
        long=long,
        focus=focus,
        limit=plan["settings"]["rules"]["speed_log_sd_limit"],
    )
    inputs = SimpleNamespace(
        trajectory=Path(d["trajectory"]).name, dataset_dir=args.dataset_dir
    )
    bind_training(job, inputs, paths, results, x, root, rc)
    check(job.trace_hash == d["trajectory_sha256"], "trajectory receipt drift")
    if any(a["mode"] == "local_nearest" for a in job.arms.values()):
        job.windows = relocated(plan["windows"], Path(plan["output"]).parents[2], work)
        check(
            not any(job.windows.is_relative_to(p) for p in (data, job.raw)),
            "unsafe timing input",
        )
        timing = table(checked(n_root, "timing.tsv", n_done))
        valid = timing.loc[timing.split.eq("validation")]
        check(
            valid.index.is_unique
            and len(valid) == plan["selected"]
            and job.full.index.isin(valid.index).all(),
            "missing V5-N validation timing",
        )
        job.s_expected = valid.loc[job.full.index, "s_nearest2"]
        print("Timing audit MiB", round(job.windows.stat().st_size / 2**20, 1))
    print("V5-R", stages, "steps total", len(job.arms) * job.steps, "output", out)
    print("One GPU. Allow 0.4 GiB per arm plus tables and cache.")
    return job


def execute(job, args):
    """Publish a receipt only after all requested arms and priorities finish."""
    gpu = os.getenv("CUDA_VISIBLE_DEVICES", "")
    check(re.fullmatch("[0-9]+", gpu), "export one physical GPU_ID")
    out = job.out
    out.mkdir(parents=True)
    try:
        job.record = dict(
            started=utc(),
            command=sys.argv,
            options=vars(args),
            config_sha256=sha(args.config),
            stages=job.stages,
            source=job.source,
            source_sha256=job.source_hash,
            timing_source=job.timing_source,
            timing_receipt_sha256=job.timing_hash,
            d_source=job.d_source,
            d_receipt_sha256=job.d_hash,
            trajectory=job.trace,
            trajectory_sha256=job.trace_hash,
            seed=job.plan["training_seed"],
            steps=job.steps,
            arms=job.arms,
            input_plan=job.plan,
            validation_order=fingerprint(job.full.index),
            smoke=job.smoke,
            training=True,
            test_evaluated=False,
            label_source=LABEL,
            git=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            bonito=subprocess.check_output(
                ["git", "-C", "src/bonito", "rev-parse", "HEAD"], text=True
            ).strip(),
            python=sys.version,
            numpy=np.__version__,
            pandas=pd.__version__,
            code={
                p.name: sha(p)
                for p in [
                    *HERE.iterdir(),
                    MODELS / "paired_gate.py",
                    MODELS / "t1_rate.py",
                ]
                if p.suffix in (".sh", ".py")
            },
        )
        device = setup(out, job.plan, job.record, gpu)
        write_json(out / "plan.json", job.record)
        from r_training import train

        train(job, device)
        files = {
            str(p.relative_to(out)): sha(p)
            for p in out.rglob("*")
            if p.is_file() and "cache" not in p.relative_to(out).parts
        }
        check(
            all(
                f"{s}_{key}.tsv" in files
                for s in job.stages
                for key in ("reads", "summary")
            )
            and all(f"{tag}/final.pt" in files for tag in job.arms)
            and "overview.tsv" in files
            and ("p5" not in job.stages or "p5_gates.npz" in files),
            "incomplete training or comparisons",
        )
        write_json(
            out / "complete.json",
            dict(
                status="complete",
                finished=utc(),
                stages=job.stages,
                smoke=job.smoke,
                steps=job.steps,
                training=True,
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
    args, stages = options()
    try:
        job = prepare(args, stages)
        if args.run:
            execute(job, args)
        else:
            print("Preflight only. No signals, manifests, GPU, weights or writes.")
    except (ConfigError, ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc

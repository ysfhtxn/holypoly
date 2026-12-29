"""V5-M. Matched T1 Rate training on the V5-D schedules. Read-only by default."""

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
from d_metrics import ARMS, FOCUS
from experiment_d import bind_training
from experiment_h import archive
from main import parent
from mechanism import utc
from mechanism_inputs import NAME
from probe import checked
from run import write_json

from holypoly.core.config import ConfigError
from holypoly.training.v5b_sampling import fingerprint

HERE = Path(__file__).resolve().parent
BRANCH = PROJECT / "src/holypoly/models/t1_rate.py"
GROUPS = {
    "p0": ("d4",),
    "p1": ("d4", "global"),
    "p2": ("d4", "local"),
    "p3": ("d4", "local", "nearest"),
    "p4": ("d4", "fixed_gate"),
    "p5": ("d10", "local100", "nearest100"),
}


def arms(stages, beta):
    """Train each required baseline once. P4 directly follows its D4 parent."""
    selected = {tag for stage in stages for tag in GROUPS[stage]}
    modes = {
        "d4": "constant",
        "fixed_gate": "local",
        "global": "global",
        "local": "local",
        "nearest": "local_nearest",
        "d10": "constant",
        "local100": "local",
        "nearest100": "local_nearest",
    }
    result = {}
    for tag, mode in modes.items():
        if tag not in selected:
            continue
        base = "d10" if tag in GROUPS["p5"] else "d4"
        spec = dict(
            ARMS[base],
            mode=mode,
            fixed_gate=tag == "fixed_gate",
            rate_beta=0.0 if mode == "constant" else beta,
            base=base,
        )
        spec.pop("stage")
        result[tag] = spec
    return result


def options():
    """Select a predeclared budget and reject paths in place of simple run names."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", type=str.lower, choices=("all", *PRIORITIES))
    parser.add_argument("--source", required=True, help="completed V5-L all run")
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
    parser.add_argument("--beta", type=float, choices=(0.10, 0.25), default=0.10)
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


def prepare(args, stages):
    """Trace L to D to X. Reuse D's verified inputs without loading training data."""
    paths, work, data = local_roots(args.config)
    results = work / paths.results_dir
    source, done, meta = archive(results, "v5l_t1_residual", args.source)
    plan = meta["input_plan"]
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
    folder, receipt = parent(
        results, "v5d_controls", meta["d_source"], meta["d_receipt_sha256"]
    )
    d = read_json(checked(folder, "plan.json", receipt))
    root, rc = parent(
        results, "v5c_length_generalization", d["source"], d["source_sha256"]
    )
    x = read_json(checked(root, "plan.json", rc))
    check(
        d["training"]
        and d["steps"] == 2048
        and not d["smoke"]
        and d["stages"] == receipt["stages"] == list(PRIORITIES)
        and all(d["arms"][k] == ARMS[k] for k in ("d4", "d10"))
        and not any(p["test_evaluated"] for p in (d, x, plan))
        and plan == d["input_plan"] == x["input_plan"]
        and x["order"] == d["validation_order"] == plan["order"]
        and meta["seed"] == plan["training_seed"] == d["seed"]
        and meta["label_source"] == plan["label_source"] == LABEL
        and meta["head"] == dict(plan["model_config"], rate_beta=0.0)
        and not meta["head"]["use_exit_bias"]
        and meta["head"]["poly_stride"] == 6,
        "inconsistent L/D/X plans or baselines",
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
        d_hash=meta["d_receipt_sha256"],
        stages=stages,
        groups=GROUPS,
        smoke=args.smoke,
        steps=2 if args.smoke else args.steps or 512,
        arms=arms(stages, args.beta),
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
        old = read_long(checked(source, "p0_reads.tsv", done))
        selected = old.speed_source.eq("s_nearest2") & old.method.eq("T01")
        ref = old.loc[selected].set_index("read_id")
        positive = job.full.loc[job.full[NT].gt(0)]
        check(
            ref.index.is_unique
            and positive.index.isin(ref.index).all()
            and positive[NT].equals(ref.loc[positive.index, NT]),
            "missing V5-L positive timing references",
        )
        job.s_expected = np.exp(ref.loc[positive.index, "actual_log_speed"])
        print("Timing audit MiB", round(job.windows.stat().st_size / 2**20, 1))
    print(
        "V5-M",
        stages,
        "steps total",
        len(job.arms) * job.steps,
        "beta",
        args.beta,
        "output",
        out,
    )
    print("Single GPU. Allow ~0.4 GiB per arm plus cache and tables.")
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
                for p in [*HERE.iterdir(), BRANCH]
                if p.suffix in (".sh", ".py")
            },
        )
        device = setup(out, job.plan, job.record, gpu)
        write_json(out / "plan.json", job.record)
        from m_training import train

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
            and all(f"{tag}/final.pt" in files for tag in job.arms),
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

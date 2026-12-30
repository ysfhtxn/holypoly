"""V5-S. Track late Gate alternation with paired controls on the V5-R streams."""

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
    NT,
    PROJECT,
    check,
    local_roots,
    read_json,
    relocated,
    sha,
    table,
)
from d_metrics import FOCUS
from experiment_d import bind_training
from experiment_r import prior
from mechanism import utc
from mechanism_inputs import NAME
from probe import checked
from r_metrics import arms as r_arms
from run import write_json
from s_metrics import PREFIX, design, select_panel

from holypoly.core.config import ConfigError
from holypoly.training.v5b_sampling import fingerprint

HERE = Path(__file__).resolve().parent
MODELS = PROJECT / "src/holypoly/models"


def options():
    """Select a predeclared budget and reject paths in place of simple run names."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", type=str.lower, choices=("all", *PRIORITIES))
    parser.add_argument(
        "--source", required=True, help="completed V5-R all run at 512 steps"
    )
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
    budget.add_argument("--steps", type=int, choices=(1024, 2048), default=2048)
    budget.add_argument("--smoke", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if not all(NAME.fullmatch(v) for v in (args.source, args.name)):
        parser.error("use simple run names")
    return args, PRIORITIES if args.stage == "all" else (args.stage,)


def prepare(args, stages):
    """Verify R, D and X sources using results and file metadata only."""
    paths, work, data = local_roots(args.config)
    results = work / paths.results_dir
    source, done, meta = prior(results, "v5r_gate_structure", args.source, None)
    folder, d_done, d = prior(
        results, "v5d_controls", meta["d_source"], meta["d_receipt_sha256"]
    )
    plan = meta["input_plan"]
    arms, windows = design(stages, args.smoke, args.steps)
    check(
        meta["steps"] == done["steps"] == PREFIX
        and meta["arms"] == r_arms(PRIORITIES)
        and plan == d["input_plan"]
        and d["steps"] == 2048
        and not plan["test_evaluated"]
        and plan["label_source"] == meta["label_source"] == LABEL
        and meta["validation_order"] == d["validation_order"] == plan["order"]
        and meta["seed"] == d["seed"] == plan["training_seed"]
        and meta["trajectory_sha256"] == d["trajectory_sha256"]
        and meta["code"]["paired_gate.py"] == sha(MODELS / "paired_gate.py"),
        "require complete, compatible V5-R 512-step all run",
    )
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

    check(x["input_plan"] == plan and x["order"] == plan["order"], "X panel drift")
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
        receipt=done,
        meta=meta,
        d_source=folder,
        d_hash=meta["d_receipt_sha256"],
        stages=stages,
        smoke=args.smoke,
        steps=max(a["end"] for a in windows.values()),
        arms=arms,
        budgets=windows,
        long=long,
        focus=focus,
        limit=plan["settings"]["rules"]["speed_log_sd_limit"],
    )
    inputs = SimpleNamespace(
        trajectory=Path(d["trajectory"]).name, dataset_dir=args.dataset_dir
    )
    bind_training(job, inputs, paths, results, x, root, rc)
    cfg = read_json(checked(source, "training_config.json", done))
    check(
        job.trace_hash == d["trajectory_sha256"]
        and job.initial == cfg["initial_sha256"]
        and cfg["base_joint_config"] == job.parent["joint_config"]
        and cfg["sampling"] == job.prefix
        and cfg["steps"] == PREFIX
        and cfg["arms"] == meta["arms"],
        "V5-R source or training prefix mismatch",
    )
    job.panel = select_panel(job.full, plan["batch"], job.smoke)
    job.refs = {}
    job.endpoints = {}
    for tag, budget in windows.items():
        if not budget["start"]:
            continue
        key = f"{tag}/final.pt"
        file = source / key
        training = read_json(checked(source, f"{tag}/training.json", done))
        check(
            file.is_file()
            and file.resolve() == file
            and training["steps"] == PREFIX
            and training["spec"] == arms[tag]
            and training["sha256"] == done["sha256"][key],
            f"missing checkpoint or inconsistent V5-R receipt for {tag}",
        )
        rows = table(checked(source, f"{tag}/reads.tsv", done))
        check(
            fingerprint(rows.index) == plan["order"]
            and rows.model.eq(tag).all()
            and rows.step.eq(PREFIX).all()
            and rows.loc[job.full.index, NT].equals(job.full[NT])
            and rows.loc[job.full.index, "early_status"].equals(
                job.calls[arms[tag]["cap_nt"]].early_status
            ),
            f"V5-R cohort or early calls changed for {tag}",
        )
        job.refs[tag] = rows.loc[job.panel.index]
        if tag in ("d4", "d10") and job.steps == 2048:
            old = table(checked(folder, f"{tag}/combined.tsv", d_done))
            fields = [NT, "valid_frames", "s_local", "early_status"]
            check(
                old.model.eq(tag).all()
                and old.step.eq(2048).all()
                and old[fields].equals(rows[fields]),
                f"historical V5-D endpoint changed for {tag}",
            )
            job.endpoints[tag] = old
    if any(a["mode"] == "local_nearest" for a in arms.values()):
        job.windows = relocated(plan["windows"], Path(plan["output"]).parents[2], work)
        check(
            not any(job.windows.is_relative_to(p) for p in (data, job.raw)),
            "unsafe timing input",
        )
        timing = table(checked(source, "timing.tsv", done))
        valid = timing.loc[timing.split.eq("validation")]
        check(
            len(valid) == plan["selected"] and job.full.index.isin(valid.index).all(),
            "incomplete V5-R timing observations",
        )
        job.s_expected = valid.loc[job.full.index, "s_nearest2"]
    print(
        "V5-S",
        stages,
        "panel",
        len(job.panel),
        "150 nt",
        job.panel[NT].eq(150).sum(),
        "total new steps",
        sum(b["end"] - b["start"] for b in windows.values()),
        "output",
        out,
    )
    for name, budget in windows.items():
        print(name, budget["start"], "->", budget["end"], budget["observations"])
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
            budgets=job.budgets,
            panel_order=fingerprint(job.panel.index),
            panel_n=len(job.panel),
            selected=len(job.full),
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
        check(job.record["bonito"] == job.meta["bonito"], "Bonito version changed")
        write_json(out / "plan.json", job.record)
        from s_training import train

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
            and ("p0" not in job.stages or "p0_onset.tsv" in files)
            and ("p5" not in job.stages or "p5_focus.tsv" in files)
            and (not job.endpoints or "baseline_drift.tsv" in files)
            and "resume_check.tsv" in files,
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

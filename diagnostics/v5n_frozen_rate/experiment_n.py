"""V5-N. Train only T1 Rate on frozen V5-D endpoints. Default is preflight."""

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
from experiment_d import bind_training
from experiment_e import reference
from main import parent
from mechanism import utc
from mechanism_inputs import NAME
from n_metrics import check_sampling, design, publish
from probe import checked
from run import write_json

from holypoly.core.config import ConfigError
from holypoly.training.v5b_sampling import fingerprint

HERE = Path(__file__).resolve().parent


def options():
    """Accept a complete V5-M source and a bounded first-epoch schedule."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", type=str.lower, choices=("all", *PRIORITIES))
    parser.add_argument("--name", required=True)
    parser.add_argument("--source", required=True, help="complete V5-M all run name")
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
    budget.add_argument("--smoke", action="store_true")
    budget.add_argument("--steps", type=int, choices=(128, 512))
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--dry-run", action="store_true")
    action.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if not all(NAME.fullmatch(k) for k in (args.name, args.source)):
        parser.error("use simple run names")
    if args.stage == "p0" and (args.smoke or args.steps):
        parser.error("standalone P0 reads the full archived D4 table on CPU")
    return args, PRIORITIES if args.stage == "all" else (args.stage,)


def baseline(rows, head):
    """Keep the original weak labels and failure masks for the archival P0."""
    cols = [
        "model",
        NT,
        "pod5_file_id",
        "label_source",
        "label_status",
        "quality_tier",
        "speed_reliability",
        "s_local",
        "original_s_local",
        "valid_frames",
        "chunk_start_sample",
        "chunk_end_sample",
        "gate_sum",
        "alpha",
        "predicted_nt",
        "status",
        "failure_reason",
        "shared_status",
        "early_status",
        "combined_nt",
        "focus",
        "cap_nt",
    ]
    return rows[cols].assign(
        s_used=rows.s_local.clip(*head["s_local_clamp"]),
        gate_coverage=rows.gate_sum / rows.valid_frames,
        constant_rate_nt=rows.predicted_nt,
        rate_correction_nt=0.0,
        rate_span=0.0,
        rate_beta=0.0,
        rate_mode="constant",
        rate_steps=0,
        base_steps=2048,
    )


def schedules(job, args, paths, results, done):
    """Bind the C schedule and D speed rule, using only M's timing observations."""
    old = job.old
    root, rc = parent(
        results, "v5c_length_generalization", old["source"], old["source_sha256"]
    )
    x = read_json(checked(root, "plan.json", rc))
    check(x["input_plan"] == job.plan and not x["test_evaluated"], "Stage X plan drift")
    inputs = SimpleNamespace(
        trajectory=Path(old["trajectory"]).name, dataset_dir=args.dataset_dir
    )
    bind_training(job, inputs, paths, results, x, root, rc)
    check(job.trace_hash == old["trajectory_sha256"], "trajectory receipt drift")
    for rows in job.refs.values():
        cap = int(rows.cap_nt.iloc[0])
        calls = job.calls[cap]
        check(
            rows.loc[job.full.index, "early_status"].equals(calls.early_status)
            and calls.max_fit_nt.le(cap).all(),
            "early calls or calibration cap drift",
        )
    if any(s["mode"] == "local_nearest" for s in job.arms.values()):
        job.windows = relocated(
            job.plan["windows"], Path(job.plan["output"]).parents[2], job.work
        )
        check(
            not any(job.windows.is_relative_to(p) for p in (job.data, job.raw)),
            "unsafe timing input",
        )
        timing = table(checked(job.source, "timing.tsv", done))
        valid = timing.loc[timing.split.eq("validation")]
        check(
            len(valid) == job.plan["selected"]
            and job.full.index.isin(valid.index).all(),
            "incomplete M timing archive",
        )
        job.s_expected = valid.loc[job.full.index, "s_nearest2"]
        print("Window audit MiB", round(job.windows.stat().st_size / 2**20, 1))


def prepare(args, stages):
    """Verify the full M and D receipts without loading any model or signal."""
    paths, work, data = local_roots(args.config)
    results = work / paths.results_dir
    source, done = parent(results, "v5m_t1_rate", args.source)
    meta = read_json(checked(source, "plan.json", done))
    root, receipt = parent(
        results, "v5d_controls", meta["d_source"], meta["d_receipt_sha256"]
    )
    old = read_json(checked(root, "plan.json", receipt))
    plan = old["input_plan"]
    check(
        all(
            not item["smoke"]
            and not item["test_evaluated"]
            and item["stages"] == list(PRIORITIES)
            for item in (meta, done, old, receipt)
        )
        and meta["training"]
        and done["training"]
        and old["training"]
        and old["steps"] == 2048
        and plan == meta["input_plan"]
        and not plan["test_evaluated"]
        and old["label_source"] == meta["label_source"] == plan["label_source"] == LABEL
        and old["seed"] == meta["seed"] == plan["training_seed"]
        and meta["validation_order"] == old["validation_order"] == plan["order"]
        and meta["trajectory_sha256"] == old["trajectory_sha256"]
        and plan["model_config"]["poly_stride"] == 6
        and not plan["model_config"]["use_exit_bias"],
        "incompatible M/D sources or incomplete upstream runs",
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
    groups, arms = design(stages)
    job = SimpleNamespace(
        out=out,
        work=work,
        data=data,
        source=source,
        source_hash=sha(source / "complete.json"),
        root=root,
        receipt=receipt,
        old=old,
        plan=plan,
        stages=stages,
        smoke=args.smoke,
        groups=groups,
        arms=arms,
        steps=(2 if args.smoke else args.steps or 512) if arms else 0,
        endpoints={},
        refs={},
        head=dict(plan["model_config"], rate_beta=0.0),
        limit=plan["settings"]["rules"]["speed_log_sd_limit"],
    )
    history = read_json(checked(root, "training_config.json", receipt))
    check(
        history["seed"] == plan["training_seed"]
        and history["steps"] == old["steps"]
        and history["base_joint_config"]["lambda_basecall"] == plan["lambda_basecall"],
        "D training origin changed",
    )
    size = 0
    for base in dict.fromkeys(tags[0] for tags in groups.values()):
        m = table(checked(source, f"{base}/reads.tsv", done))
        check(
            fingerprint(m.index) == plan["order"] and m.label_source.eq(LABEL).all(),
            "changed validation cohort",
        )
        focus = m.index[m.focus]
        check(not job.refs or job.focus.equals(focus), "different D4/D10 focus panel")
        job.focus = focus
        job.long = m[m[NT].eq(150)].assign(s_local=m.original_s_local)
        job.evidence = m.assign(s_original=m.original_s_local, s_reliability=m.s_local)
        rows = reference(job, base)
        spec = job.endpoints[base]["timing"]
        check_sampling(
            history["sampling"][spec["stream"]],
            spec["cap_nt"],
            old["steps"],
            plan["batch"],
        )
        check(
            rows.early_status.equals(m.early_status)
            and history["losses"][base] == job.endpoints[base]["loss"]
            and len(job.focus) == old["focus_n"],
            "D/M early calls or focus drift",
        )
        job.refs[base] = baseline(rows, job.head)
        if arms:
            path = root / base / "final.pt"
            check(
                path.resolve() == path and path.is_file(), f"unsafe or missing {base}"
            )
            size += path.stat().st_size
    if arms:
        schedules(job, args, paths, results, done)
    else:
        job.full = job.refs["d4"]
    print(
        "V5-N",
        stages,
        "endpoints",
        list(job.refs),
        "checkpoint MiB",
        round(size / 2**20, 1),
        "rate projections",
        len(arms),
        "validation",
        len(job.full),
        "output",
        out,
    )
    return job


def execute(job, args):
    """Keep all artifacts in a fresh external directory with a final receipt."""
    gpu = os.getenv("CUDA_VISIBLE_DEVICES", "")
    check(not job.arms or re.fullmatch("[0-9]+", gpu), "export one physical GPU_ID")
    out = job.out
    out.mkdir(parents=True)
    try:
        code = [
            *HERE.iterdir(),
            PROJECT / "src/holypoly/models/t1_rate.py",
            HERE.parent / "v5m_t1_rate/m_training.py",
            HERE.parent / "v5m_t1_rate/m_batches.py",
            HERE.parent / "v5e_gate_mechanism/e_replay.py",
        ]
        job.record = dict(
            started=utc(),
            command=sys.argv,
            options=vars(args),
            config_sha256=sha(args.config),
            source=job.source,
            source_sha256=job.source_hash,
            d_source=job.root,
            d_receipt_sha256=sha(job.root / "complete.json"),
            endpoints=job.endpoints,
            stages=job.stages,
            groups=job.groups,
            arms=job.arms,
            steps=job.steps,
            smoke=job.smoke,
            training=bool(job.arms),
            test_evaluated=False,
            input_plan=job.plan,
            label_source=LABEL,
            validation_order=fingerprint(job.full.index),
            seed=job.plan["training_seed"],
            python=sys.version,
            numpy=np.__version__,
            pandas=pd.__version__,
            git=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            bonito=subprocess.check_output(
                ["git", "-C", "src/bonito", "rev-parse", "HEAD"], text=True
            ).strip(),
            code={p.name: sha(p) for p in code if p.suffix in (".py", ".sh")},
        )
        if job.arms:
            device = setup(out, job.plan, job.record, gpu)
        write_json(out / "plan.json", job.record)
        if job.arms:
            from n_training import train

            scores = train(job, device)
        else:
            scores = job.refs
        publish(job, scores)
        files = {
            str(p.relative_to(out)): sha(p)
            for p in out.rglob("*")
            if p.is_file() and "cache" not in p.relative_to(out).parts
        }
        check(
            all(
                f"{s}_{k}.tsv" in files
                for s in job.stages
                for k in ("reads", "summary")
            )
            and all(f"{tag}/rate.pt" in files for tag in job.arms),
            "incomplete frozen-rate results",
        )
        write_json(
            out / "complete.json",
            dict(
                status="complete",
                finished=utc(),
                stages=job.stages,
                steps=job.steps,
                smoke=job.smoke,
                training=bool(job.arms),
                test_evaluated=False,
                sha256=files,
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
    try:
        job = prepare(args, stages)
        if args.run:
            execute(job, args)
        else:
            print("Preflight only. No manifests, signals, weights, GPU or writes.")
    except (ConfigError, ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc

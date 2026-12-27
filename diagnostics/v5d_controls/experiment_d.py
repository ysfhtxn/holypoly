"""V5-D. C2/C5 speed and zero-weight controls. Preflight unless --run is supplied."""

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
from audit import intact, setup
from cohort import FILE, LABEL, NT, PROJECT, check, local_roots, read_json, sha, table
from contrasts import sources
from controls import specs
from d_metrics import ARMS, FOCUS, audit_long, detector, enrich_long
from followup import probe_paths
from main import parent
from mechanism import utc
from mechanism_inputs import NAME
from physics import cache_size
from probe import checked
from quick import FIELDS
from run import write_json
from tracking import STEPS

from holypoly.core.config import ConfigError
from holypoly.training.v5b_sampling import fingerprint

HERE = Path(__file__).resolve().parent


def options():
    """Make standalone P5 CPU-only. All other stages require a training reference."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", type=str.lower, choices=("all", "train", *PRIORITIES))
    parser.add_argument("--source", required=True, help="completed Stage X run name")
    parser.add_argument(
        "--trajectory", help="completed V5-C 2048-step trajectory train run"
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
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--smoke", action="store_true")
    size.add_argument("--steps", type=int, choices=(128, 512, 2048))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()
    stages = {"all": PRIORITIES, "train": PRIORITIES[:5]}.get(args.stage, (args.stage,))
    if not all(NAME.fullmatch(x) for x in (args.name, args.source)) or (
        args.trajectory is not None and not NAME.fullmatch(args.trajectory)
    ):
        parser.error("supply simple run names")
    if args.stage == "p5" and (args.steps or args.smoke):
        parser.error("standalone p5 is a CPU audit without training steps")
    if args.stage != "p5" and not args.trajectory:
        parser.error("provide --trajectory for P0–P4")
    return args, stages


def early_calls(job, results, meta, root, done, full):
    """Replay X's early calls, excluding 150 nt calibration labels at cap 100."""
    src = meta["early"]
    base = results / "v5c_gate_validation" / Path(src["source"]).name
    path = checked(base, "early_features.npz", src)
    with np.load(path, allow_pickle=False) as arr:
        check(np.array_equal(arr["read_ids"], full.index), "early order mismatch")
        x = arr["transformer_1"]
    prior = table(checked(root, "p0_reads.tsv", done))
    check(
        len(full) == len(prior) and full.index.isin(prior.index).all(),
        "different X validation panel",
    )
    prior = prior.loc[full.index]
    calls = detector(full, x, 150)
    check(
        calls[[FILE, NT]].equals(prior[[FILE, NT]])
        and calls.early_status.equals(prior.early_status)
        and np.allclose(calls.score, prior.score, atol=1e-4, rtol=0)
        and np.allclose(calls.threshold, prior.threshold, atol=1e-4, rtol=0),
        "Stage X zero readout drift",
    )
    return {
        cap: (calls if cap == 150 else detector(full, x, cap)).loc[job.full.index]
        for cap in sorted({s["cap_nt"] for s in job.arms.values()})
    }


def bind_training(job, args, paths, results, meta, root, done):
    """Bind original inputs to the exact trajectory and its 512-step prefix."""
    origin, rc = parent(results, "v5c_trajectory", args.trajectory)
    old = read_json(checked(origin, "plan.json", rc))
    plan = job.plan
    check(
        not rc["smoke"]
        and not old["smoke"]
        and not old["test_evaluated"]
        and old["stages"] == rc["stages"] == ["p0", "p1"]
        and old["steps"] == 2048
        and tuple(old["observations"]) == STEPS
        and old["input_plan"] == plan
        and old["validation_order"] == plan["order"]
        and all(old["controls"][k] == v for k, v in specs(("c2", "c5")).items()),
        "need the original full 2048-step trajectory",
    )
    job.trace = origin
    job.trace_hash = sha(origin / "complete.json")
    local = probe_paths(plan, paths, job.work)
    job.raw = Path(local["raw_root"])
    check(not job.out.is_relative_to(job.raw), "unsafe raw destination")
    job.parent, job.initial, job.files = sources(
        args, results, job.work, job.data, local
    )
    base, receipt = parent(
        results, "v5c_mechanism", old["source"], old["source_sha256"]
    )
    prior = read_json(checked(base, "training_config.json", receipt))
    current = read_json(checked(origin, "training_config.json", rc))
    check(
        prior["steps"] == 512
        and not receipt["smoke"]
        and current["initial"] == prior["initial_sha256"] == job.initial
        and current["seed"] == prior["seed"] == plan["training_seed"]
        and current["joint_config"]
        == prior["joint_config"]
        == job.parent["joint_config"]
        and current["loss"] == prior["loss"] == plan["loss"]
        and plan["loss"]["zero_nt_length_weight"] == 1.0,
        "training origin, budget or objective drift",
    )
    job.prefix = prior["sampling"]
    job.expected = current["sampling"]
    link = old["sources"]["length_limits"]
    job.src, limits = parent(
        results, "v5b_length_limits", link["source"], link["sha256"]
    )
    job.entries = read_json(checked(job.src, "signals.json", limits))["entries"]
    job.orders = {}
    for stream in ("original", "holdout100"):
        schedule = read_json(
            checked(job.src, f"training/{stream}/schedule.json", limits)
        )
        job.orders[stream] = {
            k + "_train": schedule["draws"][0][k]["full_order"]
            for k in ("length", "sequence")
        }
    all_rows = read_long(checked(origin, "p0_reads.tsv", rc))
    full = all_rows[all_rows.model.eq("c2")].set_index("read_id")[FIELDS]
    check(
        full.index.is_unique
        and len(full) == plan["selected"]
        and fingerprint(full.index) == plan["order"]
        and full.label_source.eq(LABEL).all()
        and full[NT].eq(150).sum() == len(job.long)
        and job.long.index.isin(full[full[NT].eq(150)].index).all()
        and np.allclose(full.loc[job.long.index].s_local, job.long.s_local),
        "trajectory validation panel changed",
    )
    job.full = full
    if job.smoke:
        ids = full.groupby(NT).head(1).index.union(job.focus[:1], sort=False)
        job.full = intact(full, ids, plan["batch"])
    job.calls = early_calls(job, results, meta, root, done, full)
    job.reference = {}
    if not job.smoke:
        rows = (
            all_rows
            if job.steps == 2048
            else read_long(checked(origin, "p1_reads.tsv", rc))
        )
        for key in ("c2", "c5"):
            ref = rows[rows.model.eq(key) & rows.step.eq(job.steps)].set_index(
                "read_id"
            )
            expected = (
                old["validation_order"] if job.steps == 2048 else old["panel_order"]
            )
            check(fingerprint(ref.index) == expected, "baseline panel mismatch")
            job.reference[key] = ref
    print(
        "Training",
        list(job.arms),
        "steps each",
        job.steps,
        "validation",
        len(job.full),
        "GPU",
        os.getenv("CUDA_VISIBLE_DEVICES") or "unset",
    )
    print(
        "Signal cache MiB",
        cache_size(job.src, job.entries),
        "input MiB",
        round(sum(p.stat().st_size for p in job.files.values()) / 2**20, 1),
    )


def prepare(args, stages):
    """Validate provenance, destinations and prior cohorts without opening raw data."""
    paths, work, data = local_roots(args.config)
    results = work / paths.results_dir
    out = results / HERE.name / args.name
    root, done = parent(results, "v5c_length_generalization", args.source)
    meta = read_json(checked(root, "plan.json", done))
    plan = meta["input_plan"]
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
        and not any(out.is_relative_to(path) for path in deny)
        and not out.exists()
        and not out.is_symlink(),
        "unsafe or existing output",
    )
    check(
        not done["smoke"]
        and not meta["smoke"]
        and not meta["training"]
        and not meta["test_evaluated"]
        and not plan["test_evaluated"]
        and meta["stages"] == done["stages"] == list(PRIORITIES)
        and meta["order"] == plan["order"]
        and meta["label_source"] == LABEL
        and meta["model"] == "c2"
        and meta["controls"] == specs(("c2", "c5"))
        and meta["tolerance_nt"] == 10
        and not plan["model_config"]["use_exit_bias"]
        and plan["model_config"]["poly_stride"] == 6,
        "require a full Stage X all run",
    )
    ix, receipt = parent(
        results, "v5c_length_ceiling", meta["source"], meta["source_sha256"]
    )
    prior = read_json(checked(ix, "plan.json", receipt))
    check(prior["input_plan"] == plan and not receipt["smoke"], "different Stage IX")
    p5 = table(checked(root, "p5_reads.tsv", done))
    timing = read_long(checked(ix, "p2_reads.tsv", receipt))
    long = enrich_long(p5, timing[timing.model.eq("c2")].set_index("read_id"), plan)
    focus = long.index[long.cohort.eq(FOCUS)]
    print("P5", len(focus), "of", len(long), "historical 150 nt reads. Output", out)
    arms = {tag: spec for tag, spec in ARMS.items() if spec["stage"] in stages}
    job = SimpleNamespace(
        out=out,
        work=work,
        data=data,
        plan=plan,
        root=root,
        source_hash=sha(root / "complete.json"),
        arms=arms,
        long=long,
        focus=focus,
        stages=stages,
        smoke=args.smoke,
        steps=(2 if args.smoke else args.steps or 2048) if arms else 0,
        limit=plan["settings"]["rules"]["speed_log_sd_limit"],
    )
    if arms:
        bind_training(job, args, paths, results, meta, root, done)
        if job.steps == 2048 and "d0" in arms:
            original = read_long(checked(ix, "p0_reads.tsv", receipt))
            ref = original[original.model.eq("c2")].set_index("read_id")
            check(
                ref.index.equals(job.full.index) and ref[NT].equals(job.full[NT]),
                "Stage X C2 reference changed",
            )
            job.reference["stage_x_c2"] = ref.rename(
                columns={"status": "shared_status"}
            )
    return job


def execute(job, args):
    """Publish a fresh run only after all requested priority tables exist."""
    gpu = os.getenv("CUDA_VISIBLE_DEVICES", "")
    check(not job.arms or re.fullmatch("[0-9]+", gpu), "export one physical GPU_ID")
    out = job.out
    out.mkdir(parents=True)
    try:
        record = dict(
            started=utc(),
            options=vars(args),
            command=sys.argv,
            config_sha256=sha(args.config),
            source=job.root,
            source_sha256=job.source_hash,
            stages=job.stages,
            input_plan=job.plan,
            seed=job.plan["training_seed"],
            steps=job.steps,
            smoke=job.smoke,
            training=bool(job.arms),
            test_evaluated=False,
            label_source=LABEL,
            arms=job.arms,
            focus_n=len(job.focus),
            git=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            bonito=subprocess.check_output(
                ["git", "-C", "src/bonito", "rev-parse", "HEAD"], text=True
            ).strip(),
            python=sys.version,
            numpy=np.__version__,
            pandas=pd.__version__,
            code={p.name: sha(p) for p in HERE.iterdir() if p.suffix in (".sh", ".py")},
        )
        if job.arms:
            record.update(
                trajectory=job.trace,
                trajectory_sha256=job.trace_hash,
                validation_order=fingerprint(job.full.index),
            )
            device = setup(out, job.plan, record, gpu)
        job.record = record
        write_json(out / "plan.json", record)
        if "p5" in job.stages:
            audit_long(job.long, out)
        if job.arms:
            from d_training import train

            train(job, device)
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
            ),
            "incomplete priorities",
        )
        write_json(
            out / "complete.json",
            dict(
                status="complete",
                finished=utc(),
                stages=job.stages,
                smoke=job.smoke,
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

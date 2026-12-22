"""Paired V5-B learning-rate, early pooling and validation gating experiments."""

import argparse
import os
import re
import sys
from pathlib import Path

import pandas as pd
from cohort import ARCHIVE, PROJECT, check, local_roots, read_json, sha
from experiment import Inputs, git, prepare_device, safe
from gating import report
from run import write_json
from study import utc

HERE = Path(__file__).resolve().parent
STAGES = ("p0", "p1", "p2")
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


class TrainingInputs(Inputs):
    """Reuse the archived C streams while keeping the new output family separate."""

    family = "v5b_stability"
    cache_prefix = "stability-"


def options():
    """No output or training unless --run is explicit."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", choices=(*STAGES, "all"))
    parser.add_argument(
        "--source", required=True, help="completed status ablation name"
    )
    parser.add_argument("--name", required=True, help="fresh result name")
    parser.add_argument("--include", nargs="+", default=[], help="P2 prior runs")
    parser.add_argument("--config", type=Path, default=Path("configs/local.yaml"))
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument(
        "--dataset-dir", type=Path, default=Path("metadata/polyA2p5per-v5-a-70000")
    )
    parser.add_argument("--signals", choices=("cache", "pod5"), default="cache")
    parser.add_argument("--steps", type=int, help="short prefix of epochs 6 and/or 2")
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.7, 0.8, 0.9])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    check(
        all(NAME.fullmatch(v) for v in (args.name, args.source, *args.include)),
        "invalid run name",
    )
    check(not args.include or args.stage == "p2", "--include is for standalone P2")
    check(args.steps is None or args.stage != "p2", "P2 does not train")
    check(
        all(0 < t <= 1 for t in args.thresholds)
        and len(set(args.thresholds)) == len(args.thresholds),
        "invalid thresholds",
    )
    args.stages = STAGES if args.stage == "all" else (args.stage,)
    return args


def prior_stage(base, stage, meta):
    """Check the previous run and its signed-off summary before reusing results."""
    folder = base / stage
    receipt = read_json(folder / "complete.json")
    summary = folder / "summary.tsv"
    check(
        receipt["status"] == "complete"
        and receipt["stage"] == stage
        and all(receipt[k] == meta[k] for k in ("order", "source_sha256", "seed"))
        and not receipt["test_evaluated"]
        and sha(summary) == receipt["sha256"]["summary.tsv"],
        f"invalid previous {stage} results",
    )
    return pd.read_csv(summary, sep="\t", float_precision="round_trip")


def training_inputs(args, meta, base):
    """Request the same sixth-epoch and pilot inputs as the paired ablation."""
    replay = argparse.Namespace(**vars(args))
    replay.source = meta["settings"]["source"]
    check(NAME.fullmatch(replay.source), "invalid recovery name")
    replay.stages = tuple(
        task for key, task in (("p0", "p3"), ("p1", "p4")) if key in args.stages
    )
    replay.stage = "all" if len(replay.stages) > 1 else replay.stages[0]
    replay.gradient_batches = 1
    early = (2, 3) if args.steps in (None, 3500) else (2,)
    job = TrainingInputs(replay, pilot_epochs=early)
    check(
        job.digests == meta["source_sha256"]
        and job.plan["order_sha256"] == meta["order"]
        and job.plan["steps"] == 3500
        and job.cfg["head_learning_rate"] == 1e-3
        and job.cfg["encoder_learning_rate"] == 1e-5
        and job.plan["checkpoint_sha256"] == meta["checkpoint_sha256"],
        "C5 run, rate or schedule mismatch",
    )
    job.base = base
    if "p0" in args.stages:
        print("P0  C5 -> epoch 6   Poly heads 3e-4 / 1e-4   encoder 1e-5")
        job.baseline = prior_stage(base, "p1", meta)
        job.baseline = job.baseline[job.baseline.model.str.startswith("sum_")]
        check(len(job.baseline) == 5, "missing Sum baseline checkpoints")
    if "p1" in args.stages:
        print("P1  P4 epoch 1 ->", early, "Sum / Mean   matched Shared CE")
        job.first_stats = prior_stage(base, "p4", meta)
        p4 = base / "p4"
        checks = read_json(p4 / "checks.json")
        check(
            checks["matched_rng"] and checks["global_step"] == 3500,
            "P4 requires the complete paired first epoch",
        )
        job.starts = {}
        for mode in ("sum", "mean"):
            arm = p4 / (mode + "_shared")
            run = read_json(arm / "training.json")
            path = arm / "epoch_0001.pt"
            params = run["params"]
            check(
                path.resolve() == path
                and path.is_file()
                and path.stat().st_size > 0
                and run["global_step"] == 3500
                and run["frozen_verified"]
                and run["origin"]["initial_parameters_sha256"] == job.initial
                and params["run_id"] == base.name
                and params["stage"] == "p4"
                and params["policy"] == "shared"
                and params["pooling"] == mode
                and params["epoch"] == 1
                and params["diagnostic_only"]
                and params["streams"] == read_json(p4 / "schedule.json")["streams"],
                f"incorrect P4 origin {path}",
            )
            job.starts[mode] = (path, run["sha256"][path.name], params)
    return job


def predictions(base, meta, includes):
    """Use the same historical candidates and optionally add new paired snapshots."""
    prior_stage(base, "p1", meta)
    entries = {}
    for tag in ("C5", "sum_0256", "mean_2048", "sum_3500", "mean_3500"):
        path = base / "p1" / tag / "reads.tsv"
        check(path.resolve() == path, "unsafe ablation table")
        entries[tag] = (path, tag, sha(path))
    for run in includes:
        check(run.resolve() == run, f"unsafe input run {run}")
        receipt = read_json(run / "complete.json")
        check(
            receipt["status"] == "complete"
            and receipt["ablation_sha256"] == sha(base / "complete.json")
            and not receipt["test_evaluated"]
            and any(s in receipt["stages"] for s in ("p0", "p1")),
            f"incompatible training result {run}",
        )
        for stage in ("p0", "p1"):
            if stage in receipt["stages"]:
                add_entries(entries, run, receipt["predictions"][stage], run.name + "/")
    return entries


def add_entries(entries, run, records, prefix=""):
    """Require fresh, local prediction files below the selected experiment."""
    for tag, record in records.items():
        path = run / record["path"]
        check(
            path.resolve() == path
            and path.is_relative_to(run)
            and path.is_file()
            and prefix + tag not in entries,
            f"unsafe or duplicated prediction {tag}",
        )
        entries[prefix + tag] = (path, tag, record["sha256"])


def main():
    """Run GPU stages in order and evaluate the resulting predictions on CPU."""
    args = options()
    paths, work, data = local_roots(args.config)
    results = work / paths.results_dir
    raw = paths.pod5_root
    roots = (PROJECT, data, *((raw.resolve(),) if raw else ()))
    base = safe(results / "v5b_status_ablation" / args.source, work, roots)
    meta = read_json(base / "complete.json")
    check(
        meta["status"] == "complete"
        and not meta["test_evaluated"]
        and "p1" in meta["stages"]
        and meta["settings"]["name"] == base.name,
        "expected completed validation-only ablation",
    )
    family = results / TrainingInputs.family
    out = safe(family / args.name, work, roots)
    check(not out.exists(), "choose a fresh --name")
    print("Ablation", base, "Output", out, sep="\n")
    job = None
    if args.stage != "p2":
        job = training_inputs(args, meta, base)
        check(job.out == out, "output root mismatch")
    entries = {}
    if "p2" in args.stages:
        entries = predictions(base, meta, [family / name for name in args.include])
        print("P2  raw / argmax /", args.thresholds, "archived tables", len(entries))
        if not args.run:
            report(entries, meta, args.thresholds, None)
    if not args.run:
        print("Dry run complete. No weights, signals or GPU loaded. No files written.")
        return
    check(
        job is None or re.fullmatch("[0-9]+", os.getenv("CUDA_VISIBLE_DEVICES", "")),
        "set GPU_ID to one physical GPU index",
    )
    info = {
        k: meta[k]
        for k in (
            "seed",
            "order",
            "label_source",
            "coordinates",
            "manifest_schema",
            "model",
            "model_source",
            "checkpoint_sha256",
            "loss",
            "lambda_basecall",
            "test_evaluated",
        )
    }
    info.update(
        started=utc(),
        git=git(PROJECT),
        bonito=git(PROJECT / "src/bonito"),
        python=sys.version,
        command=sys.argv,
        settings=vars(args),
        output=str(out),
        ablation=str(base),
        ablation_sha256=sha(base / "complete.json"),
        stages=args.stages,
        predictions={},
        code={f.name: sha(f) for f in [HERE / "run.sh", *HERE.glob("*.py")]},
    )
    out.mkdir(parents=True)
    stage = "setup"
    try:
        if job is not None:
            prepare_device(job, info)
            from continuation import train_stage
        for stage in args.stages:
            folder = out / stage
            folder.mkdir()
            start = utc()
            if stage == "p2":
                info["gate_inputs"] = {
                    k: dict(path=str(v[0]), sha256=v[2]) for k, v in entries.items()
                }
                report(entries, meta, args.thresholds, folder)
            else:
                records = train_stage(job, info, stage, folder)
                info["predictions"][stage] = records
                add_entries(entries, out, records)
            write_json(
                folder / "complete.json",
                dict(
                    **info,
                    stage=stage,
                    stage_started=start,
                    finished=utc(),
                    status="complete",
                    sha256={f.name: sha(f) for f in folder.glob("*.tsv")},
                ),
            )
            print(utc(), stage, "complete")
        write_json(
            out / "complete.json", dict(**info, finished=utc(), status="complete")
        )
        print(utc(), "Completed", out)
    except BaseException as exc:
        write_json(
            out / "failure.json",
            dict(
                **info, stage=stage, reason=str(exc), finished=utc(), status="failure"
            ),
        )
        raise


if __name__ == "__main__":
    main()

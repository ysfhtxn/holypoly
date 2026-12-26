"""P0–P5 frozen phase diagnostics for completed V5-C trajectory endpoints."""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from archives import PRIORITIES, lineage, provenance, validation, verified
from audit import intact, setup
from cohort import NT, PROJECT, check, local_roots, read_json, sha
from main import parent
from measures import save_table
from mechanism import utc
from mechanism_inputs import NAME
from phase_metrics import HALF_ATOL, SHIFTS, duration_controls, units
from physics import cache_size
from probe import checked
from quick import FIELDS
from run import write_json
from stages import probe_inputs
from tracking import STEPS

from holypoly.core.config import ConfigError
from holypoly.training.v5b_sampling import fingerprint

HERE = Path(__file__).resolve().parent


def options():
    """Allow a single stage or one shared replay, with explicit execution."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", choices=("all", *PRIORITIES), type=str.lower)
    parser.add_argument(
        "--source", required=True, help="completed trajectory train name"
    )
    parser.add_argument("--name", required=True)
    local = Path("configs/local.yaml")
    parser.add_argument(
        "--config",
        type=Path,
        default=local if local.is_file() else Path("configs/default.yaml"),
    )
    parser.add_argument(
        "--smoke", action="store_true", help="two batches, same full checkpoints"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if not all(NAME.fullmatch(v) for v in (args.name, args.source)):
        parser.error("invalid source or name")
    return args


def select_panel(full, original, plan, smoke):
    """Add two original batches per short length without selecting on predictions."""
    batch = plan["batch"]
    width = plan["settings"]["chunk_size_samples"]
    stride = plan["model_config"]["poly_stride"]
    check(
        stride == 6 and width % (2 * stride) == 0,
        "unexpected Bonito v5 stride or width",
    )
    n = full.chunk_end_sample - full.chunk_start_sample
    supported = (
        (full.chunk_start_sample >= max(SHIFTS))
        & (n + max(SHIFTS) <= width)
        & (full.valid_frames >= 4)
        & (full.valid_frames == (n + stride - 1) // stride)
    )
    check(
        original.index.equals(intact(full, original.index, batch).index)
        and len(original) % batch == 0
        and supported.loc[original.index].all(),
        "unsupported original panel or incomplete batches",
    )
    rng = np.random.default_rng(plan["training_seed"])
    ids = list(original.index)
    for nt in (0, 20, 40):
        eligible = (supported & full[NT].eq(nt)).to_numpy()
        blocks = eligible[: len(full) // batch * batch].reshape(-1, batch).all(axis=1)
        pool = np.flatnonzero(blocks)
        check(len(pool) >= 2, f"need two full batches at {nt} nt")
        for i in rng.choice(pool, 2, replace=False):
            ids.extend(full.index[i * batch : (i + 1) * batch])
    panel = intact(full, ids, batch).copy()
    check(
        len(panel) == len(ids) and set(panel[NT]) == {0, 20, 40, 60, 80, 100, 150},
        "incomplete or overlapping validation batches",
    )
    if smoke:
        panel = pd.concat([panel[panel[NT] == nt].head(batch) for nt in (0, 150)])
        check(
            len(panel) == 2 * batch
            and panel.index.equals(intact(full, panel.index, batch).index),
            "incomplete smoke panel",
        )
    return panel.assign(nt_per_unit=units(panel, plan["model_config"]))


def prepare(args):
    """Check lineage, output safety and validation batches without opening weights."""
    paths, work, data = local_roots(args.config)
    results = work / paths.results_dir
    out = results / HERE.name / args.name
    deny = [PROJECT, data, work / "inputs", work / "metadata", work / "models"]
    if paths.pod5_root:
        deny.append(paths.pod5_root.resolve())
    check(
        out.resolve() == out
        and out.is_relative_to(work)
        and not any(out.is_relative_to(p) for p in deny),
        "unsafe output",
    )
    check(
        not out.exists() and not out.is_symlink(), f"use a fresh --name, {out} exists"
    )
    source, receipt = parent(results, "v5c_trajectory", args.source)
    old = read_json(checked(source, "plan.json", receipt))
    chain = lineage(results, old["sources"]["cap"]["source"])
    plan = chain["cap"][2]["input_plan"]
    check(
        provenance(chain) == old["sources"]
        and old["input_plan"] == plan
        and not old["test_evaluated"]
        and not out.is_relative_to(Path(plan["raw_root"]).resolve()),
        "different or unsafe source",
    )
    panel, _, refs = validation(chain)
    gpu = args.stage != "p5"
    # Use trajectory's four-checkpoint / table-only validation contracts. Both
    # require full training weights even if this replay uses just two batches.
    job = SimpleNamespace(
        source=source,
        receipt=receipt,
        old=old,
        plan=plan,
        panel=panel,
        full=refs[0][FIELDS],
        stages=("p3",) if gpu else ("p4",),
        steps=STEPS[-1],
        smoke=False,
        out=out,
    )
    probe_inputs(job)
    job.stages = PRIORITIES if args.stage == "all" else (args.stage,)
    job.smoke = args.smoke
    if gpu:
        job.panel = select_panel(job.full, panel, plan, args.smoke)
        job.src = chain["length_limits"][0]
        job.entries = read_json(verified(chain, "length_limits", "signals.json"))[
            "entries"
        ]
        weights = sum((source / tag / "final.pt").stat().st_size for tag in job.tags)
        print(
            "Archive MiB",
            cache_size(job.src, job.entries),
            "weights MiB",
            round(weights / 2**20, 1),
        )
        print("Panel", len(job.panel), job.panel.groupby(NT).size().to_dict())
    else:
        job.panel = job.full.iloc[:0]
    if "p5" in job.stages:
        job.controls = duration_controls(job.scores, plan["model_config"])
        print(
            job.controls["p5_summary"][
                [
                    "model",
                    "n",
                    "half_matches",
                    "floor_abs_nt",
                    "floor_r2",
                    "max_rebuild_abs_nt",
                ]
            ].to_string(index=False)
        )
    print("Stages", job.stages, "output", out)
    return job


def execute(args, job):
    """Write a new external run, publishing a receipt only after all stages."""
    gpu = os.getenv("CUDA_VISIBLE_DEVICES", "")
    check(
        not job.tags or re.fullmatch("[0-9]+", gpu),
        "export GPU_ID as a single physical index",
    )
    out = job.out
    out.mkdir(parents=True)
    try:
        record = dict(
            started=utc(),
            command=sys.argv,
            options=vars(args),
            config_sha256=sha(args.config),
            source=job.source,
            source_sha256=sha(job.source / "complete.json"),
            sources=job.old["sources"],
            input_plan=job.plan,
            controls=job.old["controls"],
            steps=job.steps,
            seed=job.plan["training_seed"],
            validation_order=fingerprint(job.full.index),
            panel_order=fingerprint(job.panel.index),
            panel_n=len(job.panel),
            validation_n=len(job.full),
            shifts_samples=SHIFTS,
            half_atol=HALF_ATOL,
            stages=job.stages,
            smoke=job.smoke,
            test_evaluated=False,
            git=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            bonito=subprocess.check_output(
                ["git", "-C", "src/bonito", "rev-parse", "HEAD"], text=True
            ).strip(),
            code={
                p.name: sha(p)
                for p in HERE.iterdir()
                if p.suffix in (".py", ".sh", ".html")
            },
            python=sys.version,
            numpy=np.__version__,
            pandas=pd.__version__,
        )
        device = setup(out, job.plan, record, gpu) if job.tags else None
        write_json(out / "plan.json", record)
        if "p5" in job.stages:
            for key, frame in job.controls.items():
                save_table(frame, out / f"{key}.tsv")
        if job.tags:
            from phase_replay import replay

            save_table(job.panel.reset_index(), out / "panel.tsv")
            replay(job, device)
        hashes = {p.name: sha(p) for p in out.iterdir() if p.is_file()}
        check(all(s + "_summary.tsv" in hashes for s in job.stages), "missing stage")
        write_json(
            out / "complete.json",
            dict(
                status="complete",
                finished=utc(),
                smoke=job.smoke,
                stages=job.stages,
                test_evaluated=False,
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
    args = options()
    try:
        job = prepare(args)
        if args.run:
            execute(args, job)
        else:
            print("Preflight only. No signals, manifests, weights, GPU or output.")
    except (ConfigError, FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

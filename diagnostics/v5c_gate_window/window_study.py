"""V5-C stage II. Analyze the paired archive and replay its four fixed endpoints."""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from archives import read_long
from audit import intact, setup
from cohort import LABEL, NT, PROJECT, check, local_roots, read_json, sha, table
from controls import specs
from insertions import DOSES, GRID, PREFIX
from main import parent
from measures import save_table
from mechanism import utc
from mechanism_inputs import NAME
from physics import cache_size
from probe import checked
from repeat_probe import DONOR_FRAMES
from run import write_json
from tracking import STEPS, TAGS
from window_metrics import BIN, ID, distance_curve, publish, trajectory_tables

from holypoly.core.config import ConfigError
from holypoly.training.v5b_sampling import fingerprint

HERE = Path(__file__).resolve().parent
GROUP = "v5c_prefix_suppression"
CPU = ("p0", "p4")
GPU = ("p1", "p2", "p3", "p5")
ALL = tuple(sorted(CPU + GPU))
ARMS = tuple((tag, mode) for tag in ("c2", "c5") for mode in ("tuned", "frozen"))


def options():
    """Require two explicit completed source runs and opt in separately to execution."""
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("stage", type=str.lower, choices=("all", "cpu", "gpu", *ALL))
    for field in ("probe", "trace", "name"):
        p.add_argument("--" + field, required=True)
    local = Path("configs/local.yaml")
    p.add_argument(
        "--config",
        type=Path,
        default=local if local.is_file() else Path("configs/default.yaml"),
    )
    p.add_argument("--smoke", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = p.parse_args()
    if not all(NAME.fullmatch(s) for s in (args.name, args.trace, args.probe)):
        p.error("invalid input or output name")
    return args


def previous(results, name, stages, tags):
    """Reject smoke runs and uncertified inputs before touching any checkpoint."""
    root, done = parent(results, GROUP, name)
    meta = read_json(checked(root, "plan.json", done))
    panel = table(checked(root, "panel.tsv", done))
    check(
        not done["smoke"]
        and not meta["smoke"]
        and not meta["test_evaluated"]
        and not meta["input_plan"]["test_evaluated"]
        and done["stages"] == meta["stages"] == list(stages)
        and meta["panel_order"] == fingerprint(panel.index)
        and len(panel) == meta["panel_n"]
        and panel.label_source.eq(LABEL).all()
        and meta["controls"] == specs(tags)
        and meta["steps"] == STEPS[-1]
        and meta["copies"] == list(DOSES)
        and meta["donor_frames"] == DONOR_FRAMES
        and meta["prefix_frames"] == PREFIX,
        f"need a completed stage I {stages} run",
    )
    return root, done, meta, panel


def verified_trace(root, receipt, meta, panel):
    """Verify all paired measurements and marginal increments from the same read."""
    cfg = read_json(checked(root, "training_config.json", receipt))
    trace = read_long(checked(root, "p5_reads.tsv", receipt))
    keys = ["model", "encoder", "step", ID]
    check(
        cfg["unfreeze_last_layers"] == {"tuned": 1, "frozen": 0}
        and cfg["observations"] == meta["observations"] == list(STEPS)
        and set(zip(trace.model, trace.encoder, strict=True)) == set(ARMS)
        and set(trace.step) == set(STEPS)
        and set(trace.copies) == set(DOSES)
        and set(trace[ID]) == set(panel.index)
        and len(trace) == len(ARMS) * len(panel) * len(STEPS) * 2
        and not trace.duplicated([*keys, "copies"]).any()
        and trace[NT].eq(trace[ID].map(panel[NT])).all()
        and np.allclose(
            trace.delta_nt,
            trace.inserted_nt + trace.prefix_delta_nt + trace.suffix_delta_nt,
            atol=0.01,
            rtol=0,
        ),
        "invalid trajectory grid",
    )
    ordered = trace.sort_values([*keys, "copies"])
    low, high = (ordered[ordered.copies.eq(n)].set_index(keys) for n in DOSES)
    check(
        low.index.equals(high.index)
        and (low.native_nt == high.native_nt).all()
        and np.allclose(
            high.step_delta_nt, high.predicted_nt - low.predicted_nt, atol=1e-5, rtol=0
        )
        and np.allclose(
            high.marginal_response, 2 * high.response - low.response, atol=1e-6, rtol=0
        ),
        "trajectory pairing mismatch",
    )
    return trace


def prepare(args):
    """Validate archive lineage, common ordered batches and external paths."""
    paths, work, data = local_roots(args.config)
    results = work / paths.results_dir
    stages = {"cpu": CPU, "gpu": GPU, "all": ALL}.get(args.stage, (args.stage,))
    probe, prior, info, full = previous(results, args.probe, ALL[:-1], TAGS)
    root, receipt, meta, panel = previous(results, args.trace, ("p5",), ("c2", "c5"))
    plan = meta["input_plan"]
    batch = plan["batch"]
    check(
        info["source_sha256"] == meta["source_sha256"]
        and info["input_plan"] == plan
        and info["seed"] == meta["seed"] == plan["training_seed"]
        and plan["model_config"]["poly_stride"] == GRID
        and not plan["model_config"]["use_exit_bias"]
        and plan["coordinates"] == "raw sample [start,end)"
        and len(panel) % batch == 0
        and intact(full, panel.index, batch).equals(panel)
        and full.center.mod(2 * GRID).eq(0).all()
        and full.original_samples.eq(
            full.chunk_end_sample - full.chunk_start_sample
        ).all()
        and np.allclose(
            full.nt_per_unit,
            GRID / full.s_local.clip(*plan["model_config"]["s_local_clamp"]),
        ),
        "different closure, batches or scaling",
    )
    out = results / HERE.name / args.name
    deny = [
        PROJECT,
        data,
        Path(plan["raw_root"]).resolve(),
        work / "inputs",
        work / "models",
        work / "metadata",
    ]
    if paths.pod5_root:
        deny.append(paths.pod5_root.resolve())
    check(
        out.resolve() == out
        and out.is_relative_to(work)
        and not any(out.is_relative_to(a) for a in deny),
        "unsafe output",
    )
    check(not out.exists() and not out.is_symlink(), f"use a fresh name: {out}")
    trace = verified_trace(root, receipt, meta, panel)
    if args.smoke:
        panel = panel.loc[panel[NT].eq(150)].head(batch)
        check(
            len(panel) == batch and intact(full, panel.index, batch).equals(panel),
            "need intact smoke batch",
        )
        full = panel
        trace = trace[trace[ID].isin(panel.index)]
    job = SimpleNamespace(
        meta=meta,
        plan=plan,
        probe=probe,
        prior=prior,
        trace_root=root,
        receipt=receipt,
        out=out,
        full=full,
        trace=trace,
        panel=panel,
        stages=stages,
        arms=ARMS,
        smoke=args.smoke,
        gpu=bool(set(stages).intersection(GPU)),
    )
    print(
        "Stages",
        stages,
        "P0 panel",
        len(full),
        "trajectory panel",
        len(panel),
        "observations",
        len(STEPS),
        "paired rows",
        len(trace),
    )
    if "p0" in stages:
        key = "p0_frames.tsv"
        check(
            key in prior["sha256"]
            and (probe / key).is_file()
            and (probe / key).resolve() == probe / key,
            "missing phase I frame table",
        )
    if job.gpu:
        closure, done = parent(
            results, "v5c_gate_closure", meta["source"], meta["source_sha256"]
        )
        link = read_json(checked(closure, "plan.json", done))["sources"][
            "length_limits"
        ]
        src, rc = parent(results, "v5b_length_limits", link["source"], link["sha256"])
        job.src = src
        job.entries = read_json(checked(src, "signals.json", rc))["entries"]
        weights = []
        for tag, mode in ARMS:
            key = f"{tag}_{mode}/final.pt"
            path = root / key
            check(
                key in receipt["sha256"] and path.resolve() == path and path.is_file(),
                f"missing final checkpoint {key}",
            )
            weights.append(path.stat().st_size)
        print(
            "Frozen inference only, cache MiB",
            cache_size(src, job.entries),
            "weights MiB",
            round(sum(weights) / 2**20, 1),
        )
    print("Output", out)
    return job


def run_distance(job):
    """Use retained original frames only. Do not count synthetic frames as samples."""
    f = read_long(checked(job.probe, "p0_frames.tsv", job.prior))
    if job.smoke:
        f = f[f[ID].isin(job.full.index)]
    check(
        set(f.model) == set(TAGS)
        and set(f.copies) == set(DOSES)
        and len(f) == len(TAGS) * len(DOSES) * job.full.valid_frames.sum(),
        "missing retained frames",
    )
    publish(job.out, "p0", *distance_curve(f, job.full))


def execute(args, job):
    """Create a fresh external result and certify only after every requested test."""
    gpu = os.getenv("CUDA_VISIBLE_DEVICES", "")
    if job.gpu:
        check(re.fullmatch("[0-9]+", gpu), "export GPU_ID as one physical GPU index")
    out = job.out
    out.mkdir(parents=True)
    try:
        record = dict(
            started=utc(),
            stages=job.stages,
            smoke=args.smoke,
            command=sys.argv,
            options=vars(args),
            config_sha256=sha(args.config),
            probe=job.probe,
            trace=job.trace_root,
            probe_sha256=sha(job.probe / "complete.json"),
            trace_sha256=sha(job.trace_root / "complete.json"),
            seed=job.meta["seed"],
            input_plan=job.plan,
            training=False,
            test_evaluated=False,
            arms=job.arms,
            observations=STEPS,
            bin_frames=BIN,
            panel_n=len(job.panel),
            p0_panel_n=len(job.full),
            panel_order=fingerprint(job.panel.index),
            copies=DOSES,
            source_controls=job.meta["controls"],
            python=sys.version,
            pandas=pd.__version__,
            numpy=np.__version__,
            git=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            bonito=subprocess.check_output(
                ["git", "-C", "src/bonito", "rev-parse", "HEAD"], text=True
            ).strip(),
            code={p.name: sha(p) for p in HERE.iterdir() if p.suffix in (".py", ".sh")},
        )
        if job.gpu:
            device = setup(out, job.plan, record, gpu)
        write_json(out / "plan.json", record)
        save_table(job.panel.reset_index(), out / "panel.tsv")
        if "p0" in job.stages:
            run_distance(job)
        if "p4" in job.stages:
            trajectory_tables(out, job.trace, job.panel)
        if job.gpu:
            from window_replay import replay

            replay(job, device)
        files = {p.name: sha(p) for p in out.iterdir() if p.is_file()}
        check(
            all(f"{key}_summary.tsv" in files for key in job.stages), "missing output"
        )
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
            execute(args, job)
        else:
            print("Preflight only. No signal, manifest, weight, GPU or output.")
    except (ValueError, ConfigError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc

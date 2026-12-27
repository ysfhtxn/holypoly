"""Stage III: paired background edits and archived Gate/length audits."""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from audit import intact, setup
from cohort import NT, PROJECT, check, local_roots, read_json, sha, table
from insertions import GRID
from main import parent
from measures import save_table
from mechanism import utc
from mechanism_inputs import NAME
from physics import cache_size
from platforms import BACKGROUND
from probe import checked
from quick import FIELDS
from run import write_json
from window_study import ALL, ARMS, previous, verified_trace

from holypoly.core.config import ConfigError
from holypoly.training.v5b_sampling import fingerprint

HERE = Path(__file__).resolve().parent
GPU = ALL[:3]
CPU = ALL[3:]
TAGS = ("c2", "c5")
BLOCK = BACKGROUND * GRID


def options():
    """Keep the six stages independent and require explicit execution."""
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("stage", choices=("all", "cpu", "gpu", *ALL), type=str.lower)
    p.add_argument("--source", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument(
        "--include-frozen",
        action="store_true",
        help="also replay the two frozen-encoder controls in P0–P2",
    )
    p.add_argument(
        "--top", type=int, default=10, help="C5 positive-bias examples in P4"
    )
    local = Path("configs/local.yaml")
    p.add_argument(
        "--config",
        type=Path,
        default=local if local.is_file() else Path("configs/default.yaml"),
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = p.parse_args()
    if not NAME.fullmatch(args.name) or not NAME.fullmatch(args.source) or args.top < 1:
        p.error("use simple run names and positive --top")
    return args


def donor_start(row):
    """Center a 96-frame edit inside the span on the 12-sample grid."""
    start = row.chunk_start_sample
    left, right = max(
        json.loads(row.matching_spans), key=lambda span: span[1] - span[0]
    )
    pair = 2 * GRID
    lo = ((left - start + pair - 1) // pair) * pair
    hi = ((right - start - BLOCK) // pair) * pair
    check(0 <= lo <= hi <= row.original_samples - BLOCK, "no centered 96-frame window")
    return lo + ((hi - lo) // (2 * pair)) * pair


def inputs_for_replay(job, ancestor):
    """Check reference-head support before reading signal."""
    root, receipt = ancestor("gate_transfer")
    info = read_json(checked(root, "plan.json", receipt))
    sources = table(checked(root, "panel.tsv", receipt))
    check(
        not info["smoke"]
        and info["input_plan"] == job.plan
        and fingerprint(sources.index) == info["panel_order"]
        and job.panel.index.isin(sources.index).all(),
        "wrong background archive",
    )
    ref = sources.loc[job.panel.index]
    panel = job.panel
    check(
        ref[FIELDS + ["matching_spans"]].equals(panel[FIELDS + ["matching_spans"]])
        and ref.p3_reason.fillna("").eq("").all()
        and ref.head_start_sample.ge(0).all()
        and (ref.head_start_sample + BLOCK <= panel.chunk_start_sample).all()
        and (
            panel.original_samples + BLOCK <= job.plan["settings"]["chunk_size_samples"]
        ).all(),
        "unpaired, missing or overlapping reference-head controls",
    )
    job.panel = panel.join(ref[["head_start_sample"]]).assign(
        p3_reason="", edit_start=[donor_start(r) for r in panel.itertuples()]
    )
    job.src, rc = ancestor("length_limits")
    job.entries = read_json(checked(job.src, "signals.json", rc))["entries"]
    weights = []
    for tag, mode in job.arms:
        key = f"{tag}_{mode}/final.pt"
        path = job.trace_root / key
        check(
            key in job.receipt["sha256"] and path.resolve() == path and path.is_file(),
            f"missing endpoint {path}",
        )
        weights.append(path.stat().st_size)
    print(
        "Reference heads and central edits",
        len(panel),
        "arms",
        job.arms,
        "cache MiB",
        cache_size(job.src, job.entries),
        "weights MiB",
        round(sum(weights) / 2**20, 1),
    )


def prepare(args):
    """Verify the stage II receipt, ancestors and validation batches."""
    paths, work, data = local_roots(args.config)
    results = work / paths.results_dir
    stages = {"all": ALL, "cpu": CPU, "gpu": GPU}.get(args.stage, (args.stage,))
    root, done = parent(results, "v5c_gate_window", args.source)
    old = read_json(checked(root, "plan.json", done))
    check(
        not old["smoke"]
        and not done["smoke"]
        and not old["training"]
        and done["stages"] == old["stages"] == list(ALL)
        and old["arms"] == [list(x) for x in ARMS],
        "use a completed full stage II all run",
    )
    folder, receipt, meta, panel = previous(
        results, Path(old["trace"]).name, ("p5",), TAGS
    )
    plan = meta["input_plan"]
    check(
        sha(folder / "complete.json") == old["trace_sha256"]
        and old["input_plan"] == plan
        and old["panel_order"] == meta["panel_order"]
        and table(checked(root, "panel.tsv", done)).equals(panel)
        and plan["model_config"]["poly_stride"] == GRID
        and not plan["model_config"]["use_exit_bias"]
        and plan["coordinates"] == "raw sample [start,end)",
        "incompatible validation panel or integral",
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
        and not any(out.is_relative_to(p) for p in deny),
        "unsafe output",
    )
    check(not out.exists() and not out.is_symlink(), f"use a fresh --name: {out}")
    cl, rc = parent(results, "v5c_gate_closure", meta["source"], meta["source_sha256"])
    prior = read_json(checked(cl, "plan.json", rc))
    check(prior["input_plan"] == plan and not prior["smoke"], "changed closure")

    def ancestor(key):
        """Follow portable, hash-checked run links."""
        link = prior["sources"][key]
        return parent(results, "v5b_" + key, link["source"], link["sha256"])

    trace = verified_trace(folder, receipt, meta, panel)
    batch = plan["batch"]
    if args.smoke:
        selected = panel[panel[NT].eq(150)].head(batch)
        check(
            len(selected) == batch
            and selected.equals(intact(panel, selected.index, batch)),
            "smoke needs one intact batch",
        )
        panel = selected
    trace = trace[trace.read_id.isin(panel.index)]
    job = SimpleNamespace(
        root=root,
        source_hash=sha(root / "complete.json"),
        trace_root=folder,
        receipt=receipt,
        meta=meta,
        plan=plan,
        panel=panel,
        trace=trace,
        out=out,
        stages=stages,
        smoke=args.smoke,
        top=args.top,
        cl=cl,
        rc=rc,
        arms=tuple(k for k in ARMS if args.include_frozen or k[1] == "tuned"),
        gpu=bool(set(stages) & set(GPU)),
        cpu=bool(set(stages) & set(CPU)),
    )
    print("Stages", stages, "window", root.name, "paired validation", len(panel))
    if job.gpu:
        inputs_for_replay(job, ancestor)
    if job.cpu:
        job.phase, job.phase_done = parent(
            results, "v5c_gate_phase", prior["source"], prior["source_sha256"]
        )
        job.phase_meta = read_json(checked(job.phase, "plan.json", job.phase_done))
        job.frame_panel = table(checked(cl, "panel.tsv", rc))
        check(
            job.phase_meta["input_plan"] == plan
            and fingerprint(job.frame_panel.index) == prior["panel_order"]
            and job.frame_panel.loc[panel.index, FIELDS].equals(panel[FIELDS]),
            "phase panel drift",
        )
        if "p4" in stages:
            job.qc, job.qc_done = ancestor("length_mechanism")
        if args.smoke:
            job.frame_panel = job.frame_panel.loc[panel.index]
        print(
            "Archived frames panel",
            len(job.frame_panel),
            "P4 validation" if "p4" in stages else "",
            (len(panel) if args.smoke else job.phase_meta["validation_n"])
            if "p4" in stages
            else "",
        )
    print("Output", out)
    return job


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
            source=job.root,
            trace=job.trace_root,
            source_sha256=job.source_hash,
            trace_sha256=sha(job.trace_root / "complete.json"),
            seed=job.meta["seed"],
            input_plan=job.plan,
            training=False,
            test_evaluated=False,
            arms=job.arms,
            background_frames=BACKGROUND,
            phase_panel_n=len(job.frame_panel) if job.cpu else 0,
            panel_n=len(job.panel),
            top=job.top,
            panel_order=fingerprint(job.panel.index),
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
        if job.cpu:
            from specificity_audit import audits

            audits(job)
        if job.gpu:
            from background_edits import replay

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

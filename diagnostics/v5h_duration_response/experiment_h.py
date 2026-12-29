"""V5-H. Fixed D4 validation probes and archive-only speed and status audits."""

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
from cohort import FILE, LABEL, NT, PROJECT, check, local_roots, read_json, sha, table
from experiment_g import bind
from g_metrics import GRID, SIZE
from h_audit import consistency, timing
from main import parent
from measures import save_table
from mechanism import utc
from mechanism_inputs import NAME
from probe import checked
from run import write_json

from holypoly.core.config import ConfigError
from holypoly.training.v5b_sampling import fingerprint

HERE = Path(__file__).resolve().parent
# Map probes to V5-G's verified input requirements (donors or center insertions).
INPUTS = {"p0": "p0", "p1": "p2", "p2": "p4", "p3": "p3"}


def options():
    """Accept single stages, all six, or both table-only analyses."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", type=str.lower, choices=("all", "cpu", *PRIORITIES))
    parser.add_argument("--source", required=True, help="completed V5-G all run name")
    parser.add_argument("--name", required=True)
    local = Path("configs/local.yaml")
    parser.add_argument(
        "--config",
        type=Path,
        default=local if local.is_file() else Path("configs/default.yaml"),
    )
    parser.add_argument("--smoke", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not all(NAME.fullmatch(v) for v in (args.name, args.source)):
        parser.error("use simple run names")
    stages = {"all": PRIORITIES, "cpu": ("p4", "p5")}.get(args.stage, (args.stage,))
    if args.smoke and not set(stages).intersection(INPUTS):
        parser.error("P4 and P5 always use the complete validation tables on CPU")
    return args, stages


def archive(results, group, name, digest=None):
    """Require complete, validation-only G, F and E sources with checked plans."""
    root, done = parent(results, group, name, digest)
    meta = read_json(checked(root, "plan.json", done))
    check(
        all(
            not item["training"]
            and not item["test_evaluated"]
            and not item["smoke"]
            and item["stages"] == list(PRIORITIES)
            for item in (meta, done)
        ),
        f"need a complete {group} all run",
    )
    return root, done, meta


def gpu_inputs(job, results, done, folder, receipt, f, smoke):
    """Reuse V5-G's preflight for native D4 batches and check matched controls."""
    tmp = SimpleNamespace(
        source=folder,
        meta=f,
        plan=job.plan,
        e=job.e,
        head=job.head,
        endpoints=job.endpoints,
        stages=tuple(INPUTS[s] for s in job.stages if s in INPUTS),
    )
    bind(tmp, results, receipt, smoke)
    for field in (
        "panel",
        "root",
        "old",
        "cache",
        "entries",
        "receipt",
        "cuts",
        "center",
    ):
        if hasattr(tmp, field):
            setattr(job, field, getattr(tmp, field))
    prior = table(checked(job.source, "panel.tsv", done))
    keys = [NT, FILE, "position", "left", "right", "samples", "s_local", "predicted_nt"]
    if set(job.stages) & {"p0", "p1"}:
        keys += ["supported", "head_start", "donor_end"]
    check(
        fingerprint(prior.index) == job.meta["panel_order"] == f["panel_order"]
        and job.panel[keys].equals(prior.loc[job.panel.index, keys])
        and job.plan["settings"]["chunk_size_samples"] >= 384 * GRID,
        "V5-G panel or donor alignment changed",
    )
    # Use only direct predictions as replay anchors, independent of P2 units.
    if "p1" in job.stages:
        rows = read_long(checked(job.source, "p2_reads.tsv", done))
        job.flanks = rows.set_index(["read_id", "added_samples", "arm"])
        check(job.flanks.index.is_unique, "duplicate V5-G background control")
    if set(job.stages) & {"p2", "p3"}:
        rows = read_long(checked(job.source, "p4_reads.tsv", done))
        job.layers = rows.set_index(["read_id", "layer", "arm"])
        check(job.layers.index.is_unique, "duplicate V5-G layer control")


def prepare(args, stages):
    """Verify the archive chain and compute CPU checks without loading signals."""
    started = utc()
    paths, work, data = local_roots(args.config)
    results = work / paths.results_dir
    source, done, meta = archive(results, "v5g_duration_controls", args.source)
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
    folder, receipt, f = archive(
        results, "v5f_length_saturation", meta["source"], meta["source_sha256"]
    )
    _, _, e = archive(results, "v5e_gate_mechanism", f["source"], f["source_sha256"])
    check(
        meta["parent_sha256"] == f["source_sha256"]
        and f["parent_sha256"] == e["source_sha256"]
        and not plan["test_evaluated"]
        and meta["head"] == dict(plan["model_config"], rate_beta=0.0)
        and not meta["head"]["use_exit_bias"]
        and meta["head"]["poly_stride"] == GRID
        and all(
            v["input_plan"] == plan
            and v["head"] == meta["head"]
            and v["label_source"] == plan["label_source"] == LABEL
            and v["seed"] == plan["training_seed"]
            and v["endpoints"]["d4"] == meta["endpoints"]["d4"]
            for v in (meta, f, e)
        ),
        "inconsistent G/F/E validation plans or endpoints",
    )
    job = SimpleNamespace(
        started=started,
        source=source,
        source_hash=sha(source / "complete.json"),
        out=out,
        stages=stages,
        meta=meta,
        e=e,
        head=meta["head"],
        plan=plan,
        endpoints=meta["endpoints"],
        models=("d4",) if set(stages).intersection(INPUTS) else (),
        tables={},
    )
    print("V5-H", stages, "output", out)
    if job.models:
        gpu_inputs(job, results, done, folder, receipt, f, args.smoke)
    if set(stages) & {"p4", "p5"}:
        scores = table(checked(source, "p5_reads.tsv", done))
        check(
            fingerprint(scores.index) == plan["order"]
            and len(scores) == plan["selected"]
            and scores.focus.sum() == meta["focus_n"] == 199
            and scores.loc[scores.focus, NT].eq(150).all()
            and scores.label_source.eq(LABEL).all()
            and scores.model.eq("d4").all()
            and scores.alpha.gt(0).all()
            and scores.alpha.nunique() == 1
            and np.allclose(
                scores.s_local.clip(*job.head["s_local_clamp"]), scores.s_used
            )
            and np.allclose(
                scores.gate_sum * GRID * scores.alpha / scores.s_used,
                scores.predicted_nt,
                rtol=0,
                atol=0.01,
            ),
            "invalid D4 validation table",
        )
        if "p4" in stages:
            cases = table(checked(folder, "p4_reads.tsv", receipt))
            job.tables.update(timing(scores, cases, job.head))
            print(
                "P4",
                len(cases),
                "150 nt records",
                job.tables["p4_reads"].cohort.value_counts().to_dict(),
            )
        if "p5" in stages:
            root, rc = parent(results, "v5d_controls", e["source"], e["source_sha256"])
            ref = table(checked(root, "d4/combined.tsv", rc))
            job.tables.update(consistency(scores, ref))
            print("P5", len(ref), "validation records")
    return job


def execute(job, args):
    """Publish each requested read table and its summary under a fresh name."""
    gpu = os.getenv("CUDA_VISIBLE_DEVICES", "")
    check(not job.models or re.fullmatch("[0-9]+", gpu), "export one physical GPU_ID")
    out = job.out
    out.mkdir(parents=True)
    try:
        record = dict(
            started=job.started,
            options=vars(args),
            command=sys.argv,
            config_sha256=sha(args.config),
            source=job.source,
            source_sha256=job.source_hash,
            stages=job.stages,
            smoke=args.smoke,
            input_plan=job.plan,
            head=job.head,
            endpoints=job.endpoints,
            training=False,
            test_evaluated=False,
            label_source=LABEL,
            seed=job.meta["seed"],
            models=job.models,
            focus_n=job.meta["focus_n"],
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
                str(p.relative_to(PROJECT)): sha(p)
                for directory in (HERE, HERE.parent / "v5g_duration_controls")
                for p in directory.iterdir()
                if p.suffix in (".py", ".sh")
            },
        )
        if job.models:
            device = setup(out, job.plan, record, gpu)
            from h_replay import design, replay

            job.grid = design(job.meta["seed"])
            record.update(
                panel_order=fingerprint(job.panel.index),
                panel_n=len(job.panel),
                cache=job.cache,
                grid=job.grid,
                donor_samples=SIZE,
            )
            save_table(job.panel.reset_index(), out / "panel.tsv")
        write_json(out / "plan.json", record)
        tables = job.tables.copy()
        if job.models:
            tables.update(replay(job, device))
        check(
            all(
                len(tables[f"{s}_{k}"])
                for s in job.stages
                for k in ("reads", "summary")
            ),
            "empty priority table",
        )
        for name, frame in tables.items():
            save_table(frame, out / f"{name}.tsv")
        write_json(
            out / "complete.json",
            dict(
                status="complete",
                finished=utc(),
                stages=job.stages,
                smoke=args.smoke,
                test_evaluated=False,
                training=False,
                sha256={p.name: sha(p) for p in out.iterdir() if p.is_file()},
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
            print("Preflight only. No signals, manifests, GPU, weights or writes.")
    except (ConfigError, ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc

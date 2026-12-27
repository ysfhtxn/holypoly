"""V5-C VI. Frozen saturation and matched zero-label diagnostics."""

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
from duration_study import prepare_gpu
from duration_tables import MODELS
from main import parent
from mechanism import utc
from mechanism_inputs import NAME
from probe import checked
from run import write_json
from window_metrics import ID

from holypoly.core.config import ConfigError
from holypoly.training.v5b_sampling import fingerprint

HERE = Path(__file__).resolve().parent
LONG = PRIORITIES[:4]
PAIRED = PRIORITIES[4:]
N_PAIRS = 64


def options():
    """Require opt-in execution, a completed stage V source and fresh output."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "stage", type=str.lower, choices=(*PRIORITIES, "all", "long", "pairs")
    )
    parser.add_argument("--source", required=True)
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
    if not all(NAME.fullmatch(x) for x in (args.name, args.source)):
        parser.error("use simple --name and --source")
    return args


def validation(results, root, done, meta):
    """Join the verified timing table to both stage V endpoints by validation ID."""
    plan = meta["input_plan"]
    qc, receipt = parent(
        results, "v5b_length_mechanism", plan["output"], meta["timing_sha256"]
    )
    fields = [NT, "s_local", "valid_frames", "sample_rate_hz", "label_source"]
    full = pd.read_csv(
        checked(qc, "08_summary/read_decomposition.tsv", receipt),
        sep="\t",
        usecols=[ID, FILE, "split", "chunk_start_sample", "chunk_end_sample", *fields],
        float_precision="round_trip",
        dtype={ID: str, FILE: str},
    ).set_index(ID)
    full["samples"] = full.chunk_end_sample - full.chunk_start_sample
    scores = read_long(checked(root, "p5_reads.tsv", done))
    check(
        full.index.is_unique
        and full.split.eq("validation").all()
        and full.label_source.eq(LABEL).all()
        and fingerprint(full.index) == plan["order"]
        and len(full) == meta["validation_n"] == plan["selected"]
        and len(scores) == len(full) * len(MODELS),
        "changed validation source",
    )
    for tag in MODELS:
        arm = scores[scores.model.eq(tag)].set_index(ID)
        check(
            arm[[*fields, "samples"]].equals(full[[*fields, "samples"]]),
            "changed stage V scores",
        )
        for field in ("predicted_nt", "status", "gate_frames"):
            full[tag + "_" + field] = arm[field]
    return full


def select_pairs(full, paired, seed, count):
    """Subsample exact duration pairs without using predictions or status."""
    keys = ["left_id", "right_id"]
    controls = [
        paired.loc[paired.model.eq(tag), keys].reset_index(drop=True) for tag in MODELS
    ]
    pairs = controls[0]
    check(
        all(pairs.equals(t) for t in controls)
        and pd.Index(pairs.to_numpy().ravel()).is_unique,
        "changed or reused pair members",
    )
    left, right = (full.loc[pairs[k]].reset_index(drop=True) for k in keys)
    check(
        left[NT].eq(0).all()
        and right[NT].gt(0).all()
        and left.samples.equals(right.samples)
        and left.sample_rate_hz.equals(right.sample_rate_hz),
        "not an exact zero/positive duration pair",
    )
    gap = (left.s_local - right.s_local).abs()
    pool = pairs.loc[gap.le(1)].assign(abs_speed_gap=gap)
    check(len(pool) >= count, "too few matched controls")
    indices = np.random.default_rng(seed).permutation(len(pool))[:count]
    picked = pool.iloc[indices].reset_index(drop=True)
    picked["pair"] = np.arange(count)
    print("Matched pairs", len(picked), "/", len(pool))
    return picked


def prepare(args):
    """Validate the archived panel and signals' file metadata before any replay."""
    from long_replay import EXTRA, TARGETS

    paths, work, data = local_roots(args.config)
    results = work / paths.results_dir
    root, done = parent(results, "v5c_gate_transition", args.source)
    meta = read_json(checked(root, "plan.json", done))
    plan = meta["input_plan"]
    batch = plan["batch"]
    check(
        not done["smoke"]
        and not meta["smoke"]
        and not meta["training"]
        and not meta["test_evaluated"]
        and done["stages"] == meta["stages"] == list(PRIORITIES)
        and meta["arms"] == [[tag, "tuned"] for tag in MODELS]
        and plan["model_config"]["poly_stride"] == 6
        and not plan["model_config"]["use_exit_bias"]
        and plan["coordinates"] == "raw sample [start,end)"
        and batch >= 4
        and batch % 2 == 0
        and 2 * N_PAIRS % batch == 0
        and plan["settings"]["chunk_size_samples"] >= max(TARGETS) * 6 + max(EXTRA),
        "expected full stage V all, two tuned arms and compatible grid",
    )
    out = results / HERE.name / args.name
    deny = [
        PROJECT,
        data,
        Path(plan["raw_root"]).resolve(),
        work / "inputs",
        work / "metadata",
        work / "models",
    ]
    if paths.pod5_root:
        deny.append(paths.pod5_root.resolve())
    check(
        out.resolve() == out
        and out.is_relative_to(work)
        and not any(out.is_relative_to(p) for p in deny)
        and not out.exists()
        and not out.is_symlink(),
        "unsafe or existing output, use a fresh --name",
    )
    stages = {"long": LONG, "pairs": PAIRED, "all": PRIORITIES}.get(
        args.stage, (args.stage,)
    )
    full = validation(results, root, done, meta)
    panel = table(checked(root, "panel.tsv", done))
    fields = [
        FILE,
        NT,
        "s_local",
        "valid_frames",
        "sample_rate_hz",
        "chunk_start_sample",
        "chunk_end_sample",
    ]
    check(
        len(panel) == meta["panel_n"]
        and fingerprint(panel.index) == meta["panel_order"]
        and panel[fields].equals(full.loc[panel.index, fields])
        and panel.original_samples.equals(full.loc[panel.index, "samples"]),
        "changed stage V panel",
    )
    job = SimpleNamespace(
        out=out,
        root=root,
        source_hash=sha(root / "complete.json"),
        plan=plan,
        stages=stages,
        seed=meta["seed"],
        full=full,
        panel=panel,
        arms=tuple(map(tuple, meta["arms"])),
        controls=meta["controls"],
        timing_hash=meta["timing_sha256"],
        pairs=None,
    )
    print("Stages", stages, "output", out)
    prepare_gpu(job, results, meta, args.smoke)
    ids = pd.Index([], name=ID, dtype=object)
    if set(stages) & set(LONG):
        print("Long probes", TARGETS, "padding margins", EXTRA)
        ref = read_long(checked(root, "p1_reads.tsv", done))
        job.ref = ref.set_index(["model", "target", ID]).sort_index()
        check(job.ref.index.is_unique, "duplicate stage V anchors")
        for tag in MODELS:
            for target in TARGETS:
                rows = job.ref.loc[(tag, target), :].loc[job.panel.index]
                check(rows[NT].equals(job.panel[NT]), "missing sweep anchor")
        ids = job.panel.index
    if set(stages) & set(PAIRED):
        paired = read_long(checked(root, "p5_pairs.tsv", done))
        job.pairs = select_pairs(
            full, paired, job.seed, batch // 2 if args.smoke else N_PAIRS
        )
        job.pair_ids = pd.Index(
            job.pairs[["left_id", "right_id"]].to_numpy().ravel(), name=ID
        )
        ids = ids.union(job.pair_ids, sort=False)
    job.selected = full.loc[ids]
    check(
        job.selected.samples.between(1, plan["settings"]["chunk_size_samples"]).all()
        and job.selected[FILE].isin([Path(e["path"]).name for e in job.entries]).all(),
        "invalid cache selection",
    )
    print("Unique cached validation chunks per arm", len(ids))
    return job


def execute(job, args):
    """Reuse both frozen endpoints serially and publish a receipt only on success."""
    from long_replay import EXTRA, TARGETS, replay

    gpu = os.getenv("CUDA_VISIBLE_DEVICES", "")
    check(re.fullmatch("[0-9]+", gpu), "export GPU_ID as one physical GPU index")
    out = job.out
    out.mkdir(parents=True)
    try:
        record = dict(
            started=utc(),
            options=vars(args),
            command=sys.argv,
            stages=job.stages,
            config_sha256=sha(args.config),
            source=job.root,
            source_sha256=job.source_hash,
            timing_sha256=job.timing_hash,
            input_plan=job.plan,
            seed=job.seed,
            validation_n=len(job.full),
            arms=job.arms,
            controls=job.controls,
            smoke=args.smoke,
            training=False,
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
            code={p.name: sha(p) for p in HERE.iterdir() if p.suffix in (".py", ".sh")},
            trace=job.trace_root,
            trace_sha256=sha(job.trace_root / "complete.json"),
            targets=TARGETS,
            padding_samples=EXTRA,
            selected_order=fingerprint(job.selected.index),
            panel_n=len(job.panel) if hasattr(job, "ref") else 0,
            pair_count=len(job.pairs) if job.pairs is not None else 0,
            speed_gap_max=1,
            transformer_layers=18,
        )
        device = setup(out, job.plan, record, gpu)
        write_json(out / "plan.json", record)
        replay(job, device)
        files = {p.name: sha(p) for p in out.iterdir() if p.is_file()}
        check(all(f"{s}_summary.tsv" in files for s in job.stages), "missing output")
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
    except BaseException as error:
        write_json(
            out / "failure.json",
            dict(status="failure", reason=str(error), finished=utc()),
        )
        raise


if __name__ == "__main__":
    args = options()
    try:
        job = prepare(args)
        if args.run:
            execute(job, args)
        else:
            print(
                "Preflight only. No signals, weights, training manifest, GPU or output."
            )
    except (ConfigError, ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc

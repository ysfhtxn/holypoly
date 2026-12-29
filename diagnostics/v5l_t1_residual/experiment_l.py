"""V5-L. Frozen T1 information after timing controls and residual calibration."""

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
from cohort import FILE, LABEL, NT, PROJECT, check, local_roots, sha
from experiment_h import archive
from experiment_i import attach
from experiment_j import load_early
from experiment_k import inputs as bind_k
from g_metrics import GRID
from i_signals import selection, signals
from j_probes import RIDGE
from k_pairs import LENGTHS, match
from k_probe import PERMUTATIONS, panel
from l_pairs import BOTH, LIMITS, annotate, matching, probe
from l_regression import DESIGNS, SPEEDS, residual_tables, speed_probe
from l_segments import REGIONS, segments
from measures import save_table
from mechanism import utc
from mechanism_inputs import NAME
from probe import checked
from run import write_json

from holypoly.core.config import ConfigError
from holypoly.training.v5b_sampling import fingerprint

HERE = Path(__file__).resolve().parent
CPU = ("p0", "p1", "p2", "p4", "p5")
MODES = {"all": PRIORITIES, "cpu": CPU, "gpu": ("p3",)}


def options():
    """Accept one priority, CPU-only, GPU-only, or the shared six-stage replay."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", type=str.lower, choices=(*MODES, *PRIORITIES))
    parser.add_argument("--source", required=True, help="V5-K full all run name")
    parser.add_argument("--name", required=True)
    local = Path("configs/local.yaml")
    parser.add_argument(
        "--config",
        type=Path,
        default=local if local.is_file() else Path("configs/default.yaml"),
    )
    parser.add_argument("--smoke", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if not all(NAME.fullmatch(v) for v in (args.name, args.source)):
        parser.error("use simple run names")
    stages = MODES.get(args.stage, (args.stage,))
    if args.smoke and not set(stages) - set(CPU):
        parser.error("CPU stages always use the full validation archive")
    return args, stages


def inputs(job, results, done):
    """Recover verified V5-K cohorts, D4/D10 readouts and the archived T1 source."""
    meta = job.meta
    root, receipt, j = archive(
        results, "v5j_length_transfer", meta["source"], meta["source_sha256"]
    )
    check(
        j["input_plan"] == job.plan and j["head"] == job.head,
        "inconsistent J/K validation plan",
    )
    prior = SimpleNamespace(
        source=root, meta=j, head=job.head, plan=job.plan, refs={}, endpoints={}
    )
    h = bind_k(prior, results, receipt)
    check(
        prior.endpoints == meta["endpoints"]
        and sha(prior.root / "complete.json") == meta["d_receipt_sha256"],
        "V5-K endpoints changed",
    )
    for name in ("root", "old", "receipt", "refs", "endpoints"):
        setattr(job, name, getattr(prior, name))
    d4 = job.refs["d4"]
    job.scores = d4.join(prior.evidence[list(SPEEDS[1:])], validate="one_to_one")
    timing = job.scores[list(SPEEDS)].to_numpy(float)
    check(np.isfinite(timing).all() and (timing > 0).all(), "invalid timing evidence")
    pairs = read_long(checked(job.source, "p0_pairs.tsv", done))
    _, expected = match(d4, job.plan["training_seed"])
    check(
        len(pairs) == meta["matched_pairs"] and pairs.equals(expected),
        "V5-K matching drift",
    )
    job.pairs = annotate(job.scores, pairs)
    calls = read_long(checked(job.source, "p3_reads.tsv", done))
    job.anchor = calls[calls.method.eq("T01")].reset_index(drop=True)
    check(
        job.anchor[pairs.columns].equals(pairs)
        and job.anchor.credit.isna().equals(pairs.failed_pair),
        "V5-K T1 alignment drift",
    )
    if set(job.stages) - {"p1"}:
        src = j["early_source"][1]
        base = results / "v5c_gate_validation" / Path(src["source"]).name
        path = base / "early_features.npz"
        check(
            path.resolve() == path and path.is_file() and src["replay_n"] == len(d4),
            "missing T1 archive",
        )
        job.early_source = base, src
        print("T1 archive MiB", round(path.stat().st_size / 2**20, 1))
    return h


def prepare(args, stages):
    """Check source identities, sample order and output safety without signal IO."""
    started = utc()
    paths, work, data = local_roots(args.config)
    results = work / paths.results_dir
    root, done, meta = archive(results, "v5k_duration_pairs", args.source)
    plan = meta["input_plan"]
    head = meta["head"]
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
    check(
        not plan["test_evaluated"]
        and meta["label_source"] == plan["label_source"] == LABEL
        and meta["seed"] == plan["training_seed"]
        and head == dict(plan["model_config"], rate_beta=0.0)
        and head["poly_stride"] == GRID
        and not head["use_exit_bias"]
        and head["s_local_clamp"][0]
        <= plan["train_median"]
        <= head["s_local_clamp"][1],
        "incompatible validation plan or timing units",
    )
    job = SimpleNamespace(
        started=started,
        source=root,
        source_hash=sha(root / "complete.json"),
        stages=stages,
        meta=meta,
        plan=plan,
        head=head,
        endpoints={},
        refs={},
        out=out,
        models=("d4",) if "p3" in stages else (),
    )
    h = inputs(job, results, done)
    d4 = job.refs["d4"]
    print("V5-L", stages, "output", out)
    print(
        "Validation",
        len(d4),
        "positive",
        int(d4[NT].gt(0).sum()),
        "files",
        d4[FILE].nunique(),
    )
    print(
        matching(job)["p1_summary"][["cohort", "n", "used", "files"]].to_string(
            index=False
        )
    )
    if job.models:
        job.natural, job.probe_pairs = panel(
            d4, job.pairs, args.smoke, plan["training_seed"]
        )
        job.scan = selection(job)
        # V5-I's cache resolver starts from the V5-H plan.
        cache_job = SimpleNamespace(
            meta=h,
            plan=job.plan,
            head=job.head,
            endpoints=job.endpoints,
            scan=job.scan,
            models=job.models,
        )
        attach(cache_job, results)
        check(
            cache_job.root == job.root and cache_job.receipt == job.receipt,
            "different D4 source for replay",
        )
        job.cache, job.entries = cache_job.cache, cache_job.entries
        print(
            "P3 pairs",
            len(job.probe_pairs),
            "batches",
            (len(job.natural) + plan["batch"] - 1) // plan["batch"],
        )
    return job


def tables_for(job, device=None):
    """Use one archived matrix and one optional GPU pass for the requested stages."""
    tables = {}
    if set(job.stages) - {"p1"}:
        job.early = load_early(job).astype(float)
        check(
            job.early.ndim == 2
            and len(job.early) == len(job.scores)
            and job.early.shape[1] > 0
            and np.isfinite(job.early).all(),
            "invalid T1 means",
        )
    for stage in job.stages:
        print("Running", stage)
        if stage == "p0":
            tables.update(speed_probe(job))
        elif stage == "p1":
            tables.update(matching(job))
        elif stage == "p2":
            tables.update(probe(job, stage, job.scores, job.pairs, {"T01": job.early}))
            part = tables["p2_reads"]
            replay = part.loc[part.method.eq("T01"), "credit"].to_numpy()
            check(
                np.allclose(replay, job.anchor.credit, equal_nan=True),
                "V5-K T1 pair directions changed",
            )
        elif stage == "p3":
            tables.update(segments(job, signals(job), device))
        else:
            tables.update(residual_tables(job, stage))
    return tables


def execute(job, args):
    """Commit complete tables to a new external directory, preserving prior runs."""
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
            models=job.models,
            training=False,
            test_evaluated=False,
            label_source=LABEL,
            seed=job.plan["training_seed"],
            layers=[1],
            speed_sources=SPEEDS,
            designs=DESIGNS,
            regions=REGIONS,
            speed_limits=LIMITS,
            both_limit=BOTH,
            early_source=getattr(job, "early_source", None),
            ridge=RIDGE,
            permutations=PERMUTATIONS,
            matched_lengths=LENGTHS,
            matched_pairs=len(job.pairs),
            same_samples=int(job.pairs.exact_raw.sum()),
            matching="same file, same Hz, same frame count, smallest raw gap first",
            d_source=job.root,
            d_receipt_sha256=sha(job.root / "complete.json"),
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
        )
        if hasattr(job, "scan"):
            record.update(
                cache=job.cache,
                cache_order=fingerprint(job.scan.index),
                cache_n=len(job.scan),
                entries=job.entries,
            )
        device = setup(out, job.plan, record, gpu) if job.models else None
        write_json(out / "plan.json", record)
        tables = tables_for(job, device)
        check(
            all(
                len(tables[f"{s}_{key}"])
                for s in job.stages
                for key in ("reads", "summary")
            ),
            "missing priority output",
        )
        for name, data in tables.items():
            save_table(data, out / f"{name}.tsv")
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

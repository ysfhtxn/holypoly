"""V5-O. Paired D4/D10 Gate diagnostics and a bounded frozen D4 Rate sweep."""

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
from experiment_n import schedules
from main import parent
from mechanism import utc
from mechanism_inputs import NAME
from o_metrics import (
    BASES,
    BEST,
    BETAS,
    CENTERS,
    FRAME_STAGES,
    HALF_NT,
    LEVELS,
    WINDOW,
    audit_long,
    rate_report,
    rate_specs,
    soften,
    spatial,
    swaps,
)
from physics import cache_size
from probe import checked
from run import write_json

from holypoly.core.config import ConfigError
from holypoly.training.v5b_sampling import fingerprint

HERE = Path(__file__).resolve().parent
GROUPS = {"all": PRIORITIES, "cpu": ("p2", "p5"), "gate": FRAME_STAGES}


def options():
    """Choose one stage or share a single replay across all requested outputs."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", type=str.lower, choices=(*GROUPS, *PRIORITIES))
    parser.add_argument("--name", required=True)
    parser.add_argument("--source", required=True, help="complete V5-N all run name")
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
    size.add_argument("--steps", type=int, choices=(128, 512))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    stages = GROUPS.get(args.stage, (args.stage,))
    if not all(NAME.fullmatch(n) for n in (args.name, args.source)):
        parser.error("use simple run names")
    if args.steps and "p4" not in stages:
        parser.error("only P4 trains Rate projections")
    if args.smoke and set(stages) <= set(GROUPS["cpu"]):
        parser.error("CPU-only diagnostics use the complete validation archive")
    return args, stages


def read_variant(job, done, stage, tag):
    """Extract a checked read-level score table from the full V5-N validation."""
    rows = read_long(checked(job.source, f"{stage}_reads.tsv", done))
    df = rows[rows.model.eq(tag)].set_index("read_id")
    check(
        df.index.is_unique
        and len(df) == job.plan["selected"]
        and fingerprint(df.index) == job.plan["order"]
        and df.label_source.eq(LABEL).all()
        and df.base_steps.eq(2048).all()
        and df.valid_frames.gt(0).all()
        and df.alpha.nunique() == 1
        and df.alpha.gt(0).all()
        and np.isfinite(df.alpha).all()
        and np.isfinite(df.s_used).all()
        and df.s_used.gt(0).all()
        and df.gate_sum.between(0, df.valid_frames).all()
        and np.allclose(
            df.gate_sum * df.alpha * job.head["poly_stride"] / df.s_used,
            df.constant_rate_nt,
            rtol=0,
            atol=0.01,
        )
        and np.allclose(df.constant_rate_nt + df.rate_correction_nt, df.predicted_nt)
        and np.allclose(
            df.combined_nt,
            df.predicted_nt.mask(df.status.eq("zero_nt"), 0).mask(
                df.status.eq("failure")
            ),
            equal_nan=True,
        ),
        f"invalid V5-N {tag} validation records",
    )
    return df


def bind(job, args, paths, results, done):
    """Bind both endpoints to N's validation order and historical 150 nt cohort."""
    d4 = read_variant(job, done, "p0", "d4")
    d10 = read_variant(job, done, "p5", "d10")
    common = [
        NT,
        FILE,
        "valid_frames",
        "chunk_start_sample",
        "chunk_end_sample",
        "quality_tier",
        "speed_reliability",
        "focus",
        "label_status",
        "s_local",
        "s_used",
    ]
    check(
        d4[common].equals(d10[common])
        and d4.rate_beta.eq(0).all()
        and d10.rate_beta.eq(0).all()
        and d4.cap_nt.eq(150).all()
        and d10.cap_nt.eq(100).all(),
        "D4/D10 validation alignment drift",
    )
    job.focus = d4.index[d4.focus]
    job.long = d4[d4[NT].eq(150)].assign(s_local=d4.original_s_local)
    check(
        len(job.focus) == job.old["focus_n"] and job.focus.isin(job.long.index).all(),
        "changed 150 nt focus panel",
    )
    if set(job.stages) & {"p4", "p5"}:
        job.nearest = read_variant(job, done, "p3", BEST)
        check(
            job.nearest[common + ["alpha", "gate_sum", "status"]].equals(
                d4[common + ["alpha", "gate_sum", "status"]]
            )
            and job.nearest.rate_beta.eq(0.10).all()
            and job.nearest.rate_steps.eq(job.meta["steps"]).all(),
            "changed nearest-window reference",
        )
    if "p5" in job.stages:
        job.audit = table(checked(job.root, "p5_reads.tsv", job.receipt))
        columns = [NT, FILE, "chunk_start_sample", "chunk_end_sample", "valid_frames"]
        check(
            len(job.audit) == len(job.long)
            and job.long.index.isin(job.audit.index).all()
            and job.audit.loc[job.long.index, columns].equals(job.long[columns]),
            "different historical boundary audit",
        )
    job.refs = {"d4": d4}
    if job.arms:
        schedules(job, args, paths, results, done)
        if job.frames:
            calls = read_long(checked(job.source, "early_calls.tsv", done))
            calls = calls[calls.cap_nt.eq(100)].set_index("read_id")
            check(
                calls.index.equals(d10.index)
                and calls.max_fit_nt.le(100).all()
                and calls[[FILE, NT, "early_status"]].equals(
                    d10[[FILE, NT, "early_status"]]
                ),
                "different D10 early calls or calibration cap",
            )
            job.calls[100] = calls.loc[job.full.index]
    else:
        job.full = d4
        if job.smoke:
            ids = d4.groupby(NT).head(1).index.union(job.focus[:1], sort=False)
            job.full = intact(d4, ids, job.plan["batch"])
        if job.frames:
            trace, rc = parent(
                results,
                "v5c_trajectory",
                job.old["trajectory"],
                job.old["trajectory_sha256"],
            )
            link = read_json(checked(trace, "plan.json", rc))["sources"][
                "length_limits"
            ]
            job.src, rc = parent(
                results, "v5b_length_limits", link["source"], link["sha256"]
            )
            job.entries = read_json(checked(job.src, "signals.json", rc))["entries"]
            print("Signal cache MiB", cache_size(job.src, job.entries))
    job.refs = {
        base: rows.loc[job.full.index]
        for base, rows in zip(BASES, (d4, d10), strict=True)
    }
    size = 0
    for base in job.models:
        path = job.root / base / "final.pt"
        endpoint = read_json(checked(job.root, f"{base}/complete.json", job.receipt))
        check(
            path.resolve() == path
            and path.is_file()
            and job.endpoints[base] == endpoint
            and endpoint["steps"] == 2048
            and endpoint["sha256"] == job.receipt["sha256"][f"{base}/final.pt"],
            f"missing or incompatible {base} endpoint",
        )
        size += path.stat().st_size
    print(
        "V5-O",
        job.stages,
        "models",
        job.models,
        "checkpoint MiB",
        round(size / 2**20, 1),
        "Rate steps",
        job.steps,
        "validation",
        len(job.full),
        "prior short",
        int(job.refs["d4"].focus.sum()),
        "output",
        job.out,
    )


def prepare(args, stages):
    """Verify sources and reject writes outside the selected work root."""
    paths, work, data = local_roots(args.config)
    results = work / paths.results_dir
    source, done = parent(results, "v5n_frozen_rate", args.source)
    meta = read_json(checked(source, "plan.json", done))
    root, receipt = parent(
        results, "v5d_controls", meta["d_source"], meta["d_receipt_sha256"]
    )
    old = read_json(checked(root, "plan.json", receipt))
    plan = meta["input_plan"]
    check(
        all(
            item["stages"] == list(PRIORITIES)
            and not item["smoke"]
            and not item["test_evaluated"]
            for item in (meta, done, old, receipt)
        )
        and meta["training"]
        and done["training"]
        and old["training"]
        and meta["steps"] == done["steps"]
        and old["steps"] == 2048
        and plan == old["input_plan"]
        and not plan["test_evaluated"]
        and meta["validation_order"] == old["validation_order"] == plan["order"]
        and meta["label_source"] == plan["label_source"] == LABEL
        and meta["seed"] == old["seed"] == plan["training_seed"]
        and plan["model_config"]["poly_stride"] == 6
        and not plan["model_config"]["use_exit_bias"],
        "incompatible V5-N/D runs",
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
        and not any(out.is_relative_to(path) for path in deny)
        and not out.exists()
        and not out.is_symlink(),
        f"unsafe or existing output {out}",
    )
    frames = bool(set(stages) & set(FRAME_STAGES))
    arms = rate_specs() if "p4" in stages else {}
    models = BASES if frames else ("d4",) if arms else ()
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
        meta=meta,
        stages=stages,
        smoke=args.smoke,
        arms=arms,
        frames=frames,
        models=models,
        steps=(2 if args.smoke else args.steps or 512) if arms else 0,
        endpoints=meta["endpoints"],
        head=dict(plan["model_config"], rate_beta=0.0),
        limit=plan["settings"]["rules"]["speed_log_sd_limit"],
    )
    bind(job, args, paths, results, done)
    return job


def execute(job, args):
    """Keep all artifacts in a fresh external directory with a final receipt."""
    gpu = os.getenv("CUDA_VISIBLE_DEVICES", "")
    check(not job.models or re.fullmatch("[0-9]+", gpu), "export one physical GPU_ID")
    out = job.out
    out.mkdir(parents=True)
    try:
        code = [
            *HERE.iterdir(),
            HERE.parent / "v5n_frozen_rate/n_training.py",
            HERE.parent / "v5n_frozen_rate/experiment_n.py",
            HERE.parent / "v5n_frozen_rate/n_metrics.py",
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
            models=job.models,
            gate_window_frames=WINDOW,
            centers_nt=CENTERS,
            half_window_nt=HALF_NT,
            levels=LEVELS,
            betas=BETAS,
            source_steps=job.meta["steps"],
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
        if job.models:
            device = setup(out, job.plan, job.record, gpu)
        write_json(out / "plan.json", job.record)
        if "p2" in job.stages:
            swaps(job)
        if "p5" in job.stages:
            audit_long(job)
        if job.models:
            from o_replay import replay

            gates, scores = replay(job, device)
            if set(job.stages) & {"p0", "p1"}:
                spatial(job, gates)
            if "p3" in job.stages:
                soften(job, gates)
            if "p4" in job.stages:
                rate_report(job, scores)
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
            and (not job.frames or "gates.npz" in files)
            and all(f"{tag}/rate.pt" in files for tag in job.arms),
            "incomplete V5-O results",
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

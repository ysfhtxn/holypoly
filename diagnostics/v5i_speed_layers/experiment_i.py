"""V5-I. Held-file timing comparisons, boundary evidence and frozen D4 features."""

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
from d_metrics import ARMS
from experiment_h import archive
from g_metrics import GRID, ID
from h_audit import KEYS
from i_signals import (
    DOSES,
    HISTORY,
    LAYERS,
    WINDOWS,
    boundaries,
    cases_for,
    natural_batches,
    selection,
    signals,
)
from i_speed import policies, speed_tables
from main import parent
from measures import save_table
from mechanism import utc
from mechanism_inputs import NAME
from physics import cache_size
from probe import checked
from run import write_json

from holypoly.core.config import ConfigError
from holypoly.training.v5b_sampling import fingerprint

HERE = Path(__file__).resolve().parent
TABLES = ("p0", "p1", "p5")
MODES = {"all": PRIORITIES, "tables": TABLES, "cpu": ("p0", "p1", "p2", "p5")}


def options():
    """Accept one priority, table-only, CPU-only, or the shared six-stage replay."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", type=str.lower, choices=(*MODES, *PRIORITIES))
    parser.add_argument("--source", required=True, help="V5-H full all run name")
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
    if args.smoke and not set(stages) - set(TABLES):
        parser.error("table-only stages always use the full validation archive")
    return args, stages


def attach(job, results):
    """Stat selected cache files and, only for GPU probes, the exact D4 endpoint."""
    _, _, g = archive(
        results, "v5g_duration_controls", job.meta["source"], job.meta["source_sha256"]
    )
    check(
        g["input_plan"] == job.plan
        and g["endpoints"]["d4"] == job.endpoints["d4"]
        and g["head"] == job.head,
        "V5-G source changed",
    )
    link = g["sources"]["length_limits"]
    job.cache, done = parent(
        results, "v5b_length_limits", link["source"], link["sha256"]
    )
    files = set(job.scan[FILE])
    entries = read_json(checked(job.cache, "signals.json", done))["entries"]
    job.entries = [r for r in entries if Path(r["path"]).name in files]
    check(
        not done["smoke"]
        and len(job.entries)
        == len(files)
        == len({Path(r["path"]).name for r in job.entries}),
        "incomplete validation cache",
    )
    print(
        "Cached reads", len(job.scan), "cache MiB", cache_size(job.cache, job.entries)
    )
    if not job.models:
        return
    _, _, f = archive(results, "v5f_length_saturation", g["source"], g["source_sha256"])
    _, _, e = archive(results, "v5e_gate_mechanism", f["source"], f["source_sha256"])
    job.root, job.receipt = parent(
        results, "v5d_controls", e["source"], e["source_sha256"]
    )
    job.old = read_json(checked(job.root, "plan.json", job.receipt))
    path = job.root / "d4/final.pt"
    endpoint = read_json(checked(job.root, "d4/complete.json", job.receipt))
    check(
        not job.receipt["smoke"]
        and job.old["arms"]["d4"] == ARMS["d4"]
        and job.old["input_plan"] == job.plan
        and job.old["steps"] == 2048
        and endpoint == job.endpoints["d4"]
        and path.resolve() == path
        and path.is_file()
        and endpoint["sha256"] == job.receipt["sha256"]["d4/final.pt"],
        "D4 endpoint drift",
    )
    print(
        "GPU",
        os.getenv("CUDA_VISIBLE_DEVICES") or "unset",
        "D4 MiB",
        round(path.stat().st_size / 2**20, 1),
    )


def prepare(args, stages):
    """Check source identities, sample order and output safety without signal IO."""
    started = utc()
    paths, work, data = local_roots(args.config)
    results = work / paths.results_dir
    root, done, meta = archive(results, "v5h_duration_response", args.source)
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
    scores = table(checked(root, "p5_reads.tsv", done))
    samples = scores.chunk_end_sample - scores.chunk_start_sample
    scores["s_used"] = scores.s_local.clip(*head["s_local_clamp"])
    check(
        fingerprint(scores.index) == plan["order"]
        and len(scores) == plan["selected"]
        and scores.label_source.eq(LABEL).all()
        and scores.model.eq("d4").all()
        and scores.focus.sum() == meta["focus_n"] == 199
        and scores[FILE].notna().all()
        and scores.valid_frames.eq((samples + GRID - 1) // GRID).all()
        and samples.gt(0).all()
        and samples.le(plan["settings"]["chunk_size_samples"]).all()
        and scores.s_local.gt(0).all()
        and scores.alpha.gt(0).all()
        and scores.alpha.nunique() == 1
        and scores.failure.eq(scores.shared_status.eq("failure")).all()
        and scores.early_zero.eq(scores.status.eq("zero_nt")).all()
        and scores.shared_zero.eq(scores.shared_status.eq("zero_nt")).all()
        and np.allclose(
            scores.gate_sum * GRID * scores.alpha / scores.s_used,
            scores.predicted_nt,
            atol=0.01,
            rtol=0,
        ),
        "invalid D4 validation table",
    )
    job = SimpleNamespace(
        source=root,
        source_hash=sha(root / "complete.json"),
        out=out,
        meta=meta,
        stages=stages,
        plan=plan,
        head=head,
        endpoints=meta["endpoints"],
        scores=scores,
        started=started,
        models=("d4",) if set(stages) & {"p3", "p4"} else (),
    )
    print("V5-I", stages, "output", out)
    if set(stages) & set(TABLES):
        print(
            "Validation",
            len(scores),
            "files",
            scores[FILE].nunique(),
            "train median",
            plan["train_median"],
        )
    if "p2" in stages:
        long = table(checked(root, "p4_reads.tsv", done))
        check(
            scores.loc[scores[NT].eq(150), KEYS].equals(long[KEYS])
            and long.always_limited.sum() == 51,
            "different V5-H long reads",
        )
        grid = read_long(checked(root, "p4_grid.tsv", done))
        job.cases, job.timing = cases_for(long, grid, args.smoke)
        print("P2", job.cases.stratum.value_counts().to_dict())
    if "p3" in stages:
        panel = table(checked(root, "panel.tsv", done))
        check(
            fingerprint(panel.index) == meta["panel_order"]
            and len(panel) == meta["panel_n"]
            and scores.loc[panel.index, KEYS].equals(panel[KEYS])
            and np.allclose(panel.nt_per_unit, GRID / scores.loc[panel.index, "s_used"])
            and np.array_equal(panel.position, scores.index.get_indexer(panel.index))
            and panel.samples.eq(
                panel.chunk_end_sample - panel.chunk_start_sample
            ).all(),
            "V5-H donor panel drift",
        )
        if args.smoke:
            panel = panel[panel[NT].eq(150)].iloc[: plan["batch"]]
        job.panel = panel
        obs = read_long(checked(root, "p0_reads.tsv", done))
        job.controls = obs.set_index([ID, "frames"])
        check(
            job.controls.index.is_unique
            and len(panel) % plan["batch"] == 0
            and panel.supported.any()
            and set(DOSES) <= set(meta["grid"]["frames"]),
            "missing V5-H contrasts",
        )
        print("P3", len(panel), "paired", int(panel.supported.sum()))
    if "p4" in stages:
        job.natural = natural_batches(scores, plan, args.smoke)
        print("P4", job.natural.groupby(NT).size().to_dict())
    if set(stages) - set(TABLES):
        job.scan = selection(job)
        attach(job, results)
    return job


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
            layers=LAYERS,
            frames=DOSES,
            windows_samples=WINDOWS,
            history_samples=HISTORY,
            grids={s: list(policies(s)) for s in ("p0", "p1")},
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
        if job.models:
            device = setup(out, job.plan, record, gpu)
        write_json(out / "plan.json", record)
        tables = speed_tables(job.scores, job.stages, job.plan["train_median"])
        if hasattr(job, "scan"):
            raw = signals(job)
            if "p2" in job.stages:
                tables.update(boundaries(job, raw))
            if job.models:
                from i_layers import replay

                tables.update(replay(job, raw, device))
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

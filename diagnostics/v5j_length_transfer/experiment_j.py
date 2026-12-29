"""V5-J. Cross-length transfer of D4 speed corrections and frozen readouts."""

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
from experiment_h import archive
from experiment_i import attach
from g_metrics import GRID, ID
from h_audit import KEYS
from i_signals import natural_batches, selection, signals
from i_speed import policies
from j_folds import LONG, TAGS
from j_probes import DEPTHS, RIDGE, extract, probe_tables
from j_speed import FIXED, METHODS, speed_tables
from main import parent
from measures import save_table
from mechanism import utc
from mechanism_inputs import NAME
from probe import checked
from run import write_json

from holypoly.core.config import ConfigError
from holypoly.training.v5b_sampling import fingerprint

HERE = Path(__file__).resolve().parent
CPU = ("p0", "p1", "p2", "p5")
MODES = {"all": PRIORITIES, "cpu": CPU, "gpu": ("p3", "p4")}


def options():
    """Accept one priority, CPU-only, GPU-only, or the shared six-stage replay."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", type=str.lower, choices=(*MODES, *PRIORITIES))
    parser.add_argument("--source", required=True, help="V5-I full all run name")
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


def evidence(results, g, scores, plan):
    """Verify source timing and weak evidence on identical raw sample intervals."""
    link = g["sources"]["length_mechanism"]
    root, done = parent(results, "v5b_length_mechanism", link["source"], link["sha256"])
    meta = read_json(checked(root, "plan.json", done))
    frame = table(checked(root, "08_summary/read_decomposition.tsv", done))
    keys = [
        FILE,
        NT,
        "quality_tier",
        "valid_frames",
        "label_source",
        "label_status",
        "chunk_start_sample",
        "chunk_end_sample",
        "speed_reliability",
    ]
    check(
        meta["mode"] == "full"
        and meta["order"] == plan["order"]
        and meta["hashes"] == plan["hashes"]
        and frame.split.eq("validation").all()
        and frame[keys].equals(scores[keys])
        and np.allclose(frame.s_reliability, scores.s_local, atol=1e-5, rtol=0)
        and np.allclose(frame.s_train_median, plan["train_median"])
        and frame.reliability_weight.between(0, 1).all(),
        "reliable speed or validation evidence drift",
    )
    return scores.join(
        frame[
            [
                "reliability_weight",
                "s_original",
                "speed_log_sd",
                "platform_coverage",
                "move_anomaly",
                "head_fallback",
                "uncertain_boundary",
                "internal_interruption",
            ]
        ]
    )


def early_path(results, g, plan):
    """Resolve the exact Stage X T1 cache used by D4's early zero reference."""
    _, _, f = archive(results, "v5f_length_saturation", g["source"], g["source_sha256"])
    _, _, e = archive(results, "v5e_gate_mechanism", f["source"], f["source_sha256"])
    root, done = parent(results, "v5d_controls", e["source"], e["source_sha256"])
    d = read_json(checked(root, "plan.json", done))
    xroot, receipt = parent(
        results, "v5c_length_generalization", d["source"], d["source_sha256"]
    )
    x = read_json(checked(xroot, "plan.json", receipt))
    src = x["early"]
    check(
        not done["smoke"]
        and not receipt["smoke"]
        and not x["smoke"]
        and not x["training"]
        and not x["test_evaluated"]
        and x["stages"] == receipt["stages"] == list(PRIORITIES)
        and d["input_plan"] == x["input_plan"] == plan
        and x["order"] == plan["order"]
        and src["replay_n"] == plan["selected"],
        "different T1 archive",
    )
    base = results / "v5c_gate_validation" / Path(src["source"]).name
    path = base / "early_features.npz"
    check(path.resolve() == path and path.is_file(), "missing or unsafe T1 cache")
    print("P5 T1 archive MiB", round(path.stat().st_size / 2**20, 1))
    return base, src


def load_early(job):
    """Load verified archived T1 means only for the requested P5 comparison."""
    base, src = job.early_source
    with np.load(checked(base, "early_features.npz", src), allow_pickle=False) as arr:
        check(np.array_equal(arr["read_ids"], job.scores.index), "T1 order mismatch")
        return arr["transformer_1"]


def prepare(args, stages):
    """Check source identities, sample order and output safety without signal IO."""
    started = utc()
    paths, work, data = local_roots(args.config)
    results = work / paths.results_dir
    root, done, meta = archive(results, "v5i_speed_layers", args.source)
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
    hroot, hdone, h = archive(
        results, "v5h_duration_response", meta["source"], meta["source_sha256"]
    )
    groot, gdone, g = archive(
        results, "v5g_duration_controls", h["source"], h["source_sha256"]
    )
    check(
        all(
            p["input_plan"] == plan
            and p["head"] == head
            and p["endpoints"]["d4"] == meta["endpoints"]["d4"]
            for p in (h, g)
        ),
        "D4 plan or endpoint drift",
    )
    scores = table(checked(hroot, "p5_reads.tsv", hdone))
    controls = table(checked(groot, "p5_reads.tsv", gdone))
    check(scores[KEYS].equals(controls[KEYS]), "V5-G and H read mismatch")
    scores = scores.join(
        controls[
            [
                "speed_reliability",
                "raw_duration_ms",
                "platform_samples",
                "platform_nt",
                "has_platform",
            ]
        ]
    )
    samples = scores.chunk_end_sample - scores.chunk_start_sample
    scores["s_used"] = scores.s_local.clip(*head["s_local_clamp"])
    check(
        fingerprint(scores.index) == plan["order"]
        and len(scores) == plan["selected"]
        and scores.label_source.eq(LABEL).all()
        and scores.model.eq("d4").all()
        and scores.focus.sum() == h["focus_n"] == 199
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
        meta=h,
        stages=stages,
        plan=plan,
        head=head,
        endpoints=meta["endpoints"],
        scores=scores,
        started=started,
        models=("d4",) if set(stages) & {"p3", "p4"} else (),
    )
    print("V5-J", stages, "output", out)
    print(
        "Validation",
        len(scores),
        "files",
        scores[FILE].nunique(),
        "median",
        plan["train_median"],
    )
    if set(stages) & {"p1", "p2", "p5"}:
        job.scores = evidence(results, g, scores, plan)
    if "p2" in stages:
        job.prior = {}
        for stage in ("p0", "p1"):
            previous = table(checked(root, stage + "_reads.tsv", done))
            fields = [k for k in TAGS if k != "speed_reliability"]
            check(
                previous[fields].equals(scores[fields])
                and np.allclose(
                    previous.native_nt, scores.predicted_nt, atol=0.01, rtol=0
                )
                and previous.estimate_nt.isna().equals(scores.failure),
                "V5-I speed reference drift",
            )
            job.prior[stage] = previous
        target = scores[NT].between(20, 100) & scores.valid_frames.ge(LONG)
        check(target.sum() == 82, "expected V5-I long-window panel")
        print("P2 long 20-100 nt", int(target.sum()))
    if "p5" in stages:
        job.early_source = early_path(results, g, plan)
    if job.models:
        job.natural = natural_batches(scores, plan, args.smoke)
        prior = read_long(checked(root, "p4_reads.tsv", done))
        anchor = prior[prior.layer.eq("T01")].set_index(ID)
        fields = [NT, FILE, "position", "failure"]
        check(
            anchor.index.is_unique
            and job.natural.index.isin(anchor.index).all()
            and (args.smoke or anchor.index.equals(job.natural.index))
            and anchor.loc[job.natural.index, fields].equals(job.natural[fields]),
            "V5-I natural panel drift",
        )
        print(
            "Frozen panel",
            job.natural.groupby(NT).size().to_dict(),
            "batches",
            len(job.natural) // plan["batch"],
        )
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
            layers=DEPTHS,
            ridge=RIDGE,
            long_frames=LONG,
            speed_methods=METHODS,
            frozen_references=FIXED,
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
        if "p5" in job.stages:
            record["early_source"] = job.early_source
        if job.models:
            device = setup(out, job.plan, record, gpu)
        write_json(out / "plan.json", record)
        if "p5" in job.stages:
            job.early = load_early(job)
        tables = speed_tables(job)
        if job.models:
            features = extract(job, signals(job), device)
            tables.update(probe_tables(job, features))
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

"""V5-P. Archived paired Gates with optional exact single-GPU D10 nearest T1 replay."""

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
from experiment_o import read_variant
from main import parent
from mechanism import utc
from mechanism_inputs import NAME
from n_metrics import check_sampling
from o_metrics import BASES, validate_frames
from p_metrics import (
    BETA,
    BIN_FRAMES,
    CAP,
    GLOBAL,
    GRID,
    NEAREST,
    ceilings,
    phase_features,
    rate_comparison,
    sweep,
    write_phase,
)
from physics import cache_size
from probe import checked
from run import write_json

from holypoly.core.config import ConfigError
from holypoly.training.v5b_sampling import fingerprint

HERE = Path(__file__).resolve().parent
COMMON = [
    NT,
    FILE,
    "label_source",
    "label_status",
    "quality_tier",
    "speed_reliability",
    "chunk_start_sample",
    "chunk_end_sample",
    "valid_frames",
    "s_used",
    "s_local",
    "focus",
]


def options():
    """Require explicit execution, a new output name and a complete V5-O run."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", choices=("all", *PRIORITIES), type=str.lower)
    parser.add_argument("--source", required=True, help="completed V5-O all run name")
    parser.add_argument("--name", required=True)
    local = Path("configs/local.yaml")
    parser.add_argument(
        "--config",
        type=Path,
        default=local if local.is_file() else Path("configs/default.yaml"),
    )
    parser.add_argument(
        "--nearest",
        action="store_true",
        help="also replay local-nearest T1 on one GPU for P4",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="keep a small set of original validation batches",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    stages = PRIORITIES if args.stage == "all" else (args.stage,)
    if not all(NAME.fullmatch(k) for k in (args.source, args.name)):
        parser.error("use simple run names")
    if args.nearest and "p4" not in stages:
        parser.error("--nearest only applies to all or p4")
    return args, stages


def gate_archive(path, refs):
    """Ensure flat float32 Gate arrays match both V5-O baselines without padding."""
    rows = refs["d10"]
    with np.load(path, allow_pickle=False) as archive:
        gates = {tag: archive[tag] for tag in BASES}
        edges = validate_frames(rows, gates)
        check(
            np.array_equal(archive["read_ids"], rows.index)
            and np.array_equal(archive["offsets"], edges),
            "changed Gate IDs or offsets",
        )
    for base, gate in gates.items():
        check(
            gate.dtype == np.float32
            and refs[base].index.equals(rows.index)
            and np.allclose(
                np.add.reduceat(gate.astype(float), edges[:-1]),
                refs[base].gate_sum,
                atol=1e-5,
                rtol=0,
            ),
            f"changed {base} Gate archive",
        )
    return gates


def attach_rates(job, results, meta, include_nearest):
    """Verify cap-100 training, frozen projections, calibration and validation order."""
    job.nroot, job.nreceipt = parent(
        results, "v5n_frozen_rate", meta["source"], meta["source_sha256"]
    )

    def archive(key):
        """Open a pre-existing result only after checking its SHA256."""
        return checked(job.nroot, key, job.nreceipt)

    nplan = read_json(archive("plan.json"))
    check(
        nplan["input_plan"] == job.plan
        and nplan["endpoints"] == job.endpoints
        and nplan["d_receipt_sha256"] == meta["d_receipt_sha256"]
        and nplan["steps"] == meta["source_steps"] == job.nreceipt["steps"]
        and all(
            not x["smoke"]
            and x["stages"] == list(PRIORITIES)
            and not x["test_evaluated"]
            for x in [nplan, job.nreceipt]
        ),
        "changed V5-N parent",
    )
    job.root, job.receipt = parent(
        results, "v5d_controls", meta["d_source"], meta["d_receipt_sha256"]
    )
    job.old = read_json(checked(job.root, "plan.json", job.receipt))
    dtrain = read_json(checked(job.root, "training_config.json", job.receipt))
    check(
        job.old["input_plan"] == job.plan
        and job.old["steps"] == 2048
        and job.endpoints["d10"]["timing"]["cap_nt"] == CAP
        and job.endpoints["d10"]["timing"]["stream"] == "holdout100"
        and job.endpoints["d10"]
        == read_json(checked(job.root, "d10/complete.json", job.receipt)),
        "changed D10 endpoint",
    )
    check_sampling(dtrain["sampling"]["holdout100"], CAP, 2048, job.plan["batch"])
    ref = job.refs["d10"]
    calls = read_long(archive("early_calls.tsv"))
    calls = calls[calls.cap_nt.eq(CAP)].set_index("read_id")
    keys = [FILE, NT, "early_status"]
    check(
        calls[keys].equals(ref[keys]) and calls.max_fit_nt.le(CAP).all(),
        "changed cap-100 early calls",
    )
    if "p4" not in job.stages:
        return
    train = read_json(archive("training_config.json"))
    job.rate_steps = train["steps"]
    check(job.rate_steps == nplan["steps"], "different Rate step count")
    job.rate_sampling = train["sampling"]["holdout100"]
    check_sampling(job.rate_sampling, CAP, job.rate_steps, job.plan["batch"])
    rows = read_long(archive("p5_reads.tsv"))
    keys = COMMON + [
        "gate_sum",
        "status",
        "shared_status",
        "early_status",
        "alpha",
        "constant_rate_nt",
    ]
    for tag, mode in [(GLOBAL, "global"), (NEAREST, "local_nearest")]:
        if tag == NEAREST and not include_nearest:
            continue
        info = read_json(archive(tag + "/complete.json"))
        spec = info["spec"]
        data = rows[rows.model.eq(tag)].set_index("read_id")
        check(
            info["status"] == "complete"
            and info["steps"] == job.rate_steps
            and spec == train["arms"][tag] == nplan["arms"][tag]
            and spec["stream"] == "holdout100"
            and spec["base"] == "d10"
            and spec["fixed_gate"]
            and spec["rate_beta"] == BETA
            and spec["cap_nt"] == CAP
            and spec["mode"] == mode
            and data[keys].equals(ref[keys])
            and data.cap_nt.eq(CAP).all()
            and data.rate_steps.eq(job.rate_steps).all()
            and data.rate_beta.eq(BETA).all()
            and data.rate_mode.eq(mode).all()
            and ref.gate_sum.gt(0).all()
            and (
                (data.predicted_nt - ref.predicted_nt).abs()
                <= BETA * ref.predicted_nt + 0.001
            ).all()
            and np.allclose(
                data.combined_nt,
                data.predicted_nt.mask(data.status.eq("zero_nt"), 0).mask(
                    data.status.eq("failure")
                ),
                equal_nan=True,
            )
            and (
                data.rate_span.eq(0).all()
                if tag == GLOBAL
                else data.s_nearest2.gt(0).all()
            ),
            f"{tag} is not matched to D10",
        )
        job.rates[tag] = data
        if tag == NEAREST:
            job.spec = spec
            job.rate_path = job.nroot / tag / "rate.pt"
            check(
                info["sha256"]["rate.pt"] == job.nreceipt["sha256"][tag + "/rate.pt"],
                "inconsistent Rate receipt",
            )
    if include_nearest:
        trace, rc = parent(
            results,
            "v5c_trajectory",
            job.old["trajectory"],
            job.old["trajectory_sha256"],
        )
        link = read_json(checked(trace, "plan.json", rc))["sources"]["length_limits"]
        job.src, rc = parent(
            results, "v5b_length_limits", link["source"], link["sha256"]
        )
        job.entries = read_json(checked(job.src, "signals.json", rc))["entries"]
        paths = [job.root / "d10/final.pt", job.rate_path]
        check(
            all(q.resolve() == q and q.is_file() for q in paths)
            and job.endpoints["d10"]["sha256"] == job.receipt["sha256"]["d10/final.pt"],
            "missing or changed replay inputs",
        )
        print(
            "Signal cache MiB",
            cache_size(job.src, job.entries),
            "model MiB",
            round(sum(x.stat().st_size for x in paths) / 2**20, 1),
        )


def prepare(args, stages):
    """Read only archived validation outputs and metadata before --run."""
    paths, work, data = local_roots(args.config)
    results = work / paths.results_dir
    src, done = parent(results, "v5o_gate_transfer", args.source)
    meta = read_json(checked(src, "plan.json", done))
    plan = meta["input_plan"]
    check(
        all(
            x["stages"] == list(PRIORITIES)
            and not x["smoke"]
            and not x["test_evaluated"]
            and x["training"]
            for x in (meta, done)
        )
        and done["steps"] == meta["steps"]
        and meta["validation_order"] == plan["order"]
        and not plan["test_evaluated"]
        and plan["label_source"] == meta["label_source"] == LABEL
        and plan["coordinates"] == "raw sample [start,end)"
        and plan["model_config"]["poly_stride"] == 6
        and not plan["model_config"]["use_exit_bias"],
        "expected complete non-smoke V5-O all",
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
        and not any(out.is_relative_to(p.resolve()) for p in deny)
        and not out.exists()
        and not out.is_symlink(),
        f"unsafe or existing output {out}",
    )
    job = SimpleNamespace(
        source=src,
        source_hash=sha(src / "complete.json"),
        out=out,
        meta=meta,
        plan=plan,
        stages=stages,
        smoke=args.smoke,
        nearest=args.nearest,
        rates={},
        endpoints=meta["endpoints"],
        head=dict(plan["model_config"], rate_beta=0.0),
        stride=plan["model_config"]["poly_stride"],
    )
    job.refs = {k: read_variant(job, done, "p2", k) for k in BASES}
    d4, ref = job.refs["d4"], job.refs["d10"]
    check(
        d4[COMMON].equals(ref[COMMON])
        and d4.cap_nt.eq(150).all()
        and ref.cap_nt.eq(CAP).all()
        and ref.rate_beta.eq(0).all()
        and d4.rate_beta.eq(0).all()
        and ref[FILE].notna().all()
        and ref[FILE].nunique() >= 2
        and ref[NT].isin([0, 20, 40, 60, 80, 100, 150]).all()
        and ref.valid_frames.ge(2).all(),
        "misaligned D4/D10 validation rows",
    )
    if "p5" in stages:
        job.audit = table(checked(src, "p5_reads.tsv", done))
        long = d4[d4[NT].eq(150)]
        check(
            job.audit[COMMON].equals(long[COMMON])
            and job.audit.focus.equals(job.audit.cohort.eq("short_at_both_speeds"))
            and np.allclose(
                job.audit.open_max_used_nt,
                job.stride * long.alpha * long.valid_frames * (1 + BETA) / long.s_used,
            ),
            "changed V5-O ceiling panel",
        )
    if set(stages) & {"p3", "p4"}:
        attach_rates(job, results, meta, args.nearest)
    job.gates = (
        {}
        if stages == ("p5",)
        else gate_archive(checked(src, "gates.npz", done), job.refs)
    )
    if args.smoke:
        ids = (
            ref.groupby([NT, FILE])
            .head(1)
            .index.union(ref.index[ref.focus][:1], sort=False)
        )
        small = intact(ref, ids, plan["batch"]).index
        keep = ref.index.isin(small)
        mask = np.repeat(keep, ref.valid_frames.to_numpy(np.int64))
        job.gates = {k: v[mask] for k, v in job.gates.items()}
        job.refs = {k: v.loc[small] for k, v in job.refs.items()}
        job.rates = {k: v.loc[small] for k, v in job.rates.items()}
        if "p5" in stages:
            job.audit = job.audit.loc[job.audit.index.isin(small)]
    job.full = job.refs["d10"]
    print(
        "V5-P",
        stages,
        "reads",
        len(job.full),
        "prior short",
        int(job.full.focus.sum()),
        "files",
        job.full[FILE].nunique(),
        "Rate",
        list(job.rates),
        "output",
        job.out,
    )
    return job


def execute(job, args):
    """Publish new tables, provenance and a receipt without modifying any parent."""
    gpu = os.getenv("CUDA_VISIBLE_DEVICES", "")
    check(not job.nearest or re.fullmatch("[0-9]+", gpu), "export one physical GPU_ID")
    out = job.out
    out.mkdir(parents=True)
    try:
        files = [
            *HERE.glob("*.py"),
            HERE / "run.sh",
            HERE.parent / "v5o_gate_transfer/experiment_o.py",
            HERE.parent / "v5n_frozen_rate/n_training.py",
            HERE.parent / "v5d_controls/d_metrics.py",
            PROJECT / "src/holypoly/models/t1_rate.py",
        ]
        plan = dict(
            started=utc(),
            command=sys.argv,
            options=vars(args),
            stages=job.stages,
            source=job.source,
            source_sha256=job.source_hash,
            config_sha256=sha(args.config),
            git=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            bonito=subprocess.check_output(
                ["git", "-C", "src/bonito", "rev-parse", "HEAD"], text=True
            ).strip(),
            code={str(f.relative_to(PROJECT)): sha(f) for f in files},
            python=sys.version,
            numpy=np.__version__,
            pandas=pd.__version__,
            training=False,
            test_evaluated=False,
            smoke=job.smoke,
            nearest=job.nearest,
            input_plan=job.plan,
            label_source=LABEL,
            endpoints=job.endpoints,
            seed=job.plan["training_seed"],
            validation_order=fingerprint(job.full.index),
            selected=len(job.full),
            p4_arms=list(job.rates),
            p4_steps=job.meta["source_steps"],
            p4_beta=BETA,
            rate_source=job.meta["source"],
            rate_receipt_sha256=job.meta["source_sha256"],
            d_receipt_sha256=job.meta["d_receipt_sha256"],
            cap_nt=CAP,
            grid=GRID,
            calibration=(
                "remaining files, 1..100 nt raw, most hits10 "
                "then least nominal MAE then least fraction"
            ),
            bin_frames=BIN_FRAMES,
        )
        if job.nearest:
            device = setup(out, job.plan, plan, gpu)
        write_json(out / "plan.json", plan)
        features = {
            base: phase_features(job.refs[base], gate, job.plan["gate_cut"], job.stride)
            for base, gate in job.gates.items()
        }
        if set(job.stages) & {"p0", "p2"}:
            write_phase(job, features)
        if "p1" in job.stages:
            sweep(job, features)
        if "p5" in job.stages:
            ceilings(job)
        if set(job.stages) & {"p3", "p4"}:
            delta = None
            if job.nearest:
                from p_replay import nearest_increment

                delta = nearest_increment(job, device)
            rate_comparison(job, features, delta)
        saved = {f.name: sha(f) for f in out.iterdir() if f.is_file()}
        check(
            all(
                f"{s}_{k}.tsv" in saved
                for s in job.stages
                for k in ("summary", "reads")
            )
            and ("p2" not in job.stages or "p2_pairs.npz" in saved)
            and (not job.nearest or "nearest_replay.json" in saved),
            "incomplete V5-P results",
        )
        write_json(
            out / "complete.json",
            dict(
                status="complete",
                finished=utc(),
                stages=job.stages,
                training=False,
                smoke=job.smoke,
                nearest=job.nearest,
                test_evaluated=False,
                sha256=saved,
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

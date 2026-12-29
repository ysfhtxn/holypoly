"""CPU-only V5-Q diagnostics from a complete V5-P --nearest validation run."""

import argparse
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from archives import PRIORITIES, read_long
from audit import intact
from cohort import FILE, LABEL, NT, PROJECT, check, local_roots, read_json, sha, table
from experiment_o import read_variant
from main import parent
from mechanism import utc
from mechanism_inputs import NAME
from p_metrics import (
    BETA,
    CAP,
    GLOBAL,
    GRID,
    ID_FIELDS,
    NEAREST,
    pair_index,
    phase_features,
)
from probe import checked
from q_adapt import INPUTS, NEIGHBORS, gate_models, rate_controls
from q_bounds import associations, difficult, reachability
from run import write_json

from holypoly.core.config import ConfigError
from holypoly.training.v5b_sampling import fingerprint

HERE = Path(__file__).resolve().parent


def options():
    """Default to preflight with a simple run name and an explicit source."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", choices=("all", *PRIORITIES), type=str.lower)
    parser.add_argument("--name", required=True)
    parser.add_argument("--source", required=True, help="V5-P all --nearest run name")
    local = Path("configs/local.yaml")
    parser.add_argument(
        "--config",
        type=Path,
        default=local if local.is_file() else Path("configs/default.yaml"),
    )
    parser.add_argument("--neighbors", type=int, default=NEIGHBORS)
    parser.add_argument("--smoke", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if not all(NAME.fullmatch(k) for k in [args.name, args.source]):
        parser.error("use simple run names")
    if args.neighbors < 1:
        parser.error("positive --neighbors required")
    return args, PRIORITIES if args.stage == "all" else (args.stage,)


def aligned_vector(path, ref, field):
    """Require a flat float32 array packed by valid frame and validation read."""
    edges = np.r_[0, ref.valid_frames.to_numpy(np.int64).cumsum()]
    with np.load(path, allow_pickle=False) as saved:
        x = saved[field]
        check(
            np.array_equal(saved["read_ids"], ref.index)
            and np.array_equal(saved["offsets"], edges)
            and x.shape == (edges[-1],)
            and x.dtype == np.float32
            and np.isfinite(x).all(),
            f"unaligned {field} buffer",
        )
    return x.astype(float)


def responses(ref, gate, rate, arms, stride, cut):
    """Check frozen Rate replay and derive affine nt responses retaining any tail."""
    edges, offsets, i = pair_index(ref.valid_frames.to_numpy(np.int64))
    unit = stride / ref.s_used
    check(
        (gate >= 0).all()
        and (gate <= 1).all()
        and np.array_equal(rate[i], rate[i + 1])
        and np.max(abs(rate / ref.alpha.iloc[0] - 1)) <= BETA + 1e-6,
        "unexpected Gate or nearest Rate",
    )
    features = phase_features(ref, gate, cut, stride)
    columns = [
        "frame_bin_start",
        "duration_samples",
        "duration_equiv_nt",
        "even_gate",
        "odd_gate",
        "flip1",
        "signed_gap",
        "add_odd",
    ]
    data = ref.join(features[columns], validate="one_to_one")
    check(ref.gate_sum.gt(0).all(), "invalid archived Gate sum")
    for tag in ("d10", "gate", GLOBAL, "gate_" + GLOBAL, NEAREST, "gate_" + NEAREST):
        check(
            arms[tag][ID_FIELDS].equals(ref[ID_FIELDS]),
            f"changed IDs or metadata for {tag}",
        )
    check(
        arms["d10"].predicted_nt.equals(ref.predicted_nt)
        and arms["d10"].gate_sum.equals(ref.gate_sum),
        "different D10 baseline",
    )
    data["previous_k"] = arms["gate"].fraction
    check(data.previous_k.isin(GRID).all(), "unexpected V5-P coefficient")
    data["constant_nt"] = unit * ref.alpha * ref.gate_sum
    data["constant_gain_nt"] = unit * ref.alpha * data.add_odd
    data["global_nt"] = arms[GLOBAL].predicted_nt
    data["global_gain_nt"] = data.global_nt * data.add_odd / ref.gate_sum
    data["nearest_nt"] = arms[NEAREST].predicted_nt
    change = np.maximum(gate[i] - gate[i + 1], 0) * rate[i + 1]
    data["nearest_gain_nt"] = unit * np.add.reduceat(change, offsets[:-1])
    check(
        np.allclose(
            unit * np.add.reduceat(gate * rate, edges[:-1]),
            data.nearest_nt,
            atol=0.01,
            rtol=0,
        ),
        "nearest integral drift",
    )
    for mode, tag in [
        ("constant", "gate"),
        ("global", "gate_" + GLOBAL),
        ("nearest", "gate_" + NEAREST),
    ]:
        predicted = data[mode + "_nt"] + data.previous_k * data[mode + "_gain_nt"]
        check(
            arms[tag].fraction.equals(data.previous_k)
            and np.allclose(predicted, arms[tag].predicted_nt, atol=1e-5, rtol=0)
            and np.allclose(
                arms[tag].gate_sum,
                ref.gate_sum + data.previous_k * data.add_odd,
                atol=1e-5,
                rtol=0,
            ),
            f"changed V5-P {mode} response",
        )
    data["log_frames"] = np.log(data.valid_frames)
    data["log_speed"] = np.log(data.s_used)
    return data


def prepare(args, stages):
    """Read only the two small result archives, checking lineage and output safety."""
    paths, work, data = local_roots(args.config)
    results = work / paths.results_dir
    source, receipt = parent(results, "v5p_gate_phase", args.source)
    meta = read_json(checked(source, "plan.json", receipt))
    plan = meta["input_plan"]
    check(
        all(
            z["stages"] == list(PRIORITIES)
            and not z["smoke"]
            and z["nearest"]
            and not z["training"]
            and not z["test_evaluated"]
            for z in (meta, receipt)
        )
        and meta["p4_beta"] == BETA
        and meta["cap_nt"] == CAP
        and meta["grid"] == list(GRID)
        and meta["p4_arms"] == [GLOBAL, NEAREST]
        and meta["endpoints"]["d10"]["timing"]["cap_nt"] == CAP
        and meta["validation_order"] == plan["order"]
        and meta["selected"] == plan["selected"]
        and meta["label_source"] == plan["label_source"] == LABEL
        and not plan["test_evaluated"]
        and plan["coordinates"] == "raw sample [start,end)"
        and plan["model_config"]["poly_stride"] == 6
        and not plan["model_config"]["use_exit_bias"],
        "require completed V5-P all --nearest, without --smoke",
    )
    out = results / HERE.name / args.name
    excluded = [
        PROJECT,
        data,
        Path(plan["raw_root"]),
        work / "inputs",
        work / paths.metadata_dir,
        work / paths.models_dir,
    ]
    if paths.pod5_root:
        excluded.append(paths.pod5_root)
    check(
        out.resolve() == out
        and out.is_relative_to(work)
        and not any(out.is_relative_to(k.resolve()) for k in excluded)
        and not out.exists()
        and not out.is_symlink(),
        f"unsafe or existing output {out}",
    )
    origin, rc = parent(
        results, "v5o_gate_transfer", meta["source"], meta["source_sha256"]
    )
    old = read_json(checked(origin, "plan.json", rc))
    check(
        old["input_plan"] == plan
        and old["endpoints"] == meta["endpoints"]
        and not old["smoke"]
        and old["stages"] == list(PRIORITIES),
        "different V5-O parent",
    )
    context = SimpleNamespace(source=origin, plan=plan, head=plan["model_config"])
    ref = read_variant(context, rc, "p2", "d10")
    check(
        ref.cap_nt.eq(CAP).all()
        and ref.rate_beta.eq(0).all()
        and ref[FILE].notna().all()
        and ref[FILE].nunique() > 1
        and ref[NT].isin([0, 20, 40, 60, 80, 100, 150]).all()
        and ref.status.isin(["poly_present", "zero_nt", "failure"]).all()
        and ref.shared_status.eq("failure").equals(ref.status.eq("failure"))
        and ref[NT].eq(150)[ref.focus].all(),
        "invalid D10 reference",
    )
    stride = plan["model_config"]["poly_stride"]
    gate = aligned_vector(checked(origin, "gates.npz", rc), ref, "d10")
    rate = aligned_vector(checked(source, "p4_nearest_rate.npz", receipt), ref, "rate")
    archive = read_long(checked(source, "p4_reads.tsv", receipt))
    arms = {
        k: rows.set_index("read_id") for k, rows in archive.groupby("model", sort=False)
    }
    frame = responses(ref, gate, rate, arms, stride, plan["gate_cut"])
    audit = None
    if "p5" in stages:
        audit = table(checked(source, "p5_reads.tsv", receipt))
        cols = [
            FILE,
            NT,
            "label_source",
            "chunk_start_sample",
            "chunk_end_sample",
            "valid_frames",
            "focus",
        ]
        check(
            audit[cols].equals(ref.loc[ref[NT].eq(150), cols])
            and audit.focus.equals(audit.cohort.eq("short_at_both_speeds"))
            and audit.model.eq("d4").all(),
            "changed historical difficulty panel",
        )
    if args.smoke:
        ids = (
            ref.groupby([NT, FILE])
            .head(1)
            .index.union(ref.index[ref.focus][:1], sort=False)
        )
        small = intact(ref, ids, plan["batch"]).index
        frame = frame.loc[small]
        if audit is not None:
            audit = audit.loc[audit.index.isin(small)]
    print(
        "V5-Q CPU",
        stages,
        "reads",
        len(frame),
        "files",
        frame[FILE].nunique(),
        "prior short",
        int(frame.focus.sum()),
        "neighbors",
        args.neighbors,
        "output",
        out,
    )
    return SimpleNamespace(
        frame=frame,
        source=source,
        source_hash=sha(source / "complete.json"),
        origin=origin,
        out=out,
        meta=meta,
        stages=stages,
        smoke=args.smoke,
        neighbors=args.neighbors,
        stride=stride,
        audit=audit,
    )


def execute(job, args):
    """Write outputs once and sign the requested reports only after success."""
    out = job.out
    out.mkdir(parents=True)
    try:
        files = [
            *HERE.glob("*.py"),
            HERE / "run.sh",
            HERE.parent / "v5p_gate_phase/p_metrics.py",
            HERE.parent / "v5o_gate_transfer/experiment_o.py",
            HERE.parent / "v5d_controls/d_metrics.py",
        ]
        meta = job.meta
        plan = dict(
            started=utc(),
            command=sys.argv,
            options=vars(args),
            stages=job.stages,
            source=job.source,
            source_sha256=job.source_hash,
            origin=job.origin,
            origin_sha256=meta["source_sha256"],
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
            device="cpu",
            training=False,
            smoke=job.smoke,
            test_evaluated=False,
            selected=len(job.frame),
            validation_order=fingerprint(job.frame.index),
            input_plan=meta["input_plan"],
            label_source=LABEL,
            seed=meta["seed"],
            cap_nt=CAP,
            grid=GRID,
            neighbors=job.neighbors,
            features=INPUTS,
            rate_beta=BETA,
            rate_steps=meta["p4_steps"],
            calibration="other files, raw 1..100 nt, max hits10, min MAE, min k",
        )
        write_json(out / "plan.json", plan)
        if set(job.stages) & {"p0", "p1", "p5"}:
            intervals = reachability(job, job.frame)
            if "p1" in job.stages:
                associations(job, job.frame, intervals["constant"])
            if "p5" in job.stages:
                difficult(job, intervals)
        if set(job.stages) & {"p2", "p3", "p4"}:
            models = gate_models(job, job.frame)
            if "p4" in job.stages:
                rate_controls(job, job.frame, models)
        saved = {q.name: sha(q) for q in out.iterdir() if q.is_file()}
        check(
            all(
                f"{stage}_{suffix}.tsv" in saved
                for stage in job.stages
                for suffix in ("summary", "reads")
            ),
            "incomplete V5-Q results",
        )
        write_json(
            out / "complete.json",
            dict(
                status="complete",
                finished=utc(),
                stages=job.stages,
                training=False,
                test_evaluated=False,
                smoke=job.smoke,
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
            print("Preflight only. No signals, manifests, weights, GPU or writes.")
    except (ConfigError, ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc

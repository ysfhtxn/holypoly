"""V5-C IX. Validation-only CPU diagnostics for length ceilings and global alpha."""

import argparse
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from alpha_audit import BINS, adaptive, conflict, derivatives, gradient_check
from archives import PRIORITIES, read_long
from ceiling_metrics import (
    BAND,
    SPEEDS,
    bounds,
    decompose,
    duration,
    gate_effects,
    timing,
)
from cohort import (
    CLASSES,
    FILE,
    LABEL,
    NT,
    PROJECT,
    check,
    local_roots,
    read_json,
    sha,
    table,
)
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
COMMON = [
    NT,
    FILE,
    "split",
    "label_source",
    "s_local",
    "valid_frames",
    "quality_tier",
    "chunk_start_sample",
    "chunk_end_sample",
    "sample_rate_hz",
    "platform_coverage",
]
TIMING = [
    "label_status",
    "speed_reliability",
    "speed_log_sd",
    "head_fallback",
    "selected_after_head",
    "raw_signal_length",
    "matching_spans",
    "has_platform",
    "platform_samples",
    "right_edge_unknown",
    "cross_head_platform",
    "endpoint",
    "internal_interruption",
    "uncertain_boundary",
    "multiple_platforms",
    "move_anomaly",
    *["s_" + name for name in SPEEDS],
]


def options():
    """Select one priority or the full CPU suite. Only --run can create outputs."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", type=str.lower, choices=("all", *PRIORITIES))
    parser.add_argument(
        "--source", required=True, help="completed stage VIII P5 run name"
    )
    parser.add_argument("--name", required=True)
    local = Path("configs/local.yaml")
    parser.add_argument(
        "--config",
        type=Path,
        default=local if local.is_file() else Path("configs/default.yaml"),
    )
    parser.add_argument("--min-cell", type=int, default=16)
    parser.add_argument("--smoke", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if (
        not all(NAME.fullmatch(x) for x in (args.source, args.name))
        or args.min_cell < 1
    ):
        parser.error("use simple names and a positive --min-cell")
    return args


def destination(work, results, deny, name):
    """Refuse reuse, redirects and destinations within any known input tree."""
    out = results / HERE.name / name
    check(
        out.resolve() == out
        and out.is_relative_to(work)
        and not any(out.is_relative_to(p) for p in deny)
        and not out.exists()
        and not out.is_symlink(),
        "unsafe or existing output, use a fresh --name",
    )
    return out


def load_controls(results, root, receipt, meta):
    """Follow completion files by digest, allowing a changed mount."""
    plan = meta["input_plan"]
    sources = {root.parent.name: sha(root / "complete.json")}
    prior = meta
    for stage in ("v5c_gate_readout", "v5c_gate_saturation", "v5c_gate_transition"):
        base, rc = parent(results, stage, prior["source"], prior["source_sha256"])
        sources[stage] = prior["source_sha256"]
        prior = read_json(checked(base, "plan.json", rc))
        check(
            not prior["smoke"]
            and not rc["smoke"]
            and not prior["training"]
            and not prior["test_evaluated"]
            and prior["input_plan"] == plan
            and prior["controls"] == meta["controls"]
            and prior["trace_sha256"] == meta["trace_sha256"]
            and prior["stages"] == rc["stages"] == list(PRIORITIES),
            f"incompatible {stage} source",
        )
        if stage == "v5c_gate_readout":
            check(prior["options"]["full_validation"], "incomplete natural panel")
            natural = table(checked(base, "natural.tsv", rc))
            timing_hash = prior["timing_sha256"]
    scores = read_long(checked(base, "p5_reads.tsv", rc))
    qc, rc = parent(results, "v5b_length_mechanism", plan["output"], timing_hash)
    sources[qc.parent.name] = timing_hash
    path = checked(qc, "08_summary/read_decomposition.tsv", rc)
    # No predictions, Gate activations or timing corrections from the V5-B model.
    evidence = pd.read_csv(
        path,
        sep="\t",
        usecols=[ID, *COMMON, *TIMING],
        dtype={ID: str, FILE: str},
        float_precision="round_trip",
    ).set_index(ID)
    check(
        evidence.index.is_unique and natural[COMMON].equals(evidence[COMMON]),
        "timing archive order, coordinates or labels changed",
    )
    full = natural.join(evidence[TIMING])
    gradients = read_long(checked(root, "p5_reads.tsv", receipt))
    ids = table(checked(root, "p5_panel.tsv", receipt))
    check(
        len(ids) == meta["gradient_n"]
        and ids.index.isin(full.index).all()
        and ids[[NT, FILE, "role"]].equals(full.loc[ids.index, [NT, FILE, "role"]])
        and len(gradients) == len(ids) * len(MODELS)
        and gradients.forward_batch.eq(plan["batch"]).all()
        and all(
            gradients[gradients.model.eq(m)]
            .set_index(ID)[["group", "pair"]]
            .equals(ids[["group", "pair"]])
            for m in MODELS
        ),
        "incomplete stage VIII batched gradient panel",
    )
    return full, scores, gradients, sources


def endpoints(full, scores, plan):
    """Verify all read identities and recover trained alpha for each endpoint."""
    check(
        len(full) == plan["selected"]
        and fingerprint(full.index) == plan["order"]
        and full.split.eq("validation").all()
        and full.label_source.eq(LABEL).all()
        and full[NT].ge(0).all()
        and full[FILE].notna().all()
        and set(full.role) == {"calibration", "evaluation"}
        and full.label_status.eq(
            np.where(full[NT].eq(0), "zero_nt", "poly_present")
        ).all()
        and full.samples.eq(full.chunk_end_sample - full.chunk_start_sample).all()
        and full.chunk_start_sample.ge(0).all()
        and full.samples.gt(0).all()
        and full.chunk_end_sample.eq(full.raw_signal_length).all()
        and full.s_train_median.eq(plan["train_median"]).all()
        and np.isfinite(full[["speed_log_sd", "platform_coverage"]]).all().all()
        and len(scores) == len(full) * len(MODELS)
        and not scores.duplicated(["model", ID]).any(),
        "invalid validation records, duplicate scores or incompatible reference",
    )
    for column in ["sample_rate_hz", "s_local", *["s_" + name for name in SPEEDS]]:
        check(
            np.isfinite(full[column]).all() and full[column].gt(0).all(),
            f"invalid timing column {column}",
        )
    fields = [
        NT,
        "label_source",
        "quality_tier",
        "s_local",
        "valid_frames",
        "speed_reliability",
        "platform_coverage",
        "has_platform",
        "samples",
        "sample_rate_hz",
    ]
    pieces = []
    for tag in MODELS:
        part = scores[scores.model.eq(tag)].set_index(ID).loc[full.index]
        check(
            part[fields].equals(full[fields])
            and part.alpha.nunique() == 1
            and part.alpha.gt(0).all()
            and part.status.isin(CLASSES).all()
            and part.status.equals(full[tag + "_status"])
            and part.gate_frames.equals(full[tag + "_gate_frames"])
            and part.predicted_nt.equals(full[tag + "_predicted_nt"])
            and part.predicted_nt.ge(0).all(),
            f"{tag} archived prediction drift",
        )
        pieces.append(
            full.join(
                part[
                    [
                        "model",
                        "status",
                        "alpha",
                        "predicted_nt",
                        "gate_frames",
                        "template_nt",
                    ]
                ]
            ).reset_index()
        )
    return pd.concat(pieces, ignore_index=True)


def prepare(args):
    """Verify inputs without touching raw sequencing data or checkpoints."""
    paths, work, data = local_roots(args.config)
    results = work / paths.results_dir
    root, receipt = parent(results, "v5c_gate_validation", args.source)
    meta = read_json(checked(root, "plan.json", receipt))
    plan = meta["input_plan"]
    config = plan["model_config"]
    check(
        not receipt["smoke"]
        and not meta["smoke"]
        and meta["options"]["full_validation"]
        and meta["stages"] == receipt["stages"]
        and "p5" in meta["stages"]
        and not meta["training"]
        and not meta["test_evaluated"]
        and meta["arms"] == [[tag, "tuned"] for tag in MODELS]
        and all(meta["controls"][m]["rate_beta"] == 0 for m in MODELS)
        and config["poly_stride"] == 6
        and not config["use_exit_bias"]
        and plan["coordinates"] == "raw sample [start,end)",
        "need a completed, full stage VIII P5 archive with alpha-only endpoints",
    )
    deny = [
        data,
        PROJECT,
        Path(plan["raw_root"]).resolve(),
        work / "models",
        work / "metadata",
        work / "inputs",
    ]
    if paths.pod5_root:
        deny.append(paths.pod5_root.resolve())
    out = destination(work, results, deny, args.name)
    full, scores, gradients, sources = load_controls(results, root, receipt, meta)
    frame = endpoints(full, scores, plan)
    df = derivatives(decompose(frame, config), plan["loss"])
    audit = gradient_check(df, gradients)
    stages = PRIORITIES if args.stage == "all" else (args.stage,)
    if args.smoke:
        ids = full.groupby([FILE, NT, "role"], sort=False).head(4).index
        df = df[df[ID].isin(ids)].copy()
    print("CPU only", stages, "source", root, "output", out)
    print(
        "Validation reads",
        df[ID].nunique(),
        "of",
        len(full),
        "files",
        df[FILE].nunique(),
        "gradient checks",
        len(audit),
        "max abs delta",
        audit.abs_delta.max(),
    )
    return SimpleNamespace(
        rows=df,
        audit=audit,
        stages=stages,
        out=out,
        root=root,
        sources=sources,
        plan=plan,
        controls=meta["controls"],
        seed=meta["seed"],
    )


def analyze(job, minimum):
    """Keep P0–P5 runnable individually from the same immutable inputs."""
    rows, out = job.rows, job.out
    config = job.plan["model_config"]
    operations = {
        "p0": lambda: bounds(rows, out),
        "p1": lambda: timing(rows, config, out),
        "p2": lambda: duration(rows, config, out),
        "p3": lambda: adaptive(rows, job.controls, minimum, out),
        "p4": lambda: conflict(rows, job.controls, job.audit, out),
        "p5": lambda: gate_effects(rows, out),
    }
    for stage in job.stages:
        operations[stage]()
        print(stage, "done")


def execute(job, args):
    """Publish new external TSV files with provenance and completion hashes."""
    out = job.out
    out.mkdir(parents=True)
    try:
        record = dict(
            started=utc(),
            options=vars(args),
            command=sys.argv,
            config_sha256=sha(args.config),
            source=job.root,
            source_sha256=job.sources["v5c_gate_validation"],
            sources=job.sources,
            stages=job.stages,
            input_plan=job.plan,
            controls=job.controls,
            device="cpu",
            seed=job.seed,
            smoke=args.smoke,
            training=False,
            test_evaluated=False,
            label_source=LABEL,
            selected=job.rows[ID].nunique(),
            order=fingerprint(job.rows[ID].unique()),
            tolerance_nt=BAND,
            calibration_bins=BINS,
            python=sys.version,
            numpy=np.__version__,
            pandas=pd.__version__,
            git=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            bonito=subprocess.check_output(
                ["git", "-C", "src/bonito", "rev-parse", "HEAD"], text=True
            ).strip(),
            code={p.name: sha(p) for p in HERE.iterdir() if p.suffix in (".py", ".sh")},
        )
        write_json(out / "plan.json", record)
        analyze(job, args.min_cell)
        files = {p.name: sha(p) for p in out.iterdir() if p.is_file()}
        check(
            all(
                f"{s}_{k}.tsv" in files
                for s in job.stages
                for k in ("summary", "reads")
            ),
            "missing priority result",
        )
        write_json(
            out / "complete.json",
            dict(
                status="complete",
                finished=utc(),
                stages=job.stages,
                smoke=args.smoke,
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
            execute(job, args)
        else:
            print("Preflight only. No signals, weights, manifests, GPU or output.")
    except (ConfigError, ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc

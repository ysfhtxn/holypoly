"""V5-C X. CPU-only validation diagnostics for the archived C2 endpoint."""

import argparse
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from alpha_audit import BINS, derivatives
from archives import PRIORITIES, read_long
from calibration_folds import LOFO, early_zero, fit_predictions, publish
from ceiling_metrics import BAND
from cohort import CLASSES, FILE, LABEL, NT, PROJECT, check, local_roots, read_json, sha
from length_checks import WEIGHTS, long_reads, weight_scan
from main import parent
from measures import save_table
from mechanism import utc
from mechanism_inputs import NAME
from probe import checked
from run import write_json
from window_metrics import ID

from holypoly.core.config import ConfigError
from holypoly.training.v5b_sampling import fingerprint

HERE = Path(__file__).resolve().parent
CEILING = "v5c_length_ceiling"
EARLY = "v5c_gate_validation"


def options():
    """Require explicit source names and a fresh external output for each run."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", type=str.lower, choices=("all", *PRIORITIES))
    parser.add_argument("--source", required=True, help="stage IX all run")
    parser.add_argument("--early-source", help="stage VIII P1 early features, for P0")
    parser.add_argument("--name", required=True)
    local = Path("configs/local.yaml")
    parser.add_argument(
        "--config",
        type=Path,
        default=local if local.is_file() else Path("configs/default.yaml"),
    )
    parser.add_argument("--ridge", type=float, default=10.0)
    parser.add_argument("--smoke", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    names = [args.source, args.name]
    if args.early_source is not None:
        names.append(args.early_source)
    if not all(NAME.fullmatch(n) for n in names):
        parser.error("use simple run names")
    if args.stage in ("p0", "all") and not args.early_source:
        parser.error("--early-source is required for P0")
    if not np.isfinite(args.ridge) or args.ridge <= 0:
        parser.error("use a finite positive --ridge")
    return args


def destination(work, results, deny, name):
    """Forbid redirects, existing runs and paths within any input directory."""
    out = results / HERE.name / name
    check(
        out.resolve() == out
        and out.is_relative_to(work)
        and not any(out.is_relative_to(path) for path in deny)
        and not out.exists()
        and not out.is_symlink(),
        "unsafe or existing output, use a fresh --name",
    )
    return out


def aligned(rows, part, keys):
    """Align by unique read IDs and check common metadata before using any values."""
    check(
        part.index.is_unique and set(part.index) == set(rows.index),
        "missing, foreign or duplicate read",
    )
    ordered = part.loc[rows.index]
    check(ordered[keys].equals(rows[keys]), "read metadata drift")
    return ordered


def source_rows(root, receipt, meta):
    """Check the IX tables consumed by X and reconstruct the verified C2 panel."""
    plan = meta["input_plan"]
    check(
        not receipt["smoke"]
        and not meta["smoke"]
        and receipt["stages"] == meta["stages"] == list(PRIORITIES)
        and not meta["training"]
        and not meta["test_evaluated"]
        and not plan["test_evaluated"]
        and plan["coordinates"] == "raw sample [start,end)"
        and meta["controls"]["c2"]["cap_nt"] == 150
        and meta["controls"]["c2"]["rate_beta"] == 0
        and not plan["model_config"]["use_exit_bias"]
        and plan["model_config"]["poly_stride"] == 6
        and meta["label_source"] == plan["label_source"] == LABEL
        and meta["calibration_bins"] == BINS
        and meta["tolerance_nt"] == BAND,
        "need a complete Stage IX all archive on validation",
    )

    def c2(stage):
        """Read one hash-checked archive and retain the C2 endpoint only."""
        frame = read_long(checked(root, stage + "_reads.tsv", receipt))
        return frame.loc[frame.model.eq("c2")].set_index(ID)

    df = c2("p0")
    check(
        df.index.is_unique
        and not df.index.hasnans
        and len(df) == meta["selected"] == plan["selected"]
        and fingerprint(df.index) == meta["order"] == plan["order"]
        and df[NT].between(0, 150).all()
        and df[FILE].notna().all()
        and df[FILE].nunique() > 1
        and df.label_source.eq(LABEL).all()
        and df.label_status.eq(np.where(df[NT].eq(0), "zero_nt", "poly_present")).all()
        and df.status.isin(CLASSES).all()
        and df.valid_frames.gt(0).all()
        and df.s_used.gt(0).all()
        and df.predicted_nt.ge(0).all(),
        "incompatible C2 validation panel",
    )
    common = [NT, "quality_tier", "status"]
    speeds = c2("p1")
    reliable = aligned(
        df, speeds[speeds.method.eq("reliability")], common + ["s_local"]
    )
    duration = aligned(
        df, c2("p2"), common + ["samples", "valid_frames", "predicted_nt", "s_used"]
    )
    alpha = c2("p3")
    alpha = aligned(df, alpha[alpha.protocol.eq(LOFO)], common + [FILE, "predicted_nt"])
    grad = aligned(df, c2("p4"), common + [FILE, "label_status", "predicted_nt"])
    check(
        reliable.reference_nt.equals(df.predicted_nt)
        and reliable.alternative_speed.gt(0).all()
        and np.allclose(
            reliable.output_nt,
            df.predicted_nt * (df.s_used / reliable.alternative_speed),
        )
        and alpha.fold.equals(df[FILE])
        and alpha.native_nt.equals(df.predicted_nt)
        and duration.maximum_nt.equals(df.maximum_nt)
        and np.allclose(
            derivatives(df, plan["loss"]).d_loss_d_log_alpha, grad.d_loss_d_log_alpha
        ),
        "timing, gradient or fold drift",
    )
    rows = df.assign(
        reliable_nt=reliable.output_nt,
        reliable_speed=reliable.alternative_speed,
        speed_log_sd=reliable.speed_log_sd,
        ix_signal=alpha.speed_signal_nt,
        ix_duration=alpha.speed_signal_duration_nt,
        d_loss_d_log_alpha=grad.d_loss_d_log_alpha,
    ).join(
        duration[
            [
                "platform_coverage",
                "required_extra_ms",
                "right_edge_unknown",
                "internal_interruption",
                "train_median_max_nt",
                "candidate_ms",
                "effective_ms",
            ]
        ]
    )
    check(
        np.isfinite(
            rows[
                [
                    "s_used",
                    "speed_log_sd",
                    "predicted_nt",
                    "platform_coverage",
                    "reliable_nt",
                    "d_loss_d_log_alpha",
                    "train_median_max_nt",
                ]
            ]
        )
        .all()
        .all(),
        "invalid archived measurement",
    )
    return rows


def early_inputs(root, meta, rows):
    """Audit VIII's P1 artifacts separately even if its later P5 was interrupted."""
    check(root.resolve() == root, "unsafe early archive")
    receipt = root / "complete.json"
    completed = receipt.is_file()
    if completed:
        _, done = parent(root.parent.parent, EARLY, root.name)
        check("p1" in done["stages"] and not done["smoke"], "need full P1 archive")
    hashes = {}

    def artifact(key):
        """Hash every consumed file and enforce parent signatures when available."""
        path = root / key
        check(path.resolve() == path and path.is_file(), f"missing early input {path}")
        hashes[key] = sha(path)
        if completed:
            check(done["sha256"][key] == hashes[key], f"changed early input {key}")
        return path

    old = read_json(artifact("plan.json"))
    check(
        "p1" in old["stages"]
        and old["options"]["full_validation"]
        and not old["smoke"]
        and not old["training"]
        and not old["test_evaluated"]
        and old["source_sha256"] == meta["sources"]["v5c_gate_readout"]
        and old["input_plan"] == meta["input_plan"]
        and old["controls"] == meta["controls"]
        and old["natural_n"] == old["validation_n"] == len(rows)
        and old["natural_order"] == fingerprint(rows.index),
        "early features must share the full Stage VII source with IX",
    )
    with np.load(artifact("early_features.npz"), allow_pickle=False) as source:
        check(np.array_equal(source["read_ids"], rows.index), "early feature ID drift")
        vectors = source["transformer_1"]
    calls = early_zero(rows, vectors)
    prev = read_long(artifact("p1_reads.tsv"))
    prev = aligned(
        rows,
        prev[prev.feature.eq("transformer_1")].set_index(ID),
        [FILE, NT, "quality_tier"],
    )
    check(
        calls.fold.equals(prev.fold)
        and calls.early_status.equals(prev.status)
        and calls.calibration_n.equals(prev.calibration_n)
        and np.allclose(calls.score, prev.score, rtol=0, atol=1e-4)
        and np.allclose(calls.threshold, prev.threshold, rtol=0, atol=1e-4),
        "Stage VIII P1 projection, threshold or status drift",
    )
    print("Stage VIII P1 replay matched", len(rows), "reads")
    if not completed:
        print("Stage VIII has no final receipt. Using independently replayed P1 only.")
    return (
        calls,
        vectors,
        dict(
            source=root,
            completed=completed,
            sha256=hashes,
            replay_n=len(rows),
            max_score_delta=float((calls.score - prev.score).abs().max()),
            max_threshold_delta=float((calls.threshold - prev.threshold).abs().max()),
        ),
    )


def prepare(args):
    """Preflight archives and safety constraints without writing any output."""
    paths, work, data = local_roots(args.config)
    results = work / paths.results_dir
    root, done = parent(results, CEILING, args.source)
    meta = read_json(checked(root, "plan.json", done))
    plan = meta["input_plan"]
    deny = [
        PROJECT,
        data,
        Path(plan["raw_root"]).resolve(),
        work / paths.models_dir,
        work / paths.metadata_dir,
        work / "inputs",
    ]
    if paths.pod5_root:
        deny.append(paths.pod5_root.resolve())
    out = destination(work, results, deny, args.name)
    stages = PRIORITIES if args.stage == "all" else (args.stage,)
    rows = source_rows(root, done, meta)
    early = calls = None
    if "p0" in stages:
        calls, vectors, early = early_inputs(
            results / EARLY / args.early_source, meta, rows
        )
    if args.smoke:
        subset = rows.groupby([FILE, NT, "role"], sort=False).head(4)
        if calls is not None:
            calls = early_zero(subset, vectors[rows.index.get_indexer(subset.index)])
        rows = subset
    print(
        "CPU", stages, "C2 validation reads", len(rows), "files", rows[FILE].nunique()
    )
    print("Source", root, "output", out)
    return SimpleNamespace(
        rows=rows,
        calls=calls,
        early=early,
        root=root,
        receipt=sha(root / "complete.json"),
        stages=stages,
        meta=meta,
        out=out,
    )


def analyze(job, args):
    """Reuse fits across priorities and verify the existing cross-file reference."""
    out, rows = job.out, job.rows
    metrics = tuple(s for s in job.stages if s in PRIORITIES[:4])
    if metrics:
        predictions, audit = fit_predictions(
            rows, metrics, job.meta["options"]["min_cell"], args.ridge
        )
        if not args.smoke:
            replay = predictions[predictions.protocol.eq(LOFO)].loc[rows.index]
            check(
                np.allclose(replay.local_bin_signal, rows.ix_signal, rtol=0, atol=1e-8)
                and np.allclose(
                    replay.local_bin_duration, rows.ix_duration, rtol=0, atol=1e-8
                ),
                "Stage IX binned-alpha replay drift",
            )
        save_table(audit, out / "calibration_folds.tsv")
        for stage in metrics:
            publish(predictions, stage, out, job.calls)
            print(stage, "done")
    if "p4" in job.stages:
        weight_scan(rows, job.meta["input_plan"]["loss"], out)
        print("p4 done")
    if "p5" in job.stages:
        long_reads(rows, out)
        print("p5 done")


def execute(job, args):
    """Create one fresh external run, publishing the receipt after all tables."""
    out = job.out
    out.mkdir(parents=True)
    try:
        record = dict(
            started=utc(),
            command=sys.argv,
            options=vars(args),
            config_sha256=sha(args.config),
            stages=job.stages,
            source=job.root,
            source_sha256=job.receipt,
            early=job.early,
            input_plan=job.meta["input_plan"],
            controls=job.meta["controls"],
            model="c2",
            device="cpu",
            seed=job.meta["seed"],
            smoke=args.smoke,
            training=False,
            test_evaluated=False,
            label_source=LABEL,
            selected=len(job.rows),
            order=fingerprint(job.rows.index),
            tolerance_nt=BAND,
            calibration_bins=BINS,
            min_cell=job.meta["options"]["min_cell"],
            zero_weights=WEIGHTS,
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
        analyze(job, args)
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
            print("Preflight only. No output, raw signals, weights, manifests or GPU.")
    except (ConfigError, ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc

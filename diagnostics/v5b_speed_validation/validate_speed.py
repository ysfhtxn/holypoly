"""Evaluate Max and Union on archived validation reads, CPU only."""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from cohort import (
    CLASSES,
    LABEL,
    NT,
    PROJECT,
    check,
    local_roots,
    read_json,
    sha,
    table,
)
from counterfactual import META
from crossval import FOLDS, STRATA, validate
from main import parent
from mechanism import utc
from mechanism_inputs import NAME
from probe import checked
from robustness import load_stress, stress
from run import write_json
from speed_grid import baseline, candidates, grid, predict, regressions, sensitivity

from holypoly.training.v5b_sampling import fingerprint

HERE = Path(__file__).resolve().parent
ALL = tuple(f"p{i}" for i in range(6))


def options():
    """Require explicit execution, a new run name and positive sweep steps."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", choices=("all", *ALL))
    parser.add_argument(
        "--source", required=True, help="completed v5b_speed_limits all run"
    )
    parser.add_argument("--name", required=True)
    local = Path("configs/local.yaml")
    parser.add_argument(
        "--config",
        type=Path,
        default=local if local.is_file() else Path("configs/default.yaml"),
    )
    parser.add_argument("--seed", type=int, default=20261226)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--offset-ms", type=float, default=50)
    parser.add_argument("--sd-step", type=float, default=0.025)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="eight reads per speed/length stratum and 50 draws",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if not (NAME.fullmatch(args.source) and NAME.fullmatch(args.name)):
        parser.error("invalid name")
    if args.seed < 0 or args.bootstrap < 2:
        parser.error("need a nonnegative seed and at least two bootstrap draws")
    return args, ALL if args.stage == "all" else (args.stage,)


def sources(args, stages):
    """Verify the two result receipts and archived model and split identities."""
    paths, work, data = local_roots(args.config)
    results = work / paths.results_dir
    out = results / HERE.name / args.name
    roots = [PROJECT, data, work / "inputs", work / "metadata", work / "models"]
    if paths.pod5_root:
        roots.append(paths.pod5_root.resolve())
    check(
        out.resolve() == out
        and out.is_relative_to(work)
        and not any(out.is_relative_to(r) for r in roots),
        "unsafe output directory",
    )
    check(not out.exists() and not out.is_symlink(), f"use a new name, {out} exists")
    src, done = parent(results, "v5b_speed_limits", args.source)
    prior = read_json(checked(src, "plan.json", done))
    plan = prior["input_plan"]
    check(
        not done["smoke"]
        and not prior["smoke"]
        and not prior["test_evaluated"]
        and not plan["test_evaluated"]
        and set(done["stages"]) == set(ALL)
        and plan["order"] == prior["order"]
        and not plan["model_config"]["use_exit_bias"]
        and not out.is_relative_to(Path(plan["raw_root"]).resolve()),
        "use a full speed limits run",
    )
    rows = table(checked(src, "p1_reads.tsv", done))
    ramp = prior["options"]["ramp_ms"]
    sd = plan["settings"]["rules"]["speed_log_sd_limit"]
    params = (*ramp, sd)
    sweep = grid(ramp, sd, args.offset_ms, args.sd_step)
    check(
        fingerprint(rows.index) == prior["order"]
        and rows.label_source.eq(LABEL).all()
        and rows.shared_status.isin(CLASSES).all()
        and rows.speed_reliability.isin(["stable", "variable"]).all()
        and (rows.s_local > 0).all()
        and (rows.duration_ms > 0).all()
        and (rows.speed_log_sd >= 0).all()
        and np.isfinite(
            rows[[NT, "prediction_nt", "duration_ms", "speed_log_sd", "s_local"]]
        )
        .all()
        .all()
        and (rows.prediction_nt >= 0).all()
        and plan["train_median"] > 0,
        "bad native inputs",
    )
    controls = predict(rows, plan, params, ("local", "duration", "dispersion"))
    for arm in controls:
        check(
            np.allclose(controls[arm], rows["nt_" + arm], rtol=0, atol=1e-6),
            f"archived {arm} drift",
        )
    extra = None
    if {"p4", "p5"}.intersection(stages):
        root, receipt = parent(
            results, "v5b_gate_transfer", prior["source"], prior["source_sha256"]
        )
        link = read_json(checked(root, "plan.json", receipt))
        check(
            not receipt["smoke"]
            and not link["test_evaluated"]
            and link["input_plan"] == plan
            and all(
                link[k] == prior[k] for k in ("order", "panel_order", "original_sha256")
            ),
            "different original or validation panel",
        )
        native = table(checked(root, "p4_reads.tsv", receipt))
        keys = [key for key in META if key != "speed_reliability"]
        check(
            rows[keys].equals(native[keys])
            and np.allclose(
                rows.prediction_nt, native.prediction_nt, atol=1e-6, rtol=0
            ),
            "transfer baseline changed",
        )
        rows = rows.join(
            native[["move_anomaly", "right_edge_unknown", "uncertain_boundary"]]
        )
        if "p5" in stages:
            panel = table(checked(root, "panel.tsv", receipt))
            extreme = table(checked(root, "p3_summary.tsv", receipt))
            check(
                fingerprint(panel.index) == prior["panel_order"]
                and len(extreme) == 10
                and extreme.index.isin(panel.index).all()
                and extreme[NT].eq(150).all()
                and np.allclose(
                    rows.loc[extreme.index, "prediction_nt"],
                    extreme.prediction_nt,
                    rtol=0,
                    atol=0.01,
                ),
                "invalid extreme panel",
            )
            obs = load_stress(
                checked(src, "p3_reads.tsv", done),
                checked(root, "p5_reads.tsv", receipt),
                rows,
                panel.index,
                plan,
                link,
            )
            if args.smoke:
                keep = panel.groupby(NT).head(4).index.union(extreme.index)
                obs = obs[obs.read_id.isin(keep)].reset_index(drop=True)
            extra = (rows.loc[obs.read_id.unique()], obs, extreme)
    if args.smoke:
        rows = rows.groupby(STRATA).head(8)
    if "p3" in stages:
        check(
            rows.groupby(STRATA).size().min() >= FOLDS, "not enough reads per stratum"
        )
    reps = min(args.bootstrap, 50) if args.smoke else args.bootstrap
    print(
        "CPU",
        stages,
        "validation",
        len(rows),
        "P5 panel",
        0 if extra is None else len(extra[0]),
        "P3 draws",
        reps if "p3" in stages else 0,
        "output",
        out,
    )
    return out, src, prior, rows, extra, params, sweep, reps


def evaluate(stages, rows, extra, params, sweep, reps, seed, plan, out):
    """Use fixed weights for risk analyses and keep fold optimization separate."""
    fixed = predict(rows, plan, params)
    if {"p1", "p2", "p3"}.intersection(stages):
        values, config = candidates(rows, plan, sweep)
    for stage in stages:
        if stage == "p0":
            baseline(rows, plan, params, out)
        elif stage in ("p1", "p2"):
            sensitivity(rows, values, config, params, stage, out)
        elif stage == "p3":
            validate(rows, fixed, values, config, reps, seed, out)
        elif stage == "p4":
            regressions(rows, fixed, params, out)
        elif stage == "p5":
            stress(*extra, plan, params, out)


def execute(args, stages, inputs):
    """Write only under a fresh external run, including seeds and archive hashes."""
    out, src, prior, rows, extra, params, sweep, reps = inputs
    plan = prior["input_plan"]
    out.mkdir(parents=True)
    try:
        record = dict(
            started=utc(),
            source=src,
            source_sha256=sha(src / "complete.json"),
            input_plan=plan,
            original_sha256=prior["original_sha256"],
            device="cpu",
            stages=stages,
            options=vars(args),
            smoke=args.smoke,
            test_evaluated=False,
            order=fingerprint(rows.index),
            panel_order=fingerprint(extra[0].index) if extra else None,
            fixed=params,
            grid=sweep,
            folds=FOLDS,
            draws=reps,
            bootstrap_seed=args.seed + 1,
            command=sys.argv,
            config_sha256=sha(args.config),
            python=sys.version,
            numpy=np.__version__,
            pandas=pd.__version__,
            git=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            bonito=subprocess.check_output(
                ["git", "-C", "src/bonito", "rev-parse", "HEAD"], text=True
            ).strip(),
            code={p.name: sha(p) for p in [*HERE.glob("*.py"), HERE / "run.sh"]},
        )
        write_json(out / "plan.json", record)
        evaluate(stages, rows, extra, params, sweep, reps, args.seed, plan, out)
        hashes = {p.name: sha(p) for p in out.iterdir() if p.is_file()}
        write_json(
            out / "complete.json",
            dict(
                status="complete",
                finished=utc(),
                stages=stages,
                smoke=args.smoke,
                test_evaluated=False,
                sha256=hashes,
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
    args, stages = options()
    inputs = sources(args, stages)
    if args.run:
        execute(args, stages, inputs)
    else:
        print("Preflight only. No signals, trained weights, GPU, manifests or outputs.")

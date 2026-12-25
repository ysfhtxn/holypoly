"""CPU-only P0-P5 diagnostics on previously completed validation tables."""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from boundaries import aligned, boundary, context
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
from counterfactual import GRID, capacity, components, policies, score
from main import parent
from mechanism import utc
from mechanism_inputs import NAME
from probe import checked
from quick import FIELDS
from run import write_json

from holypoly.training.v5b_sampling import fingerprint

HERE = Path(__file__).resolve().parent
ALL = tuple(f"p{i}" for i in range(6))


def options():
    """Only explicitly requested runs write external results."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", choices=("all", *ALL))
    parser.add_argument(
        "--source", required=True, help="completed v5b_gate_transfer all run"
    )
    parser.add_argument("--name", required=True)
    local = Path("configs/local.yaml")
    parser.add_argument(
        "--config",
        type=Path,
        default=local if local.is_file() else Path("configs/default.yaml"),
    )
    parser.add_argument(
        "--ramp-ms",
        type=float,
        nargs=2,
        default=(300.0, 500.0),
        metavar=("LOW", "HIGH"),
    )
    parser.add_argument("--gate-mix", type=float, default=0.10)
    parser.add_argument("--rate-mix", type=float, default=0.25)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="first 16 reads per nominal group in each cohort",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if not (NAME.fullmatch(args.source) and NAME.fullmatch(args.name)):
        parser.error("invalid source or output name")
    a, b = args.ramp_ms
    if not (
        0 <= a < b < np.inf and 0 <= args.gate_mix <= 1 and 0 <= args.rate_mix <= 1
    ):
        parser.error("require 0 <= LOW < HIGH and mixing coefficients in [0,1]")
    return args, ALL if args.stage == "all" else (args.stage,)


def timing(results, previous, base, plan):
    """Recover log dispersion without using the older model predictions."""
    for group in ("v5b_length_followup", "v5b_length_mechanism"):
        root, done = parent(
            results, group, previous["source"], previous["source_sha256"]
        )
        previous = read_json(checked(root, "plan.json", done))
    keys = ["speed_log_sd", "s_train_median", "reliability_weight"]
    frame = pd.read_csv(
        checked(root, "08_summary/read_decomposition.tsv", done),
        sep="\t",
        dtype={"read_id": str, FILE: str},
        float_precision="round_trip",
        usecols=["read_id", "split", *FIELDS, *keys],
    ).set_index("read_id")
    check(
        frame.split.eq("validation").all()
        and frame[FIELDS].equals(base[FIELDS])
        and previous["settings"] == plan["settings"]
        and np.allclose(frame.s_train_median, plan["train_median"]),
        "different timing cohort or median",
    )
    return frame[keys]


def prepare(args, stages):
    """Verify hashes, model identity, validation order and intervention anchors."""
    paths, work, data = local_roots(args.config)
    results = work / paths.results_dir
    out = results / HERE.name / args.name
    roots = [data, PROJECT, work / "inputs", work / "metadata", work / "models"]
    if paths.pod5_root:
        roots.append(paths.pod5_root.resolve())
    check(
        out.resolve() == out
        and out.is_relative_to(work)
        and not any(out.is_relative_to(r) for r in roots),
        "unsafe output path",
    )
    check(not out.exists() and not out.is_symlink(), f"use a fresh name, {out} exists")
    src, done = parent(results, "v5b_gate_transfer", args.source)
    prior = read_json(checked(src, "plan.json", done))
    check(
        not done["smoke"]
        and not prior["smoke"]
        and not prior["test_evaluated"]
        and set(done["stages"]) == set(ALL),
        "use the complete transfer all run",
    )
    training, receipt = parent(
        results, "v5b_length_limits", prior["training_source"], prior["training_sha256"]
    )
    previous = read_json(checked(training, "plan.json", receipt))
    plan = previous["input_plan"]
    cfg = plan["model_config"]
    check(
        not receipt["smoke"]
        and not previous["test_evaluated"]
        and not plan["test_evaluated"]
        and plan == prior["input_plan"]
        and receipt["sha256"]["training/original/final.pt"] == prior["original_sha256"]
        and cfg["length_head_type"] == "gated_rate_integral"
        and not cfg["use_exit_bias"]
        and 0 <= cfg["rate_beta"] < 1
        and cfg["poly_stride"] > 0
        and plan["coordinates"] == "raw sample [start,end)"
        and not out.is_relative_to(Path(plan["raw_root"]).resolve()),
        "incompatible original archive",
    )
    base = table(checked(training, "training/original/reads.tsv", receipt))
    native = table(checked(src, "p4_reads.tsv", done))
    panel = table(checked(src, "panel.tsv", done))
    keys = [NT, "label_source", "label_status", "shared_status", "quality_tier"]
    check(
        base.model.eq("original").all()
        and base.label_source.eq(LABEL).all()
        and base[NT].equals(base.target_nt)
        and base.shared_status.isin(CLASSES).all()
        and base[keys].equals(native[keys])
        and fingerprint(base.index) == plan["order"] == prior["order"]
        and fingerprint(panel.index) == prior["panel_order"]
        and panel[FIELDS].equals(base.loc[panel.index, FIELDS]),
        "different validation IDs, labels or model",
    )
    raw = components(base.join(native[["prediction_nt", "gate_all_open_nt"]]), plan)
    if set(stages).intersection(("p0", "p1", "p5")):
        raw = raw.join(timing(results, previous, base, plan))
        policies(raw, plan, args.ramp_ms)
    rows = raw
    if args.smoke:
        rows = raw.groupby(NT).head(16)
        panel = panel.groupby(NT).head(16)
    sub = raw.loc[panel.index]
    panels = {}
    for target, key in (("p3", "p2"), ("p4", "p5")):
        if target in stages:
            obs = pd.read_csv(
                checked(src, key + "_reads.tsv", done),
                sep="\t",
                dtype={"read_id": str},
                float_precision="round_trip",
            )
            if args.smoke:
                obs = obs[obs.read_id.isin(panel.index)]
            obs = obs.reset_index(drop=True)
            aligned(obs, sub, plan, key)
            panels[target] = obs
    print("CPU", stages, "validation", len(rows), "panel", len(sub), "output", out)
    return out, src, prior, plan, rows, sub, panels


def evaluate(stages, rows, panel, panels, prior, plan, args, out):
    """All arms use the same frozen regression and status calls."""
    for stage in stages:
        if stage == "p2":
            capacity(rows, out)
        elif stage == "p3":
            boundary(panels[stage], panel, plan, prior["shift_ms"], out)
        elif stage == "p4":
            context(panels[stage], panel, plan, prior["widths_samples"], out)
        else:
            score(rows, out, stage, plan, args)


def execute(args, stages, inputs):
    """Write one exclusive external archive, including provenance and failure state."""
    out, src, prior, plan, rows, panel, panels = inputs
    out.mkdir(parents=True)
    try:
        record = dict(
            started=utc(),
            source=src,
            source_sha256=sha(src / "complete.json"),
            original_sha256=prior["original_sha256"],
            input_plan=plan,
            training_source=prior["training_source"],
            training_sha256=prior["training_sha256"],
            stages=stages,
            options=vars(args),
            smoke=args.smoke,
            test_evaluated=False,
            order=fingerprint(rows.index),
            panel_order=fingerprint(panel.index),
            command=sys.argv,
            config_sha256=sha(args.config),
            grid=GRID,
            device="cpu",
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
        evaluate(stages, rows, panel, panels, prior, plan, args, out)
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
    inputs = prepare(args, stages)
    if args.run:
        execute(args, stages, inputs)
    else:
        print("Preflight only. No signal, trained weights, GPU, manifests or output.")

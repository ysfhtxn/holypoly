"""V5-C archival diagnoses and separate short, single-GPU training controls."""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from archives import PRIORITIES, diagnostics, lineage, provenance, validation
from audit import setup
from cohort import PROJECT, check, local_roots, read_json, sha
from measures import save_table
from mechanism import utc
from mechanism_inputs import NAME
from physics import training_inputs
from probe import checked
from run import write_json

from holypoly.core.config import ConfigError
from holypoly.training.v5b_sampling import fingerprint

HERE = Path(__file__).resolve().parent
CONTROLS = tuple(f"c{i}" for i in range(6))
GROUPS = dict(diagnose=PRIORITIES, train=CONTROLS)


def options():
    """Require explicit action and unique run names. Default to read-only preflight."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "stage", type=str.lower, choices=(*GROUPS, *PRIORITIES, *CONTROLS)
    )
    parser.add_argument("--source", required=True, help="complete v5b_gate_cap run")
    parser.add_argument("--name", required=True)
    parser.add_argument(
        "--trace", help="v5b_block1 512-step signal cache for C controls"
    )
    parser.add_argument(
        "--dataset-dir", type=Path, default=Path("metadata/polyA2p5per-v5-a-70000")
    )
    local = Path("configs/local.yaml")
    parser.add_argument(
        "--config",
        type=Path,
        default=local if local.is_file() else Path("configs/default.yaml"),
    )
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--steps", type=int, choices=(128, 256, 512))
    budget.add_argument("--smoke-steps", type=int, choices=(2,))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()
    stages = GROUPS.get(args.stage, (args.stage,))
    if not all(NAME.fullmatch(v) for v in (args.name, args.source)):
        parser.error("invalid run name or source")
    if stages[0] in CONTROLS:
        if not args.trace or not NAME.fullmatch(args.trace):
            parser.error("training requires --trace <512-step run>")
        if not args.smoke_steps and not args.steps:
            args.steps = 512
    elif args.trace or args.steps or args.smoke_steps:
        parser.error("trace and step options apply only to C controls")
    return args, stages


def prepare(args, stages):
    """Validate output paths before opening training inputs or creating files."""
    paths, work, data = local_roots(args.config)
    results = work / paths.results_dir
    out = results / HERE.name / args.name
    blocked = [PROJECT, data, work / "metadata", work / "models", work / "inputs"]
    if paths.pod5_root:
        blocked.append(paths.pod5_root.resolve())
    check(
        out.resolve() == out
        and out.is_relative_to(work)
        and not any(out.is_relative_to(root) for root in blocked),
        "unsafe output path",
    )
    check(
        not out.exists() and not out.is_symlink(), f"use a fresh --name, {out} exists"
    )
    chain = lineage(results, args.source)
    plan = chain["cap"][2]["input_plan"]
    check(
        not out.is_relative_to(Path(plan["raw_root"]).resolve()),
        "output under raw root",
    )
    panel, paired, refs = validation(chain)
    print("Validation", len(paired), "panel", len(panel), "output", out)
    tables = training = None
    if stages[0] in PRIORITIES:
        tables = diagnostics(chain, panel, paired, refs, stages)
    else:
        from controls import specs

        src, receipt, _ = chain["length_limits"]
        initial = read_json(checked(src, "training/original/complete.json", receipt))[
            "initial_parameters_sha256"
        ]
        training = training_inputs(
            args,
            paths,
            work,
            data,
            results,
            out,
            plan,
            chain["block1"][2],
            panel,
            initial,
        )
        print(
            "Controls",
            specs(stages),
            "steps each",
            args.smoke_steps or args.steps,
            "GPU",
            os.getenv("CUDA_VISIBLE_DEVICES") or "unset",
        )
    return out, chain, panel, plan, tables, training, data


def execute(args, stages, prepared):
    """Save outputs to an exclusive directory and publish a receipt only on success."""
    out, chain, panel, plan, tables, training, data = prepared
    gpu = os.getenv("CUDA_VISIBLE_DEVICES", "")
    check(
        not training or re.fullmatch("[0-9]+", gpu),
        "export GPU_ID as one physical index",
    )
    out.mkdir(parents=True)
    try:
        record = dict(
            started=utc(),
            sources=provenance(chain),
            input_plan=plan,
            options=vars(args),
            command=sys.argv,
            stages=stages,
            panel_order=fingerprint(panel.index),
            smoke=bool(args.smoke_steps),
            test_evaluated=False,
            config_sha256=sha(args.config),
            git=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            bonito=subprocess.check_output(
                ["git", "-C", "src/bonito", "rev-parse", "HEAD"], text=True
            ).strip(),
            code={p.name: sha(p) for p in [*HERE.glob("*.py"), HERE / "run.sh"]},
            python=sys.version,
            pandas=pd.__version__,
            numpy=np.__version__,
        )
        if training:
            from controls import specs

            record.update(
                trace=training[0],
                trace_sha256=sha(training[0] / "complete.json"),
                controls=specs(stages),
            )
            device = setup(out, plan, record, gpu)
        write_json(out / "plan.json", record)
        if training:
            from controls import train

            train(
                out,
                training,
                panel,
                plan,
                data,
                device,
                stages,
                args.smoke_steps or args.steps,
            )
        else:
            for key, df in tables.items():
                save_table(df, out / f"{key}.tsv")
        hashes = {
            str(p.relative_to(out)): sha(p)
            for p in out.rglob("*")
            if p.is_file() and "cache" not in p.relative_to(out).parts
        }
        check(all(s + "_summary.tsv" in hashes for s in stages), "incomplete outputs")
        write_json(
            out / "complete.json",
            dict(
                status="complete",
                finished=utc(),
                stages=stages,
                smoke=record["smoke"],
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
    try:
        prepared = prepare(args, stages)
        if args.run:
            execute(args, stages, prepared)
        else:
            print("Preflight only. No GPU, signals, weights, manifests or writes.")
    except (ConfigError, FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

"""V5-T. Read-only preflight or CPU diagnostics over a V5-S validation archive."""

import argparse
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from archives import PRIORITIES
from cohort import LABEL, PROJECT, check, local_roots, sha
from experiment_r import prior
from measures import save_table
from mechanism import utc
from mechanism_inputs import NAME
from run import write_json
from s_metrics import design
from t_archive import load_arm

from holypoly.core.config import ConfigError
from holypoly.training.v5b_sampling import fingerprint

HERE = Path(__file__).resolve().parent


def options():
    """Accept simple run names and require explicit execution to create any files."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", type=str.lower, choices=("all", *PRIORITIES))
    parser.add_argument(
        "--source", required=True, help="complete 2048-step V5-S all run"
    )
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
    if not all(NAME.fullmatch(k) for k in [args.source, args.name]):
        parser.error("use simple run names")
    return args, PRIORITIES if args.stage == "all" else (args.stage,)


def prepare(args, stages):
    """Require all six matched arms, nine observations and a safe fresh destination."""
    paths, work, data = local_roots(args.config)
    results = work / paths.results_dir
    source, receipt, meta = prior(results, "v5s_gate_trajectory", args.source, None)
    plan = meta["input_plan"]
    specs, budgets = design(PRIORITIES, False, 2048)
    head = plan["model_config"]
    check(
        meta["steps"] == receipt["steps"] == 2048
        and meta["arms"] == specs
        and meta["budgets"] == budgets
        and not plan["test_evaluated"]
        and meta["validation_order"] == plan["order"]
        and meta["selected"] == plan["selected"]
        and 0 < meta["panel_n"] < meta["selected"]
        and meta["label_source"] == plan["label_source"] == LABEL
        and head["poly_stride"] == 6
        and not head["use_exit_bias"]
        and plan["coordinates"] == "raw sample [start,end)"
        and plan["gate_cut"] == 0.5,
        "need the complete matched 2048-step V5-S archive",
    )
    out = results / HERE.name / args.name
    deny = [
        PROJECT,
        data,
        Path(plan["raw_root"]).resolve(),
        source,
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
    steps = (512, 896, 2048) if args.smoke else tuple(budgets["d10"]["observations"])
    print("V5-T CPU", stages, "arms", len(specs), "steps", steps, "output", out)
    return SimpleNamespace(
        source=source,
        receipt=receipt,
        source_hash=sha(source / "complete.json"),
        meta=meta,
        steps=steps,
        stages=stages,
        smoke=args.smoke,
        out=out,
        anchor=None,
        audit=[],
        stride=head["poly_stride"],
        clamp=head["s_local_clamp"],
    )


def execute(job, args):
    """Load only one arm at a time. Publish a receipt after all requested analyses."""

    out = job.out
    if args.run:
        out.mkdir(parents=True)
    try:
        if args.run:
            from t_controls import CUTS, MIX
            from t_metrics import Reports

            code = [
                *HERE.glob("*.py"),
                HERE / "run.sh",
                HERE.parent / "v5s_gate_trajectory/s_metrics.py",
            ]
            record = dict(
                started=utc(),
                command=sys.argv,
                options=vars(args),
                stages=job.stages,
                source=job.source,
                source_sha256=job.source_hash,
                output=out,
                config_sha256=sha(args.config),
                input_plan=job.meta["input_plan"],
                git=subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], text=True
                ).strip(),
                bonito=subprocess.check_output(
                    ["git", "-C", "src/bonito", "rev-parse", "HEAD"], text=True
                ).strip(),
                code={str(p.relative_to(PROJECT)): sha(p) for p in code},
                python=sys.version,
                numpy=np.__version__,
                pandas=pd.__version__,
                device="cpu",
                training=False,
                test_evaluated=False,
                smoke=job.smoke,
                steps=job.steps,
                arms=job.meta["arms"],
                seed=job.meta["seed"],
                label_source=LABEL,
                cuts=CUTS,
                mix=MIX,
                local_rate="bounded if Gate changes, exact constant alpha separately",
            )
            reports = Reports(job)
        for tag in job.meta["arms"]:
            panel, end = load_arm(job, tag)
            print(
                "Verified",
                tag,
                "panel",
                len(panel[job.steps[0]].rows),
                "endpoint",
                len(end.rows),
            )
            if args.run:
                if "validation_order" not in record:
                    base = panel[job.steps[0]].rows
                    record.update(
                        selected=len(end.rows),
                        panel_n=len(base),
                        validation_order=fingerprint(end.rows.index),
                        panel_order=fingerprint(base.index),
                    )
                    write_json(out / "plan.json", record)
                reports.arm(tag, panel, end)
            del panel, end
        audit = pd.DataFrame(job.audit)
        print("Archives", len(audit), "max integral error nt", audit.max_delta_nt.max())
        if not args.run:
            print(
                "Preflight only. No results written, no GPU, signal, manifest or model."
            )
            return
        reports.finish()
        save_table(audit, out / "archive_check.tsv")
        files = {p.name: sha(p) for p in out.iterdir() if p.is_file()}
        check(
            all(
                f"{stage}_{key}.tsv" in files
                for stage in job.stages
                for key in ("reads", "summary")
            ),
            "incomplete V5-T outputs",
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
                sha256=files,
            ),
        )
        print("Completed", out)
    except BaseException as exc:
        if args.run:
            write_json(
                out / "failure.json",
                dict(status="failure", finished=utc(), reason=str(exc)),
            )
        raise


if __name__ == "__main__":
    args, stages = options()
    try:
        execute(prepare(args, stages), args)
    except (ConfigError, ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc

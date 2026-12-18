"""Paired V5-B training over an archived timing-valid cohort. Default is read-only."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from holypoly.core.config import load_config
from holypoly.core.result_paths import training_result_dir
from holypoly.training import joint_command
from holypoly.training.v5b_experiment import Experiment
from holypoly.training.v5b_inputs import resolve_inputs
from holypoly.training.v5b_metrics import paired, write_json
from holypoly.training.v5b_sampling import ARMS


def build_parser() -> argparse.ArgumentParser:
    """Expose study settings only. Old checkpoints and test evaluation are excluded."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", type=Path, default=Path("configs/local.yaml"))
    parser.add_argument(
        "--dataset-dir", type=Path, required=True, help="V5-A under work_root"
    )
    parser.add_argument(
        "--provenance", type=Path, required=True, help="validation provenance.json"
    )
    parser.add_argument(
        "--run-id", required=True, help="New prefix; seed and arm are appended"
    )
    parser.add_argument("--arm", choices=("all", *ARMS), default="all")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20260923)
    parser.add_argument("--variable-weight", type=float, default=0.5)
    parser.add_argument(
        "--smoke-steps",
        type=int,
        default=0,
        help="One short epoch with bounded validation",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Preflight only (default)")
    mode.add_argument(
        "--run", action="store_true", help="Train with one explicitly selected GPU"
    )
    return parser


def _joint_args(
    args: argparse.Namespace, study: Experiment, run_id: str
) -> argparse.Namespace:
    """Build fixed three-loss settings independently of legacy launcher variables."""
    source = study.source
    return joint_command.build_parser().parse_args(
        [
            "--config",
            str(args.config),
            "--manifest",
            str(source.length),
            "--sequence-manifest",
            str(source.sequence),
            "--model-dir",
            str(source.model),
            "--run-id",
            run_id,
            "--random-seed",
            str(study.seed),
            "--epochs",
            str(study.epochs),
            "--batch-size",
            str(study.batch),
            "--sequence-batch-size",
            "1",
            "--head-type",
            "tcn",
            "--length-head-type",
            "gated_rate_integral",
            "--lambda-length",
            "1",
            "--lambda-status",
            "1",
            "--lambda-basecall",
            "0.1",
            "--supervise-status",
            "--unfreeze-last-layers",
            "1",
            "--no-use-exit-bias",
            "--poly-stride",
            "6",
            "--init-alpha",
            "0.83",
            "--rate-beta",
            "0.25",
            "--s-local-clamp",
            "4",
            "60",
            "--b-exit-max",
            "10",
            *([] if args.run else ["--dry-run"]),
        ]
    )


def _check_outputs(work: Path, data: Path, run_ids: Sequence[str]) -> None:
    """Reject conflicting outputs for any arm before training the first one."""
    for name in run_ids:
        for parent in ("results/training_evaluation", "models", "logs"):
            path = work / parent / name
            if path.resolve() != path or path.is_relative_to(data):
                raise ValueError("unsafe V5-B output path")
            if path.exists() or path.is_symlink():
                raise FileExistsError(f"choose a fresh V5-B run-id: {path}")


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Preflight all schedules, then optionally run paired arms on the same device."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.run_id):
        raise ValueError("invalid V5-B run-id")
    if (
        args.smoke_steps < 0
        or min(args.epochs, args.batch_size) < 1
        or not 0 <= args.seed < 2**32
        or not 0 < args.variable_weight <= 1
    ):
        raise ValueError("invalid seed, budget or variable-weight")
    if args.run and not re.fullmatch(
        r"[0-9]+", os.environ.get("CUDA_VISIBLE_DEVICES", "")
    ):
        raise ValueError("set CUDA_VISIBLE_DEVICES to one numeric GPU ID")
    settings = load_config(args.config).paths
    if settings.data_root is None or settings.work_root is None:
        raise ValueError("configure data_root and work_root")
    data, work = settings.data_root.resolve(), settings.work_root.resolve()
    settings.resolve_pod5_root()
    arms = ARMS if args.arm == "all" else (args.arm,)
    prefix = f"{args.run_id}-s{args.seed}" + ("-smoke" if args.smoke_steps else "")
    names = {arm: f"{prefix}-{arm}" for arm in arms}
    comparison = f"{prefix}-comparison"
    _check_outputs(
        work, data, [*names.values(), *([comparison] if len(arms) > 1 else [])]
    )
    source = resolve_inputs(args.dataset_dir, args.provenance, work, data)
    study = Experiment(
        source,
        arms,
        args.seed,
        1 if args.smoke_steps else args.epochs,
        args.batch_size,
        args.variable_weight,
        args.smoke_steps,
    )
    summaries = {}
    for arm, name in names.items():
        study.arm = arm
        result = joint_command.run(_joint_args(args, study, name), experiment=study)
        if not args.run:
            # Shared manifests, budget and initial model. prepare() covers every arm.
            break
        summaries[arm] = result
    report: dict[str, Any] = {
        "mode": "dry_run" if not args.run else "smoke" if study.smoke else "training",
        "runs": names,
        "epochs": study.epochs,
        "batch_size": study.batch,
        "steps_per_arm": study.epochs * study.draws["sequence"],
        "study_budget": study.budget(),
        "sample_counts": study.draws,
        "excluded": study.excluded,
        "validation": {k: len(v) for k, v in study.validation.items()},
        "test_evaluated": False,
        "seed": study.seed,
        "variable_weight": study.weight,
        "preflight": {arm: plans[0] for arm, plans in study.plans.items()},
    }
    if args.run and len(arms) > 1:
        report["initial_parameters_sha256"] = study.initial_hash
        report["arms"] = {}
        for arm in arms:
            folder = Path(summaries[arm]["result_dir"])
            final = json.loads(
                (folder / f"metrics_{study.epochs:04d}.json").read_text()
            )
            report["arms"][arm] = final
        if not study.smoke:
            report["paired_equal_positive"] = {
                arm + "-A": paired(study.final["A"], study.final[arm], study.seed)
                for arm in ("B", "C")
            }
        directory = training_result_dir(work, comparison)
        directory.mkdir(parents=True, exist_ok=False)
        report["comparison_path"] = str(directory / "comparison.json")
        write_json(directory / "comparison.json", report)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    """Report the verified pools or paired results as JSON."""
    args = build_parser().parse_args(argv)
    try:
        print(json.dumps(run(args), ensure_ascii=False, allow_nan=False), flush=True)
    except (OSError, RuntimeError, ValueError, TypeError, KeyError) as error:
        print(f"V5-B failed: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

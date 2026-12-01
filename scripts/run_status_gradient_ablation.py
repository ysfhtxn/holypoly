"""Branch a matched ordinary/isolated-status pair from one archived joint epoch."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path


def inherited_arguments(command: list[str]) -> list[str]:
    """Keep recorded model/data options while removing old restore-policy flags."""
    if command[1:3] != ["-m", "holypoly.training.joint_command"]:
        raise ValueError("parent summary must record a joint_command invocation")
    valued = {"--resume-from", "--initialize-from"}
    switches = {
        "--resume",
        "--dry-run",
        "--isolate-status-gradients",
        "--no-isolate-status-gradients",
        "--allow-status-gradient-change",
        "--allow-learning-rate-change",
        "--no-allow-learning-rate-change",
        "--allow-batch-size-change",
        "--no-allow-batch-size-change",
    }
    arguments = iter(command[3:])
    result = []
    for argument in arguments:
        option = argument.split("=", 1)[0]
        if option in valued:
            if "=" not in argument:
                next(arguments)
        elif option not in switches:
            result.append(argument)
    return result


def main() -> int:
    """Verify the exact source tree, preflight both arms, then train sequentially."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/local.yaml"))
    parser.add_argument("--resume-from", type=Path, required=True)
    parser.add_argument("--run-prefix", required=True)
    parser.add_argument("--gpu-id", type=int, required=True)
    parser.add_argument("--arm", choices=("A", "B", "both"), default="both")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--head-learning-rate", type=float, default=1e-4)
    parser.add_argument("--encoder-learning-rate", type=float, default=1e-6)
    parser.add_argument("--allow-batch-size-change", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.gpu_id < 0 or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9._-]*", args.run_prefix
    ):
        parser.error("select one nonnegative GPU id and a safe new run prefix")
    project = Path(__file__).resolve().parents[1]
    os.chdir(project)
    sys.path.insert(0, str(project / "src"))
    os.environ["PYTHONPATH"] = str(project / "src")
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.dont_write_bytecode = True
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)

    from holypoly.core.config import load_config
    from holypoly.training import joint_command

    expected_module = project / "src/holypoly/training/joint_command.py"
    if Path(joint_command.__file__).resolve() != expected_module:
        raise RuntimeError(f"unexpected joint entry point: {joint_command.__file__}")
    options = joint_command.build_parser()._option_string_actions
    required = {
        "--isolate-status-gradients",
        "--no-isolate-status-gradients",
        "--allow-status-gradient-change",
    }
    if not required.issubset(options):
        raise RuntimeError(
            f"joint entry point lacks isolation support: {expected_module}"
        )
    config_path = args.config.expanduser().resolve(strict=True)
    config = load_config(config_path)
    if config.paths.work_root is None:
        raise ValueError("configure work_root")
    work = config.paths.work_root.expanduser().resolve(strict=True)
    checkpoint = (work / args.resume_from).expanduser().resolve(strict=True)
    if checkpoint.parent.parent != (work / "models").resolve() or not re.fullmatch(
        r"heads\.epoch_[0-9]{4,}\.pt", checkpoint.name
    ):
        raise ValueError("resume-from requires models/<parent>/heads.epoch_NNNN.pt")
    summary_path = (
        work
        / "results/training_evaluation"
        / checkpoint.parent.name
        / "run_summary.json"
    )
    summary = json.loads(summary_path.read_text())
    inherited = inherited_arguments(summary["command"])
    common = [
        *inherited,
        "--config",
        str(config_path),
        "--resume-from",
        str(checkpoint),
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--head-learning-rate",
        str(args.head_learning_rate),
        "--encoder-learning-rate",
        str(args.encoder_learning_rate),
        "--allow-learning-rate-change",
        "--allow-batch-size-change"
        if args.allow_batch_size_change
        else "--no-allow-batch-size-change",
    ]
    arms = [
        ("A", ["--no-isolate-status-gradients"]),
        ("B", ["--isolate-status-gradients", "--allow-status-gradient-change"]),
    ]
    arms = [item for item in arms if args.arm == "both" or item[0] == args.arm]
    print(f"Joint entry point: {expected_module}", flush=True)
    saved_argv = sys.argv
    try:
        for dry_run in [True] if args.dry_run else [True, False]:
            for arm, flags in arms:
                run_id = f"{args.run_prefix}-{arm}"
                command = [*common, "--run-id", run_id, *flags]
                if dry_run:
                    command.append("--dry-run")
                os.environ["XDG_CACHE_HOME"] = str(work / "cache" / run_id)
                # Preserve a directly runnable joint CLI command in every summary.
                sys.argv = [str(expected_module), *command]
                print(
                    f"{'Preflight' if dry_run else 'Train'} {arm}: {run_id}", flush=True
                )
                status = joint_command.main(command)
                if status:
                    return status
    finally:
        sys.argv = saved_argv
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

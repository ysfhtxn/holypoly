"""The paired launcher pins its source tree and preflights before any training."""

import json
import os
import runpy
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from holypoly.core import config as config_module


@pytest.mark.parametrize(
    ("extra", "failed_arm", "expected_calls", "expected_status"),
    [
        ([], None, [("A", True), ("B", True), ("A", False), ("B", False)], 0),
        (["--dry-run"], None, [("A", True), ("B", True)], 0),
        ([], "B", [("A", True), ("B", True)], 2),
        (["--arm", "B"], None, [("B", True), ("B", False)], 0),
    ],
)
def test_launches_exact_source_and_preserves_recorded_options(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extra: list[str],
    failed_arm: str | None,
    expected_calls: list[tuple[str, bool]],
    expected_status: int,
) -> None:
    project = Path(__file__).resolve().parents[3]
    script = project / "scripts/run_status_gradient_ablation.py"
    work = tmp_path / "work"
    checkpoint = work / "models/parent/heads.epoch_0003.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"synthetic checkpoint; never loaded")
    summary = work / "results/training_evaluation/parent/run_summary.json"
    summary.parent.mkdir(parents=True)
    command = [
        "python",
        "-m",
        "holypoly.training.joint_command",
        "--config",
        "old.yaml",
        "--manifest",
        "length.tsv",
        "--sequence-manifest",
        "sequence.tsv",
        "--s-local-manifest",
        "speed.tsv",
        "--head-type",
        "tcn",
        "--resume",
        "--resume-from=old.pt",
        "--initialize-from",
        "older.pt",
        "--isolate-status-gradients",
        "--allow-status-gradient-change",
        "--dry-run",
        "--no-allow-learning-rate-change",
        "--allow-batch-size-change",
    ]
    summary.write_text(json.dumps({"command": command}))
    config = tmp_path / "config.yaml"
    config.write_text("synthetic")
    monkeypatch.setattr(
        config_module,
        "load_config",
        lambda _: SimpleNamespace(paths=SimpleNamespace(work_root=work)),
    )
    calls = []

    def joint_main(arguments):
        assert Path.cwd() == project
        assert sys.path[0] == str(project / "src")
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "2"
        assert sys.argv[1:] == arguments
        assert "--resume" not in arguments and "--initialize-from" not in arguments
        assert "--resume-from=old.pt" not in arguments
        assert "--no-allow-learning-rate-change" not in arguments
        assert arguments[arguments.index("--s-local-manifest") + 1] == "speed.tsv"
        assert arguments[arguments.index("--head-type") + 1] == "tcn"
        assert "--no-allow-batch-size-change" in arguments
        run_id = arguments[arguments.index("--run-id") + 1]
        arm = run_id.rsplit("-", 1)[1]
        dry_run = "--dry-run" in arguments
        calls.append((arm, dry_run))
        assert ("--isolate-status-gradients" in arguments) == (arm == "B")
        assert ("--no-isolate-status-gradients" in arguments) == (arm == "A")
        assert ("--allow-status-gradient-change" in arguments) == (arm == "B")
        return 2 if arm == failed_arm and dry_run else 0

    training = ModuleType("holypoly.training")
    training.joint_command = SimpleNamespace(
        __file__=str(project / "src/holypoly/training/joint_command.py"),
        build_parser=lambda: SimpleNamespace(
            _option_string_actions={
                "--isolate-status-gradients": None,
                "--no-isolate-status-gradients": None,
                "--allow-status-gradient-change": None,
            }
        ),
        main=joint_main,
    )
    monkeypatch.setitem(sys.modules, "holypoly.training", training)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.chdir(tmp_path)
    for name in (
        "PYTHONPATH",
        "PYTHONDONTWRITEBYTECODE",
        "CUDA_VISIBLE_DEVICES",
        "XDG_CACHE_HOME",
    ):
        monkeypatch.setenv(name, "synthetic-original")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(script),
            "--config",
            str(config),
            "--resume-from",
            str(checkpoint),
            "--run-prefix",
            "synthetic-pair",
            "--gpu-id",
            "2",
            *extra,
        ],
    )
    original_argv = sys.argv
    functions = runpy.run_path(str(script))
    assert functions["main"]() == expected_status
    assert calls == expected_calls
    assert sys.argv is original_argv
    assert not (work / "models/synthetic-pair-A").exists()

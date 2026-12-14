"""Exercise shell orchestration with fake Python commands, no signals or GPU."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.fixture
def pipeline(tmp_path: Path) -> tuple[Path, Path, dict[str, str]]:
    """Copy the real shell script into a synthetic project with command spies."""
    project = tmp_path / "project"
    script = project / "scripts/run_reference_joint.sh"
    script.parent.mkdir(parents=True)
    sources = Path(__file__).resolve().parents[3] / "scripts"
    for name in (
        script.name,
        "run_joint_training.sh",
        "run_strict_poly_candidate_tcn.sh",
        "run_head_free_platform_qc_tcn.sh",
    ):
        shutil.copyfile(sources / name, script.parent / name)
    work = tmp_path / "work"
    result = work / "results/training_evaluation/existing"
    result.mkdir(parents=True)
    (result / "best_checkpoint.json").write_text(
        json.dumps({"checkpoint": "models/existing/heads.epoch_0002.pt"})
    )
    for name in ("test-best-validation/summary.json", "training-plots/old.svg"):
        path = result / name
        path.parent.mkdir(exist_ok=True)
        path.write_text("preserve old result")
    old_log = work / "logs/existing-pipeline/pipeline.log"
    old_log.parent.mkdir(parents=True)
    old_log.write_text("preserve old pipeline log")
    spy = project / "spy.py"
    spy.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "work = Path(os.environ['SYNTHETIC_WORK_ROOT'])\n"
        "with (work / 'calls.jsonl').open('a') as stream:\n"
        "    stream.write(json.dumps(args) + '\\n')\n"
        "if args[0] == '-':\n"
        "    if len(args) == 2:\n"
        "        print(work)\n"
        "    else:\n"
        "        result = work / 'results/training_evaluation' / args[2]\n"
        "        print(json.loads((result / 'best_checkpoint.json').read_text())"
        "['checkpoint'])\n"
        "elif args[:2] == ['-m', 'holypoly.training.dataset_bundle']:\n"
        "    print('length-generalization-v1\\t.\\t12000')\n"
        "elif args[:2] == ['-m', 'holypoly.training.joint_command']:\n"
        "    if '--dry-run' in args and os.environ.get('FAIL_STAGE') == 'preflight':\n"
        "        sys.exit(7)\n"
        "    print('{}')\n"
        "elif args[:2] == ['-m', 'holypoly.training.evaluate']:\n"
        "    if os.environ.get('FAIL_STAGE') == 'evaluate':\n"
        "        sys.exit(7)\n"
        "    output = work / args[args.index('--output-dir') + 1]\n"
        "    output.mkdir(parents=True)\n"
        "    (output / 'predictions.tsv').write_text('synthetic')\n"
        "elif args[0] == 'scripts/plot_training.py':\n"
        "    output = work / args[args.index('--output') + 1]\n"
        "    output.mkdir(parents=True)\n"
        "    (output / 'plot.svg').write_text('synthetic')\n"
        "else:\n"
        "    raise SystemExit('unexpected command')\n"
    )
    spy.chmod(0o755)
    for relative in (".venv/bin/python", "src/bonito/.venv/bin/python"):
        python = project / relative
        python.parent.mkdir(parents=True)
        python.symlink_to(spy)
    ignored = {
        "RESUME",
        "RESUME_FROM",
        "EXPERIMENT_ID",
        "INITIALIZE_FROM",
        "GPU_ID",
        "STATUS_SUPERVISION",
        "EPOCHS",
        "BATCH_SIZE",
        "EVAL_BATCH_SIZE",
        "USE_TIMING_REFERENCE",
        "TIMING_REFERENCE_MANIFEST",
        "HEAD_TYPE",
        "TCN_LENGTH_SUM_SCALE",
        "TCN_LENGTH_FEATURES",
        "FROZEN_SEQUENCE_MONITOR",
        "PROFILE_BATCHES",
        "ALLOW_LEARNING_RATE_CHANGE",
        "ALLOW_SEQUENCE_BATCH_SIZE_CHANGE",
        "EARLY_STOPPING_PATIENCE",
        "LR_PLATEAU_PATIENCE",
        "LR_PLATEAU_FACTOR",
        "LR_PLATEAU_MIN_SCALE",
        "VALIDATION_MIN_DELTA_NT",
        "ISOLATE_STATUS_GRADIENTS",
        "ALLOW_STATUS_GRADIENT_CHANGE",
    }
    environment = {key: val for key, val in os.environ.items() if key not in ignored}
    environment.update(SYNTHETIC_WORK_ROOT=str(work), EXPERIMENT_ID="existing")
    return script, work, environment


def run_script(
    pipeline: tuple[Path, Path, dict[str, str]], *options: str
) -> subprocess.CompletedProcess[str]:
    """Invoke the unchanged script body with synthetic command implementations."""
    script, _, environment = pipeline
    return subprocess.run(
        ["bash", str(script), "length.tsv", "sequence.tsv", *options],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )


def calls(work: Path) -> list[list[str]]:
    """Return recorded subprocess arguments, if preflight was reached."""
    path = work / "calls.jsonl"
    return (
        [json.loads(line) for line in path.read_text().splitlines()]
        if path.exists()
        else []
    )


@pytest.mark.parametrize("isolated", ["0", "1"])
def test_status_gradient_options_reach_training(pipeline, isolated: str) -> None:
    """The shell forwards an explicit ablation policy and restore permission."""
    _, work, environment = pipeline
    environment.update(
        ISOLATE_STATUS_GRADIENTS=isolated, ALLOW_STATUS_GRADIENT_CHANGE="1"
    )
    completed = run_script(pipeline, "--dry-run")
    assert completed.returncode == 0, completed.stderr
    arguments = calls(work)[0]
    flag = (
        "--isolate-status-gradients"
        if isolated == "1"
        else "--no-isolate-status-gradients"
    )
    assert flag in arguments
    assert "--allow-status-gradient-change" in arguments


def test_performance_options_reach_training(pipeline) -> None:
    """Expose bounded profiling and the frozen monitoring compatibility switch."""
    _, work, environment = pipeline
    environment.update(
        PROFILE_BATCHES="50",
        FROZEN_SEQUENCE_MONITOR="baseline",
        TCN_LENGTH_SUM_SCALE="0.002",
        TCN_LENGTH_FEATURES="sum",
    )
    completed = run_script(pipeline, "--dry-run")
    assert completed.returncode == 0, completed.stderr
    arguments = calls(work)[0]
    assert arguments[arguments.index("--profile-batches") + 1] == "50"
    assert arguments[arguments.index("--frozen-sequence-monitor") + 1] == "baseline"
    assert arguments[arguments.index("--tcn-length-sum-scale") + 1] == "0.002"
    assert arguments[arguments.index("--tcn-length-features") + 1] == "sum"


@pytest.mark.parametrize("setting", [None, "1", "0", "invalid"])
def test_learning_rate_change_defaults_to_allowed(pipeline, setting) -> None:
    """Both preflight and training receive the same explicit resume policy."""
    _, work, environment = pipeline
    environment.update(
        RESUME="1", HEAD_LEARNING_RATE="0.0003", ENCODER_LEARNING_RATE="0.000003"
    )
    if setting is not None:
        environment["ALLOW_LEARNING_RATE_CHANGE"] = setting
    result = run_script(pipeline)
    if setting == "invalid":
        assert result.returncode == 2
        assert not calls(work)
        return
    assert result.returncode == 0, result.stdout + result.stderr
    training = [
        row
        for row in calls(work)
        if row[:2] == ["-m", "holypoly.training.joint_command"]
    ]
    assert len(training) == 2
    for arguments in training:
        assert (
            "--no-allow-learning-rate-change"
            if setting == "0"
            else "--allow-learning-rate-change"
        ) in arguments
        assert arguments[arguments.index("--head-learning-rate") + 1] == "0.0003"
        assert arguments[arguments.index("--encoder-learning-rate") + 1] == "0.000003"


def test_validation_control_options_reach_preflight_and_training(pipeline) -> None:
    """A zero patience and the plateau policy reach both calls unchanged."""
    _, work, environment = pipeline
    options = {
        "EARLY_STOPPING_PATIENCE": "0",
        "LR_PLATEAU_PATIENCE": "2",
        "LR_PLATEAU_FACTOR": "0.4",
        "LR_PLATEAU_MIN_SCALE": "0.02",
        "VALIDATION_MIN_DELTA_NT": "0.05",
    }
    environment.update(options, RESUME="1")
    completed = run_script(pipeline)
    assert completed.returncode == 0, completed.stderr
    training = [
        row
        for row in calls(work)
        if row[:2] == ["-m", "holypoly.training.joint_command"]
    ]
    assert len(training) == 2
    for arguments in training:
        for key, value in options.items():
            flag = "--" + key.lower().replace("_", "-")
            assert arguments[arguments.index(flag) + 1] == value


@pytest.mark.parametrize("allow_sequence_change", ["0", "1", "invalid"])
def test_historical_branch_option_reaches_preflight(
    pipeline, allow_sequence_change: str
) -> None:
    _, work, environment = pipeline
    environment.update(
        RESUME="0",
        RESUME_FROM="models/parent/heads.epoch_0005.pt",
        SEQUENCE_BATCH_SIZE="8",
        ALLOW_SEQUENCE_BATCH_SIZE_CHANGE=allow_sequence_change,
    )
    completed = run_script(pipeline, "--dry-run")
    if allow_sequence_change == "invalid":
        assert completed.returncode == 2
        assert "ALLOW_SEQUENCE_BATCH_SIZE_CHANGE must be 0 or 1" in completed.stderr
        assert not calls(work)
        return
    assert completed.returncode == 0, completed.stderr
    arguments = calls(work)[0]
    assert arguments[arguments.index("--resume-from") + 1] == environment["RESUME_FROM"]
    assert arguments[arguments.index("--sequence-batch-size") + 1] == "8"
    assert ("--allow-sequence-batch-size-change" in arguments) == (
        allow_sequence_change == "1"
    )
    assert "--resume" not in arguments


@pytest.mark.parametrize("checkpoint_option", [None, "INITIALIZE_FROM", "RESUME_FROM"])
def test_length_generalization_launcher_requires_fresh_initialization(
    pipeline, checkpoint_option
) -> None:
    """Route the paired split to TCN and reject initialization from older runs."""
    script, work, environment = pipeline
    environment.update(GPU_ID="0", EXPERIMENT_ID="length-generalization")
    if checkpoint_option:
        environment[checkpoint_option] = "models/parent/heads.epoch_0001.pt"
    completed = subprocess.run(
        [
            "bash",
            str(script.with_name("run_joint_training.sh")),
            "--dataset-dir",
            "metadata/length-generalization",
            "--dry-run",
        ],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    training = [
        call
        for call in calls(work)
        if call[:2] == ["-m", "holypoly.training.joint_command"]
    ]
    if checkpoint_option:
        assert completed.returncode == 2
        assert "requires a fresh run" in completed.stderr
        assert not training
        return
    assert completed.returncode == 0, completed.stderr
    [arguments] = training
    assert arguments[arguments.index("--head-type") + 1] == "tcn"
    assert arguments[arguments.index("--chunk-size-samples") + 1] == "12000"
    assert arguments[arguments.index("--manifest") + 1] == (
        "metadata/length-generalization/./length/manifest.tsv"
    )
    assert arguments[arguments.index("--sequence-manifest") + 1] == (
        "metadata/length-generalization/./sequence/sequence_manifest.tsv"
    )


@pytest.mark.parametrize(
    "name",
    ["run_strict_poly_candidate_tcn.sh", "run_head_free_platform_qc_tcn.sh"],
)
def test_qc_compatibility_scripts_reject_inherited_branch(pipeline, name) -> None:
    """An old checkpoint in the environment cannot initialize a fresh QC run."""
    script, work, environment = pipeline
    environment.update(GPU_ID="0", RESUME_FROM="models/parent/heads.epoch_0005.pt")
    completed = subprocess.run(
        ["bash", str(script.with_name(name)), "metadata/qc", "--dry-run"],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert completed.returncode == 2
    assert "fresh experiment" in completed.stderr
    assert not calls(work)


@pytest.mark.parametrize("conflict", ["resume", "initialize", "missing-id"])
def test_branch_conflicts_fail_before_python(pipeline, conflict) -> None:
    _, work, environment = pipeline
    environment["RESUME_FROM"] = "models/parent/heads.epoch_0005.pt"
    if conflict == "resume":
        environment["RESUME"] = "1"
    elif conflict == "initialize":
        environment["INITIALIZE_FROM"] = "models/parent/heads.pt"
    else:
        environment.pop("EXPERIMENT_ID")
    assert run_script(pipeline).returncode == 2
    assert not calls(work)


@pytest.mark.parametrize("use_environment", [False, True])
def test_resume_runs_training_test_and_plots_without_overwriting(
    pipeline: tuple[Path, Path, dict[str, str]], use_environment: bool
) -> None:
    """Both resume spellings preserve old artifacts and use the selected epoch."""
    _, work, environment = pipeline
    before = {path: path.read_bytes() for path in work.rglob("*") if path.is_file()}
    environment.update(EPOCHS="10", BATCH_SIZE="64")
    if use_environment:
        environment["RESUME"] = "1"
    completed = run_script(pipeline, *([] if use_environment else ["--resume"]))
    assert completed.returncode == 0, completed.stdout + completed.stderr
    recorded = calls(work)
    training = [
        row for row in recorded if row[:2] == ["-m", "holypoly.training.joint_command"]
    ]
    assert len(training) == 2
    assert "--dry-run" in training[0] and "--dry-run" not in training[1]
    for arguments in training:
        assert "--resume" in arguments
        assert arguments[arguments.index("--epochs") + 1] == "10"
        assert arguments[arguments.index("--batch-size") + 1] == "64"
    evaluation = next(
        row for row in recorded if row[:2] == ["-m", "holypoly.training.evaluate"]
    )
    assert evaluation[evaluation.index("--checkpoint") + 1].endswith("epoch_0002.pt")
    output = work / evaluation[evaluation.index("--output-dir") + 1]
    assert output.parent.name.startswith("resume-")
    assert (output / "plots/plot.svg").is_file()
    assert (output.parent / "training-plots/plot.svg").is_file()
    assert (
        len(list((work / "logs").glob("existing-pipeline-resume-*/pipeline.log"))) == 1
    )
    assert all(path.read_bytes() == contents for path, contents in before.items())


@pytest.mark.parametrize(
    "options", [("--resume", "--dry-run"), ("--dry-run", "--resume")]
)
def test_resume_dry_run_stops_after_preflight(
    pipeline: tuple[Path, Path, dict[str, str]], options: tuple[str, str]
) -> None:
    """Either flag order performs preflight only, with no output directories."""
    _, work, _ = pipeline
    before = set(work.rglob("*"))
    completed = run_script(pipeline, *options)
    assert completed.returncode == 0, completed.stderr
    assert len(calls(work)) == 1
    assert "--resume" in calls(work)[0] and "--dry-run" in calls(work)[0]
    assert set(work.rglob("*")) - before == {work / "calls.jsonl"}


@pytest.mark.parametrize("failure", ["missing-id", "initialize", "invalid-resume"])
def test_resume_configuration_errors_fail_before_python(
    pipeline: tuple[Path, Path, dict[str, str]], failure: str
) -> None:
    """Never silently create a new run or discard optimizer state on resume."""
    _, work, environment = pipeline
    environment["RESUME"] = "1"
    if failure == "missing-id":
        environment.pop("EXPERIMENT_ID")
    elif failure == "initialize":
        environment["INITIALIZE_FROM"] = "old.pt"
    else:
        environment["RESUME"] = "invalid"
    completed = run_script(pipeline)
    assert completed.returncode == 2
    assert not calls(work)


@pytest.mark.parametrize("stage", ["preflight", "evaluate"])
def test_pipeline_stops_on_failure(
    pipeline: tuple[Path, Path, dict[str, str]], stage: str
) -> None:
    """A failed preflight or test never proceeds to plot stale predictions."""
    _, work, environment = pipeline
    environment.update(RESUME="1", FAIL_STAGE=stage)
    completed = run_script(pipeline)
    assert completed.returncode == 7
    recorded = calls(work)
    assert not any(row[0] == "scripts/plot_training.py" for row in recorded)
    if stage == "preflight":
        assert len(recorded) == 1
        assert not list((work / "logs").glob("existing-pipeline-resume-*"))


def test_fresh_pipeline_retains_existing_output_layout(
    pipeline: tuple[Path, Path, dict[str, str]],
) -> None:
    """New runs retain their original paths and do not receive --resume."""
    _, work, environment = pipeline
    environment["EXPERIMENT_ID"] = "new-run"
    result = work / "results/training_evaluation/new-run"
    result.mkdir()
    (result / "best_checkpoint.json").write_text(json.dumps({"checkpoint": "best.pt"}))
    completed = run_script(pipeline)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert all("--resume" not in row for row in calls(work))
    assert (result / "test-best-validation/plots/plot.svg").is_file()
    assert (result / "training-plots/plot.svg").is_file()


@pytest.mark.parametrize(
    ("overrides", "train_batch", "eval_batch"),
    [
        ({}, "32", "4"),
        ({"BATCH_SIZE": "64"}, "64", "64"),
        ({"BATCH_SIZE": "64", "EVAL_BATCH_SIZE": "8"}, "64", "8"),
    ],
)
def test_evaluation_batch_can_change_without_changing_training(
    pipeline: tuple[Path, Path, dict[str, str]],
    overrides: dict[str, str],
    train_batch: str,
    eval_batch: str,
) -> None:
    """Preserve old defaults while allowing a smaller test-inference batch."""
    _, work, environment = pipeline
    environment.update(RESUME="1", **overrides)
    completed = run_script(pipeline)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    recorded = calls(work)
    training = next(
        row for row in recorded if row[:2] == ["-m", "holypoly.training.joint_command"]
    )
    evaluation = next(
        row for row in recorded if row[:2] == ["-m", "holypoly.training.evaluate"]
    )
    assert training[training.index("--batch-size") + 1] == train_batch
    assert evaluation[evaluation.index("--batch-size") + 1] == eval_batch


def test_invalid_evaluation_batch_fails_before_training(
    pipeline: tuple[Path, Path, dict[str, str]],
) -> None:
    """Reject invalid test settings before any training or output creation."""
    _, work, environment = pipeline
    environment["EVAL_BATCH_SIZE"] = "0"
    completed = run_script(pipeline)
    assert completed.returncode == 2
    assert not calls(work)


@pytest.mark.parametrize("enabled", [False, True])
def test_timing_option_reaches_training_and_matching_evaluation(
    pipeline: tuple[Path, Path, dict[str, str]],
    enabled: bool,
) -> None:
    """Train and test use the same opt-in table; default commands omit both."""
    _, work, environment = pipeline
    environment["RESUME"] = "1"
    if enabled:
        environment.update(
            USE_TIMING_REFERENCE="1", TIMING_REFERENCE_MANIFEST="timing.tsv"
        )
    completed = run_script(pipeline)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    for arguments in calls(work):
        if arguments[:2] not in (
            ["-m", "holypoly.training.joint_command"],
            ["-m", "holypoly.training.evaluate"],
        ):
            continue
        assert ("--timing-reference-manifest" in arguments) == enabled
        if enabled:
            assert (
                arguments[arguments.index("--timing-reference-manifest") + 1]
                == "timing.tsv"
            )
        if arguments[1].endswith("joint_command"):
            assert ("--use-timing-reference" in arguments) == enabled


@pytest.mark.parametrize("setting", ["invalid", "missing-table", "stray-table"])
def test_invalid_timing_configuration_stops_before_training(
    pipeline: tuple[Path, Path, dict[str, str]],
    setting: str,
) -> None:
    """Do not read inputs or launch training for contradictory timing settings."""
    _, work, environment = pipeline
    if setting == "invalid":
        environment["USE_TIMING_REFERENCE"] = "yes"
    elif setting == "missing-table":
        environment["USE_TIMING_REFERENCE"] = "1"
    else:
        environment["TIMING_REFERENCE_MANIFEST"] = "unused.tsv"
    assert run_script(pipeline).returncode != 0
    assert not calls(work)


@pytest.mark.parametrize("head_type", [None, "legacy", "tcn"])
def test_head_type_reaches_training_preflight(pipeline, head_type: str | None) -> None:
    """An omitted shell override lets joint training choose the matching head."""
    _, work, environment = pipeline
    if head_type is not None:
        environment["HEAD_TYPE"] = head_type
    result = run_script(pipeline, "--dry-run")
    assert result.returncode == 0, result.stdout + result.stderr
    recorded = calls(work)
    assert len(recorded) == 1
    if head_type is None:
        assert "--head-type" not in recorded[0]
    else:
        assert recorded[0][recorded[0].index("--head-type") + 1] == head_type

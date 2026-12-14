"""Exercise joint stopping, rate reduction, and checkpoint recovery synthetically."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
import torch

from holypoly.datasets import prepare_sequence
from holypoly.models.joint_model import JointHolypolyModel
from holypoly.training import engine, joint_command
from holypoly.training.validation_control import ValidationControl
from tests.isolated.datasets.test_prepare_sequence import sequence_setup
from tests.isolated.training.test_reference_joint import joint_basecaller


def test_validation_streak_reset_and_rate_floor() -> None:
    """Only a meaningful improvement resets the streak and decay respects its floor."""
    assert ValidationControl.from_options({}) is None
    control = ValidationControl(
        lr_plateau_patience=1, lr_plateau_min_scale=0.25, validation_min_delta_nt=0.125
    )
    assert not control.observe(1.0)
    assert not control.observe(0.875)
    assert control.learning_rate_scale == 0.5
    assert control.best_mae_nt == 1.0
    assert not control.observe(0.75)
    assert control.epochs_without_improvement == 0
    assert not control.observe(0.75)
    assert not control.observe(0.75)
    assert control.learning_rate_scale == 0.25
    assert not control.observe(0.5)
    assert control.learning_rate_scale == 0.25

    saved = asdict(control)
    changed = ValidationControl.from_options(
        {"early_stopping_patience": 3}, saved=saved
    )
    assert changed is not None
    assert changed.best_mae_nt is None
    assert changed.learning_rate_scale == 0.25
    disabled = ValidationControl.from_options({"lr_plateau_patience": 0}, saved=saved)
    assert disabled is not None
    assert not disabled.observe(float("nan"))
    assert disabled.epochs_without_improvement == 0
    assert disabled.learning_rate_scale == 0.25
    reset = ValidationControl.from_options({}, saved=saved, reset_rates=True)
    assert reset is not None
    assert reset.best_mae_nt is None
    assert reset.learning_rate_scale == 1.0


@pytest.mark.parametrize(
    "option,value",
    [
        ("early_stopping_patience", -1),
        ("lr_plateau_patience", -1),
        ("lr_plateau_factor", 1.0),
        ("lr_plateau_min_scale", 0.0),
        ("validation_min_delta_nt", float("nan")),
    ],
)
def test_invalid_validation_controls_fail(option: str, value: int | float) -> None:
    """Invalid settings fail before a model or training data is loaded."""
    with pytest.raises(ValueError):
        ValidationControl.from_options({option: value})


def test_joint_training_stops_and_preserves_rate_on_resume_and_branch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run the joint orchestration with saved CPU state and simulated validation."""
    setup, _, _, work, manifest = sequence_setup(tmp_path)
    prepare_sequence.prepare(setup)
    model_dir = work / "model"
    model_dir.mkdir()
    (model_dir / "config.toml").write_text(
        "[model.seqdist]\nstate_len=1\n[model.encoder.transformer_encoder]\ndepth=2\n"
        "[standardisation]\nmean=0.0\nstdev=1.0\n"
    )
    common = [
        "--config",
        str(setup.config),
        "--manifest",
        str(manifest),
        "--sequence-manifest",
        str(work / setup.output_dir / "sequence_manifest.tsv"),
        "--model-dir",
        str(model_dir),
        "--chunk-size-samples",
        "252",
    ]

    class CpuModel(JointHolypolyModel):
        """Keep the simulated command's tiny model on CPU."""

        def to(self, *_args: Any, **_kwargs: Any) -> CpuModel:
            return self

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    for name in (
        "TORCHINDUCTOR_CACHE_DIR",
        "TRITON_CACHE_DIR",
        "TORCH_EXTENSIONS_DIR",
        "CUDA_CACHE_PATH",
    ):
        monkeypatch.setenv(name, str(work / "cache" / name))
    for name, function in (
        ("device_count", lambda: 1),
        ("synchronize", lambda _: None),
        ("current_device", lambda: 0),
        ("get_device_name", lambda _: "synthetic"),
        ("get_rng_state_all", lambda: []),
        ("set_rng_state_all", lambda _: None),
    ):
        monkeypatch.setattr(torch.cuda, name, function)
    monkeypatch.setattr(joint_command, "require_single_cuda_device", lambda _: None)
    monkeypatch.setattr(engine, "require_single_cuda_device", lambda _: None)
    monkeypatch.setattr(joint_command, "JointHolypolyModel", CpuModel)
    monkeypatch.setattr(
        joint_command,
        "load_bonito_v5_model",
        lambda *_args, **_kwargs: joint_basecaller(),
    )
    torch_load = torch.load

    def load_on_cpu(*args: Any, **kwargs: Any) -> Any:
        """Use ordinary checkpoint deserialization with CPU map location."""
        return torch_load(*args, **{**kwargs, "map_location": "cpu"})

    monkeypatch.setattr(torch, "load", load_on_cpu)

    def metrics(step: int, mae_nt: float = 0.0) -> engine.EpochResult:
        """Build a normal epoch record from the simulated sequence of MAEs."""
        return engine.EpochResult(
            examples=1,
            batches=1,
            global_step=step,
            losses={"total_loss": 1.0},
            location_accuracy=0.0,
            location_macro_f1=0.0,
            poly_iou=0.0,
            length_mae_nt=mae_nt,
            status_accuracy=1.0,
        )

    epoch_maes = {1: 9.0, 2: 9.1, 3: 8.99, 4: 8.98}
    monkeypatch.setattr(
        joint_command,
        "train_joint_epoch",
        lambda *_args, global_step, **_kwargs: (metrics(global_step + 1), {}),
    )
    monkeypatch.setattr(
        joint_command,
        "validate_joint_epoch",
        lambda *_args, global_step, **_kwargs: (
            metrics(global_step, epoch_maes[global_step]),
            {},
        ),
    )
    monkeypatch.setattr(
        joint_command, "validate_sequences", lambda *_args, **_kwargs: {"examples": 1}
    )
    parser = joint_command.build_parser()
    initial = joint_command.run(
        parser.parse_args(
            [
                *common,
                "--run-id",
                "plateau",
                "--epochs",
                "2",
                "--early-stopping-patience",
                "3",
                "--lr-plateau-patience",
                "1",
                "--validation-min-delta-nt",
                "0.05",
            ]
        )
    )
    assert initial["stop_reason"] == "target_epochs_reached"
    assert initial["validation_control"]["learning_rate_scale"] == 0.5
    archived = work / "models/plateau/heads.epoch_0002.pt"
    before = archived.read_bytes()

    for name, mode in (
        ("plateau", ["--resume"]),
        ("branch", ["--resume-from", str(archived)]),
    ):
        resumed = joint_command.run(
            parser.parse_args([*common, "--run-id", name, "--epochs", "8", *mode])
        )
        assert resumed["completed_epoch"] == 4
        assert resumed["stop_reason"] == "early_stopping"
        result = Path(resumed["result_dir"])
        best = json.loads((result / "best_checkpoint.json").read_text())
        assert best["epoch"] == 4
        assert (result / "sequence_test_epoch_0004.json").is_file()
        rows = [
            json.loads(line)
            for line in (work / "logs" / name / "train.jsonl").read_text().splitlines()
        ]
        validations = [row for row in rows if row["split"] == "validation"]
        assert [row["epoch"] for row in validations] == [1, 2, 3, 4]
        assert validations[2]["learning_rates"] == pytest.approx(
            {"poly_heads": 5e-4, "encoder_tail": 5e-6}
        )
        assert validations[3]["learning_rates"] == pytest.approx(
            {"poly_heads": 2.5e-4, "encoder_tail": 2.5e-6}
        )
        checkpoint = torch.load(work / "models" / name / "heads.pt", weights_only=False)
        assert checkpoint["validation_control"]["epochs_without_improvement"] == 3
        assert checkpoint["validation_control"]["learning_rate_scale"] == 0.25
    assert archived.read_bytes() == before

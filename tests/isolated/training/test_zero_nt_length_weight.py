"""Opt-in zero regression changes preserve legacy checkpoints and optimizer state."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

from holypoly.datasets import prepare_sequence
from holypoly.models.joint_model import create_joint_optimizer
from holypoly.training import engine, joint_command
from holypoly.training.engine import CheckpointContext, load_checkpoint, save_checkpoint
from holypoly.training.joint_branch import materialize_joint_branch, plan_joint_branch
from holypoly.training.losses import PolyLossWeights
from tests.isolated.datasets.test_prepare_sequence import sequence_setup
from tests.isolated.training.test_joint_resume import _config, _history_row
from tests.isolated.training.test_status_gradient_isolation import (
    model_and_batch,
    output_and_losses,
)


def test_zero_weight_switch_preserves_optimizer_and_other_loss_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Restore historical moments and relax only the explicitly requested weight."""
    monkeypatch.setattr(engine, "require_single_cuda_device", lambda _: None)
    for name, function in (
        ("current_device", lambda: 0),
        ("get_device_name", lambda _: "synthetic"),
        ("get_rng_state_all", lambda: []),
        ("set_rng_state_all", lambda _: None),
    ):
        monkeypatch.setattr(torch.cuda, name, function)
    model, batch = model_and_batch(False)
    optimizer = create_joint_optimizer(
        model, head_learning_rate=0.001, encoder_learning_rate=1e-5, weight_decay=0
    )
    _, losses = output_and_losses(model, batch)
    losses["total_loss"].backward()
    optimizer.step()
    weights = PolyLossWeights(lambda_location=0, length_loss="huber")
    context = CheckpointContext(
        17, "synthetic", {}, "synthetic", weights, "synthetic", joint_config=_config()
    )
    source = tmp_path / "legacy.pt"
    save_checkpoint(
        source,
        model=model,
        optimizer=optimizer,
        epoch=3,
        global_step=9,
        context=context,
    )
    payload = torch.load(source, weights_only=False)
    payload["loss_config"].pop("zero_nt_length_weight")
    torch.save(payload, source)
    original_bytes = source.read_bytes()
    original_state = optimizer.state_dict()
    requested = {**_config(), "zero_nt_length_weight": 0.0}
    restore = dict(
        model=model,
        optimizer=optimizer,
        device=torch.device("cpu"),
        joint_config=requested,
        loss_weights=replace(weights, zero_nt_length_weight=0),
    )
    with pytest.raises(ValueError, match="zero_nt_length_weight"):
        load_checkpoint(source, **restore)
    state = load_checkpoint(source, **restore, allow_zero_nt_length_weight_change=True)
    assert (state.epoch, state.global_step) == (3, 9)
    restored_state = optimizer.state_dict()
    assert restored_state["param_groups"] == original_state["param_groups"]
    torch.testing.assert_close(restored_state["state"], original_state["state"])
    with pytest.raises(ValueError, match="loss configuration"):
        load_checkpoint(
            source,
            **{
                **restore,
                "loss_weights": replace(
                    weights, zero_nt_length_weight=0, lambda_status=0.5
                ),
            },
            allow_zero_nt_length_weight_change=True,
        )
    assert source.read_bytes() == original_bytes
    change = {
        "after_epoch": 3,
        "global_step": 9,
        "from_weight": 1.0,
        "to_weight": 0.0,
        "recorded_utc": "synthetic",
    }
    child = tmp_path / "child.pt"
    save_checkpoint(
        child,
        model=model,
        optimizer=optimizer,
        epoch=4,
        global_step=12,
        context=replace(
            context,
            joint_config=requested,
            loss_weights=restore["loss_weights"],
            zero_nt_length_weight_changes=(change,),
        ),
    )
    saved = torch.load(child, weights_only=False)
    assert saved["zero_nt_length_weight_changes"] == [change]
    assert load_checkpoint(child, **restore).epoch == 4


def test_zero_weight_branch_and_strict_resume_are_readonly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dry-run permits a recorded legacy-to-zero branch, then requires its policy."""
    args, _, data, work, manifest = sequence_setup(tmp_path)
    prepare_sequence.prepare(args)
    model_dir = work / "model"
    model_dir.mkdir()
    (model_dir / "config.toml").write_text(
        "[model.seqdist]\nstate_len=1\n[model.encoder.transformer_encoder]\ndepth=2\n"
    )
    arguments = [
        "--config",
        str(args.config),
        "--manifest",
        str(manifest),
        "--sequence-manifest",
        str(work / args.output_dir / "sequence_manifest.tsv"),
        "--model-dir",
        str(model_dir),
        "--head-type",
        "tcn",
        "--chunk-size-samples",
        "252",
        "--batch-size",
        "8",
        "--run-id",
        "parent",
        "--epochs",
        "4",
        "--dry-run",
    ]

    def forbidden(*_args, **_kwargs):
        raise AssertionError("dry-run must not read model/signal or allocate GPU")

    monkeypatch.setattr(torch.cuda, "device_count", forbidden)
    monkeypatch.setattr(joint_command, "load_bonito_v5_model", forbidden)
    summary = joint_command.run(joint_command.build_parser().parse_args(arguments))
    saved_config = summary["joint_config"]
    assert "zero_nt_length_weight" not in saved_config
    log = work / "logs/parent/train.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text(
        "".join(
            json.dumps(_history_row(epoch, split, saved_config)) + "\n"
            for epoch in (1, 2, 3)
            for split in ("train", "validation")
        )
    )
    result = Path(summary["result_dir"])
    result.mkdir(parents=True)
    (result / "run_summary.json").write_text(json.dumps(summary))
    (result / "basecalling_validation_baseline.json").write_text("{}\n")
    parent = work / "models/parent"
    parent.mkdir(parents=True)
    legacy_loss = asdict(PolyLossWeights(length_loss="huber"))
    legacy_loss.pop("zero_nt_length_weight")
    for epoch in (1, 2, 3):
        torch.save(
            {
                "epoch": epoch,
                "global_step": epoch * 3,
                "joint_config": saved_config,
                "loss_config": legacy_loss,
            },
            parent / f"heads.epoch_{epoch:04d}.pt",
        )
    branch_args = joint_command.build_parser().parse_args(
        [
            *arguments,
            "--run-id",
            "child",
            "--resume-from",
            "models/parent/heads.epoch_0003.pt",
            "--zero-nt-length-weight",
            "0",
        ]
    )
    before = {p: p.read_bytes() for p in work.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="zero_nt_length_weight"):
        joint_command.run(branch_args)
    branch_args.allow_zero_nt_length_weight_change = True
    branched = joint_command.run(branch_args)
    assert branched["joint_config"]["zero_nt_length_weight"] == 0
    assert branched["loss_config"]["zero_nt_length_weight"] == 0
    changes = branched["zero_nt_length_weight_changes"]
    assert changes[0]["from_weight"] == 1 and changes[0]["to_weight"] == 0
    assert changes[0]["after_epoch"] == 3
    assert before == {p: p.read_bytes() for p in work.rglob("*") if p.is_file()}
    plan = plan_joint_branch(
        Path("models/parent/heads.epoch_0003.pt"),
        output_checkpoint=work / "models/child/heads.pt",
        output_log=work / "logs/child/train.jsonl",
        output_result=Path(branched["result_dir"]),
        work_root=work,
        data_root=data,
        project_root=Path(__file__).resolve().parents[3],
    )
    materialize_joint_branch(plan, branched)
    child_config = branched["joint_config"]
    with plan.output_log.open("a") as stream:
        for split in ("train", "validation"):
            stream.write(json.dumps(_history_row(4, split, child_config)) + "\n")
    torch.save(
        {
            "epoch": 4,
            "global_step": 12,
            "joint_config": child_config,
            "loss_config": branched["loss_config"],
            "zero_nt_length_weight_changes": changes,
        },
        plan.output_checkpoint,
    )
    resume = joint_command.build_parser().parse_args(
        [
            *arguments,
            "--run-id",
            "child",
            "--resume",
            "--epochs",
            "5",
            "--zero-nt-length-weight",
            "0",
        ]
    )
    assert joint_command.run(resume)["zero_nt_length_weight_changes"] == changes
    resume.zero_nt_length_weight = 1
    with pytest.raises(ValueError, match="zero_nt_length_weight"):
        joint_command.run(resume)
    resume.zero_nt_length_weight = 0
    resume.supervise_status = False
    with pytest.raises(ValueError, match="requires status supervision"):
        joint_command.run(resume)

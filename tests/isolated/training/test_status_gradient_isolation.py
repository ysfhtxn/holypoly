"""Synthetic gradient routing, checkpoint and historical-branch ablation checks."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from holypoly.datasets import prepare_sequence
from holypoly.models.joint_model import JointHolypolyModel, create_joint_optimizer
from holypoly.training import engine, joint_command
from holypoly.training.data import collate_poly_training_examples
from holypoly.training.engine import CheckpointContext, load_checkpoint, save_checkpoint
from holypoly.training.joint_branch import materialize_joint_branch, plan_joint_branch
from holypoly.training.losses import PolyAuxiliaryLoss, PolyLossWeights
from tests.isolated.datasets.test_prepare_sequence import sequence_setup
from tests.isolated.training.test_joint_resume import _config, _history_row
from tests.isolated.training.test_reference_joint import (
    joint_basecaller,
    weak_status_examples,
)


def model_and_batch(isolated: bool):
    """Construct a padded zero/positive batch and a tiny partially unfrozen model."""
    model = JointHolypolyModel(
        joint_basecaller(),
        head_type="tcn",
        length_head_mode="sum",
        length_head_type="gated_rate_integral",
        isolate_status_gradients=isolated,
    ).eval()
    batch = collate_poly_training_examples(
        weak_status_examples(),
        supervise_status=True,
        local_speeds={"synthetic-0": 12.0, "synthetic-150": 14.0},
        require_s_local=True,
    )
    return model, batch


def output_and_losses(model, batch):
    """Keep the actual three-class status CE and nt-space Huber loss."""
    output = model(batch.signal, batch.raw_padding_mask, s_local=batch.s_local)
    losses = PolyAuxiliaryLoss(PolyLossWeights(lambda_location=0, length_loss="huber"))(
        output, batch.location_targets, batch.true_length_nt, batch.status_targets
    )
    return output, losses


@pytest.mark.parametrize("isolated", [False, True])
def test_status_ce_only_reaches_classifiers_when_isolated(isolated: bool) -> None:
    torch.manual_seed(17)
    model, batch = model_and_batch(isolated)
    _, losses = output_and_losses(model, batch)
    losses["status_loss"].backward()
    for name, parameter in model.named_parameters():
        if ".status_classifier." in name:
            assert parameter.grad is not None and parameter.grad.abs().sum() > 0
        elif isolated:
            assert parameter.grad is None, name
    if not isolated:
        for module in (
            model.basecaller.encoder.transformer_encoder[-1],
            model.location_head.projection,
            model.location_head.blocks,
            model.length_head.projection,
            model.length_head.blocks,
        ):
            assert any(
                p.grad is not None and p.grad.abs().sum() > 0
                for p in module.parameters()
            )
    # Status CE never directly uses either integral projection.
    assert model.length_head.gate_proj.weight.grad is None
    assert model.length_head.rate_proj.weight.grad is None


def test_isolation_preserves_forward_and_other_loss_gradients() -> None:
    torch.manual_seed(23)
    ordinary, batch = model_and_batch(False)
    isolated, _ = model_and_batch(True)
    isolated.load_state_dict(ordinary.state_dict(), strict=True)
    assert ordinary.head_config == isolated.head_config
    assert ordinary.state_dict().keys() == isolated.state_dict().keys()
    outputs = []
    for model in (ordinary, isolated):
        output, losses = output_and_losses(model, batch)
        outputs.append(output)
        # A synthetic score objective verifies the original basecalling path;
        # native CTC-CRF backward remains covered by the CUDA integration tests.
        (
            losses["length_loss"] + 0.1 * output.basecall_scores.square().mean()
        ).backward()
    for field in ("length_nt", "frame_poly_prob", "frame_rate"):
        torch.testing.assert_close(
            getattr(outputs[0].length, field),
            getattr(outputs[1].length, field),
            rtol=0,
            atol=0,
        )
    torch.testing.assert_close(outputs[0].basecall_scores, outputs[1].basecall_scores)
    torch.testing.assert_close(
        outputs[0].location.status_logits, outputs[1].location.status_logits
    )
    torch.testing.assert_close(
        outputs[0].length.status_logits, outputs[1].length.status_logits
    )
    for (name, left), (_, right) in zip(
        ordinary.named_parameters(), isolated.named_parameters(), strict=True
    ):
        if left.grad is None:
            assert right.grad is None, name
        else:
            torch.testing.assert_close(left.grad, right.grad, rtol=0, atol=0)
    for module in (
        isolated.length_head.gate_proj,
        isolated.length_head.rate_proj,
        isolated.length_head.blocks,
        isolated.basecaller.encoder.transformer_encoder[-1],
    ):
        assert any(
            p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters()
        )


def test_checkpoint_restores_optimizer_and_records_policy_transition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name, function in (
        ("current_device", lambda: 0),
        ("get_device_name", lambda _: "synthetic"),
        ("get_rng_state_all", lambda: []),
        ("set_rng_state_all", lambda _: None),
    ):
        monkeypatch.setattr(torch.cuda, name, function)
    monkeypatch.setattr(engine, "require_single_cuda_device", lambda _: None)
    ordinary, batch = model_and_batch(False)
    optimizer = create_joint_optimizer(
        ordinary, head_learning_rate=0.001, encoder_learning_rate=1e-5, weight_decay=0
    )
    _, losses = output_and_losses(ordinary, batch)
    losses["total_loss"].backward()
    optimizer.step()
    weights = PolyLossWeights(lambda_location=0, length_loss="huber")
    context = CheckpointContext(
        17, "synthetic", {}, "synthetic", weights, "synthetic", joint_config=_config()
    )
    original_path = tmp_path / "ordinary.pt"
    save_checkpoint(
        original_path,
        model=ordinary,
        optimizer=optimizer,
        epoch=3,
        global_step=9,
        context=context,
    )
    source_bytes = original_path.read_bytes()
    isolated, _ = model_and_batch(True)
    restored_optimizer = create_joint_optimizer(
        isolated, head_learning_rate=0.001, encoder_learning_rate=1e-5, weight_decay=0
    )
    requested = {**_config(), "isolate_status_gradients": True}
    restore_args = dict(
        model=isolated,
        optimizer=restored_optimizer,
        device=torch.device("cpu"),
        joint_config=requested,
        loss_weights=weights,
    )
    with pytest.raises(ValueError, match="isolate_status_gradients"):
        load_checkpoint(original_path, **restore_args)
    position = load_checkpoint(
        original_path, **restore_args, allow_status_gradient_change=True
    )
    assert position.epoch == 3 and position.global_step == 9
    restored_state = restored_optimizer.state_dict()
    original_state = optimizer.state_dict()
    assert restored_state["param_groups"] == original_state["param_groups"]
    torch.testing.assert_close(restored_state["state"], original_state["state"])
    payload = torch.load(original_path, weights_only=False)
    changes = joint_command._resume_status_gradient_changes(
        payload, requested, "synthetic"
    )
    assert changes == [
        {
            "after_epoch": 3,
            "global_step": 9,
            "from_isolated": False,
            "to_isolated": True,
            "recorded_utc": "synthetic",
        }
    ]
    isolated_path = tmp_path / "isolated.pt"
    save_checkpoint(
        isolated_path,
        model=isolated,
        optimizer=restored_optimizer,
        epoch=4,
        global_step=12,
        context=replace(
            context, joint_config=requested, status_gradient_changes=tuple(changes)
        ),
    )
    saved = torch.load(isolated_path, weights_only=False)
    assert saved["status_gradient_changes"] == changes
    assert (
        joint_command._resume_status_gradient_changes(saved, requested, "later")
        == changes
    )
    assert original_path.read_bytes() == source_bytes
    same_policy, _ = model_and_batch(True)
    restore_args["model"] = same_policy
    restore_args["optimizer"] = create_joint_optimizer(
        same_policy,
        head_learning_rate=0.001,
        encoder_learning_rate=1e-5,
        weight_decay=0,
    )
    assert load_checkpoint(isolated_path, **restore_args).epoch == 4
    _, losses = output_and_losses(same_policy, batch)
    losses["status_loss"].backward()
    assert all(
        p.grad is None
        for name, p in same_policy.named_parameters()
        if ".status_classifier." not in name
    )


def test_historical_policy_branch_and_later_resume_are_readonly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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
        "5",
        "--dry-run",
    ]

    def forbidden(*_args, **_kwargs):
        raise AssertionError(
            "dry run must not initialize weights, signal readers or GPU"
        )

    monkeypatch.setattr(torch.cuda, "device_count", forbidden)
    monkeypatch.setattr(joint_command, "load_bonito_v5_model", forbidden)
    summary = joint_command.run(joint_command.build_parser().parse_args(arguments))
    config = summary["joint_config"]
    assert "isolate_status_gradients" not in config
    log = work / "logs/parent/train.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text(
        "".join(
            json.dumps(_history_row(epoch, split, config)) + "\n"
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
    for epoch in (1, 2, 3):
        torch.save(
            {"epoch": epoch, "global_step": 3 * epoch, "joint_config": config},
            parent / f"heads.epoch_{epoch:04d}.pt",
        )
    branch_args = joint_command.build_parser().parse_args(
        [
            *arguments,
            "--run-id",
            "child",
            "--resume-from",
            str(parent / "heads.epoch_0003.pt"),
            "--isolate-status-gradients",
        ]
    )
    before = {p: p.read_bytes() for p in work.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="isolate_status_gradients"):
        joint_command.run(branch_args)
    branch_args.allow_status_gradient_change = True
    branched = joint_command.run(branch_args)
    assert branched["joint_config"]["isolate_status_gradients"] is True
    assert branched["status_gradient_changes"][0]["after_epoch"] == 3
    assert {p: p.read_bytes() for p in work.rglob("*") if p.is_file()} == before
    plan = plan_joint_branch(
        parent / "heads.epoch_0003.pt",
        output_checkpoint=work / "models/child/heads.pt",
        output_log=work / "logs/child/train.jsonl",
        output_result=Path(branched["result_dir"]),
        work_root=work,
        data_root=data,
        project_root=tmp_path / "project",
    )
    materialize_joint_branch(plan, branched)
    new_config = branched["joint_config"]
    with plan.output_log.open("a") as stream:
        for split in ("train", "validation"):
            stream.write(json.dumps(_history_row(4, split, new_config)) + "\n")
    torch.save(
        {
            "epoch": 4,
            "global_step": 12,
            "joint_config": new_config,
            "status_gradient_changes": branched["status_gradient_changes"],
        },
        plan.output_checkpoint,
    )
    resume = joint_command.build_parser().parse_args(
        [
            *arguments,
            "--run-id",
            "child",
            "--resume",
            "--isolate-status-gradients",
        ]
    )
    before_resume = {p: p.read_bytes() for p in work.rglob("*") if p.is_file()}
    resumed = joint_command.run(resume)
    assert resumed["status_gradient_changes"] == branched["status_gradient_changes"]
    assert {p: p.read_bytes() for p in work.rglob("*") if p.is_file()} == before_resume
    resume.isolate_status_gradients = False
    with pytest.raises(ValueError, match="isolate_status_gradients"):
        joint_command.run(resume)
    for flags in (["--head-type", "legacy"], ["--no-supervise-status"]):
        invalid = joint_command.build_parser().parse_args(
            [
                *arguments,
                "--isolate-status-gradients",
                *flags,
            ]
        )
        with pytest.raises(ValueError, match="TCN and status supervision"):
            joint_command.run(invalid)

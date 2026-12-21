"""Bounded C5 training control. Only the length-status classifier pooling varies."""

from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import toml
import torch
from cohort import NT, check, read_json, sha
from measures import save_table
from probe import describe, evaluate, pooling, summarize
from run import write_json
from study import utc
from torch.utils.data import DataLoader, Subset

from diagnostics.v5b_d1.train import verify_optimizer
from holypoly.models.joint_model import JointHolypolyModel, create_joint_optimizer
from holypoly.models.model import load_bonito_v5_model
from holypoly.training.data import (
    ManifestSplit,
    PolyTrainingDataset,
    collate_poly_training_examples,
)
from holypoly.training.engine import CheckpointContext, load_checkpoint, save_checkpoint
from holypoly.training.joint_engine import train_joint_epoch, validate_sequences
from holypoly.training.losses import PolyAuxiliaryLoss, PolyLossWeights
from holypoly.training.sequence_data import SequenceDataset


def trajectory_ids(frame, batch, seed):
    """Take two random intact batches per nominal group for interim checks."""
    rng = np.random.default_rng(seed)
    chosen = []
    for nt in sorted(frame[NT].unique()):
        starts = [
            i
            for i in range(0, len(frame) - batch + 1, batch)
            if frame[NT].iloc[i : i + batch].eq(nt).all()
        ]
        chosen.extend(rng.choice(starts, 2, replace=False).tolist())
    return [i for start in sorted(chosen) for i in range(start, start + batch)]


def streams(sets, reader):
    """Keep the same selected calibrated signals and label objects for both arms."""
    output = {}
    for key, records in sets.items():
        if key.startswith("length"):
            output[key] = PolyTrainingDataset(records, reader)
        else:
            split = ManifestSplit(key.split("_")[1])
            output[key] = SequenceDataset(records, reader, split=split)
    return output


def restore_control(path, meta, cfg, weights, device, epoch):
    """Reload the chosen C RNG, optimizer, frozen tensors and both Poly heads."""
    model = JointHolypolyModel(
        load_bonito_v5_model(
            Path(meta["files"]["model_config"]).parent, device=str(device)
        ),
        unfreeze_last_layers=cfg["unfreeze_last_layers"],
        isolate_status_gradients=cfg.get("isolate_status_gradients", False),
        **meta["head"],
    ).to(device)
    optimizer = create_joint_optimizer(
        model,
        head_learning_rate=cfg["head_learning_rate"],
        encoder_learning_rate=cfg["encoder_learning_rate"],
        weight_decay=cfg["weight_decay"],
    )
    state = load_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        device=device,
        data_order_seed=cfg["random_seed"],
        loss_weights=weights,
        joint_config=cfg,
    )
    check(
        state.epoch == epoch
        and state.global_step == epoch * cfg["v5b"]["draws_per_epoch"]["sequence"]
        and model.length_head_scalars()["b_exit"] == 0,
        "invalid starting point",
    )
    verify_optimizer(model, optimizer, cfg, state.global_step)
    return model, optimizer, state


@contextmanager
def monitor(head):
    """Observe the classifier without changing gradients or clipping."""
    measurements = []

    def observe(module, inputs, output):
        """Collect actual GELU saturation during training [B,64]."""
        measurements.append([len(output), output.detach().eq(0).all(1).sum()])

    def grad(value):
        """Record pre-clip gradients of the first weight once per step."""
        measurements[-1].append(value.detach().norm())

    h1 = head.status_classifier[1].register_forward_hook(observe)
    h2 = head.status_classifier[0].weight.register_hook(grad)
    try:
        yield measurements
    finally:
        h1.remove()
        h2.remove()


def interim(model, datasets, frame, indices, batch, device, mode, steps):
    """Use a fixed, disjoint subset of validation for short trajectory snapshots."""
    rows = evaluate(
        model,
        Subset(datasets["length_validation"], indices),
        frame.iloc[indices],
        batch,
        device,
        mode,
    )
    rows["model"] = mode
    desc = describe(rows, mode)
    hit = (rows.predicted_nt - rows[NT]).abs().le(10)
    desc.update(
        steps=steps,
        within_10=int(hit.sum()),
        zero_over_10=int((rows[NT].eq(0) & ~hit).sum()),
    )
    return desc


def controlled_updates(
    model,
    optimizer,
    datasets,
    frame,
    mode,
    plan,
    state,
    cfg,
    weights,
    device,
    folder,
    snapshot,
):
    """Accumulate 64-step blocks with the archived three objectives and rates."""
    width = cfg["length_batch_size"]
    n = plan["steps"]
    total = len(datasets["length_train"])
    check((n - 1) * width < total <= n * width, "length and sequence batches differ")
    indices = trajectory_ids(frame, width, plan["seed"])
    logs, grads = [], []
    snapshots = [interim(model, datasets, frame, indices, width, device, mode, 0)]
    for start in range(0, n, 64):
        stop = min(start + 64, n)
        positions = range(start * width, min(stop * width, total))
        lengths = DataLoader(
            datasets["length_train"],
            batch_size=width,
            sampler=positions,
            generator=torch.Generator().manual_seed(plan["seed"] + state.epoch + 1),
            collate_fn=partial(
                collate_poly_training_examples,
                supervise_status=True,
                require_s_local=True,
            ),
        )
        heads = [[datasets["sequence_train"][i]] for i in range(start, stop)]
        with pooling(model.length_head, mode), monitor(model.length_head) as updates:
            train, seq = train_joint_epoch(
                model,
                lengths,
                heads,
                PolyAuxiliaryLoss(weights),
                optimizer,
                lambda_basecall=cfg["lambda_basecall"],
                device=device,
                gradient_clip_norm=cfg["gradient_clip_norm"],
                global_step=state.global_step + start,
            )
        check(
            train.global_step == state.global_step + stop
            and train.examples == len(positions)
            and seq["sequence_examples"] == len(updates) == stop - start,
            "training streams diverged",
        )
        verify_optimizer(model, optimizer, cfg, train.global_step)
        for step, (size, zero, norm) in enumerate(updates, start + 1):
            grads.append(
                dict(step=step, n=size, gelu_zero=int(zero), grad_norm=float(norm))
            )
        logs.append(dict(start=start, stop=stop, losses=train.losses, **seq))
        print(
            utc(),
            mode,
            "steps",
            stop,
            "length",
            train.losses["length_loss"],
            "status",
            train.losses["status_loss"],
        )
        if stop in plan.get("save_steps", ()):
            snapshot(stop)
        if stop < n:
            snapshots.append(
                interim(model, datasets, frame, indices, width, device, mode, stop)
            )
    snapshots.append(interim(model, datasets, frame, indices, width, device, mode, n))
    check(np.isfinite([r["grad_norm"] for r in grads]).all(), "nonfinite gradient")
    write_json(folder / "train_blocks.json", dict(blocks=logs))
    save_table(pd.DataFrame(grads), folder / "gradients.tsv")
    save_table(pd.DataFrame(snapshots), folder / "trajectory.tsv")
    return state.global_step + n


def verify_origin(out, path, parent, epoch):
    """Validate the training origin against current and legacy replay receipts."""
    tag = f"C_e{epoch}"
    replay = read_json(out / "probe.json")
    saved = replay["models"][tag]
    check(
        replay["status"] == "complete"
        and not saved["audit"]["status_changed"]
        and not saved["audit"]["group_changed"],
        f"inspect C{epoch} decision differences before comparing training",
    )
    check(
        Path(saved["checkpoint"]).parts[-2:] == path.parts[-2:]
        and saved["epoch"] == parent["completed_epoch"] == epoch
        and saved["global_step"] == parent["global_step"],
        f"C{epoch} replay identity differs from training summary",
    )
    digest = sha(path)
    check(
        digest == parent["checkpoint_sha256"],
        f"C{epoch} file differs from training summary",
    )
    if "checkpoint_sha256" in saved:
        check(
            digest == saved["checkpoint_sha256"], f"C{epoch} file differs from replay"
        )
        return "training_summary_and_replay"

    # Legacy probes verified C5 against the training summary before replacing
    # sha256 with the table digests. Require the complete, unchanged audit.
    check(epoch == 5, "missing replay checkpoint digest")
    folder = out / tag
    files = {
        "reads.tsv",
        "exceptions.tsv",
        "activation.tsv",
        "thresholds.tsv",
        "by_length.tsv",
    }
    check(
        isinstance(saved.get("sha256"), dict)
        and saved["sha256"].keys() == files
        and read_json(folder / "audit.json") == saved
        and all(sha(folder / name) == saved["sha256"][name] for name in files),
        "incomplete or changed legacy C5 replay",
    )
    return "training_summary_and_legacy_audit"


def verify_c5(out, path, parent):
    """Retain compatibility with the previous C5 replay verification entry."""
    return verify_origin(out, path, parent, 5)


def save_control(
    steps, *, folder, mode, plan, state, model, optimizer, context, work, data
):
    """Record actual progress and prevent partial snapshots claiming a full epoch."""
    cfg = context.joint_config
    full = steps == cfg["v5b"]["draws_per_epoch"]["sequence"]
    epoch = state.epoch + int(full)
    description = dict(
        status_pooling=mode,
        completed_steps_in_epoch=steps,
        streams=plan["streams"],
        diagnostic_only=True,
        run_id=folder.parent.name,
        target_epoch=state.epoch + 1,
        epoch_complete=full,
    )
    if not full:
        description["partial_epoch"] = state.epoch + 1
    conf = dict(cfg, diagnostic_control=description)
    name = f"epoch_{epoch:04d}.pt" if full else "partial.pt"
    if steps < plan["steps"]:
        name = f"step_{steps:04d}.pt"
    path = folder / name
    check(not path.exists() and not path.is_symlink(), f"existing snapshot {path}")
    save_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        epoch=epoch,
        global_step=state.global_step + steps,
        context=replace(context, joint_config=conf),
        data_root=data,
        work_root=work,
    )
    saved = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    check(
        saved["joint_config"] == conf
        and saved["global_step"] == state.global_step + steps
        and saved["epoch"] == epoch
        and saved["optimizer_state_dict"]["state"],
        "invalid diagnostic snapshot",
    )
    print(utc(), "checkpoint", path)


def run_control(out, sets, reader, frame, jobs, meta, device, plan, info, work, data):
    """Pair the two runs and preserve branch-specific metadata in each checkpoint."""
    epoch = plan.get("start_epoch", 5)
    _, path, parent = jobs[f"C_e{epoch}"]
    verification = verify_origin(out, path, parent, epoch)
    info[f"c{epoch}_verification"] = verification
    info["checkpoint_sha256"] = parent["checkpoint_sha256"]
    print(utc(), f"C{epoch} verified", verification)
    for name in ("model_config", "bonito_weights"):
        check(
            sha(Path(meta["files"][name])) == meta["sha256"][name],
            "model input changed",
        )
    cfg = parent["joint_config"]
    weights = PolyLossWeights(**parent["loss_config"])
    datasets = streams(sets, reader)
    references = [[ex] for ex in datasets["sequence_validation"]]
    check(
        len(references) == plan["streams"]["sequence_validation"]["n"],
        "reference count mismatch",
    )
    results = {}
    rng = None
    for mode in ("sum", "mean"):
        folder = out / ("control_" + mode)
        folder.mkdir()
        start = utc()
        model, optimizer, state = restore_control(
            path, meta, cfg, weights, device, epoch
        )
        if rng is None:
            rng = torch.cuda.get_rng_state(device)
            cpu = torch.get_rng_state()
            info["reference_before"] = validate_sequences(
                model, references, device=device
            )
            torch.cuda.set_rng_state(rng, device)
            torch.set_rng_state(cpu)
        check(
            torch.equal(torch.cuda.get_rng_state(device), rng)
            and torch.equal(torch.get_rng_state(), cpu),
            "unpaired RNG",
        )
        before = {
            k: v.detach().clone() for k, v in model.basecaller.state_dict().items()
        }
        tail = {
            k
            for k, v in model.basecaller.named_parameters(remove_duplicate=False)
            if v.requires_grad
        }
        print(start, mode, "restored", state.global_step)
        context = CheckpointContext(
            random_seed=plan["seed"],
            bonito_commit=info["bonito"],
            model_config=toml.load(meta["files"]["model_config"]),
            manifest_schema_version=plan["manifest_schema"],
            loss_weights=weights,
            git_commit=info["git"],
            data_order_seed=plan["seed"],
            joint_config=cfg,
            branch_origin=dict(
                checkpoint=str(path),
                sha256=parent["checkpoint_sha256"],
                epoch=state.epoch,
                global_step=state.global_step,
            ),
        )
        snapshot = partial(
            save_control,
            folder=folder,
            mode=mode,
            plan=plan,
            state=state,
            model=model,
            optimizer=optimizer,
            context=context,
            work=work,
            data=data,
        )
        stop = controlled_updates(
            model,
            optimizer,
            datasets,
            frame,
            mode,
            plan,
            state,
            cfg,
            weights,
            device,
            folder,
            snapshot,
        )
        changed = {
            k
            for k, v in model.basecaller.state_dict().items()
            if not torch.equal(v, before[k])
        }
        check(
            changed
            and changed <= tail
            and all(
                p.grad is None
                for p in model.basecaller.parameters()
                if not p.requires_grad
            ),
            "frozen parameter or buffer changed",
        )
        del before
        if mode == "sum":
            final_rng = torch.cuda.get_rng_state(device)
        else:
            check(
                torch.equal(torch.cuda.get_rng_state(device), final_rng),
                "dropout RNG differs",
            )
        snapshot(plan["steps"])
        del snapshot
        rows = evaluate(
            model,
            datasets["length_validation"],
            frame,
            cfg["length_batch_size"],
            device,
            mode,
        )
        rows["model"] = f"C{epoch}_{mode}"
        rows["saved_nt"] = rows.predicted_nt
        rows["failure_reason"] = np.where(
            rows.shared_status.eq("failure"), "shared_status_failure", ""
        )
        save_table(rows.reset_index(), folder / "reads.tsv")
        activation = summarize(folder, rows, mode, plan["thresholds"])
        sequence = validate_sequences(model, references, device=device)
        stats = dict(
            started=start,
            finished=utc(),
            activation=activation,
            sequence=sequence,
            status_pooling=mode,
            global_step=stop,
            encoder_tensors_updated=len(changed),
            frozen_verified=True,
            sha256={p.name: sha(p) for p in folder.iterdir()},
        )
        write_json(folder / "metrics.json", stats)
        results[mode] = stats
        del model, optimizer
    info["arms"] = results
    info["matched_rng"] = True

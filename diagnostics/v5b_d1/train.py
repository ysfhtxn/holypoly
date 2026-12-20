"""Train D1/D3 from C2 or continue validated C3 and D3 runs."""

import argparse
import io
import json
import os
import re
import sys
import traceback
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import toml
import torch
from torch.utils.data import DataLoader

from holypoly.core.config import load_config
from holypoly.datasets.prepare_sequence import sha256
from holypoly.models.joint_model import JointHolypolyModel, create_joint_optimizer
from holypoly.models.model import head_config_from_checkpoint, load_bonito_v5_model
from holypoly.training import joint_command, v5b_command
from holypoly.training.data import (
    ManifestSplit,
    Pod5SignalReader,
    PolyTrainingDataset,
    collate_poly_training_examples,
)
from holypoly.training.engine import (
    CheckpointContext,
    load_checkpoint,
    require_single_cuda_device,
    save_checkpoint,
    set_random_seed,
)
from holypoly.training.joint_engine import (
    joint_log_record,
    train_joint_epoch,
    validate_joint_epoch,
)
from holypoly.training.losses import PolyAuxiliaryLoss, PolyLossWeights
from holypoly.training.progress import timed_stage
from holypoly.training.run_validation import git_commit, single_manifest_version
from holypoly.training.sequence_data import SequenceDataset, collate_sequence_examples
from holypoly.training.v5b_experiment import Experiment
from holypoly.training.v5b_inputs import resolve_inputs
from holypoly.training.v5b_metrics import save_epoch, write_json
from holypoly.training.v5b_sampling import fingerprint

PROJECT = Path(__file__).resolve().parents[2]
PROVENANCE = (
    PROJECT
    / "diagnostics/epoch15_speed_correction/outputs/01_validation/provenance.json"
)


def check(condition, reason):
    """Keep safety checks active under optimized Python."""
    if not condition:
        raise ValueError(reason)


def read(path):
    """Read an existing local run artifact."""
    return json.loads(path.read_text())


class Replay(Experiment):
    """Retain the records already validated during joint command preflight."""

    def prepare(self, records, sequences, joint):
        """Compute the original three C schedules without fetching signals."""
        super().prepare(records, sequences, joint)
        self.records = records
        self.sequences = sequences

    def select_epoch(self, archived, smoke):
        """Use C3 indices exactly, including their prefix for the three-step smoke."""
        actual = self._generate("C", 3)
        check(json.loads(json.dumps(actual)) == archived, "C3 sampling audit differs")
        if smoke:
            for key, width in (("length", self.batch), ("sequence", 1)):
                self.indices[key] = self.indices[key][: 3 * width]
                first = {}
                for i, row in enumerate(self.validation[key]):
                    first.setdefault(row.nt, i)
                indices = list(first.values())
                self.valid_indices[key] = indices
                self.validation[key] = [self.validation[key][i] for i in indices]
        return self.audit()

    def audit(self):
        """Describe the current epoch order and validation membership."""
        audit = {}
        for key, order in self.indices.items():
            ids = [self.training[key][i].read_id for i in order]
            valid = [v.read_id for v in self.validation[key]]
            audit[key] = dict(
                draws=len(ids),
                unique=len(set(ids)),
                index_sha256=fingerprint(order),
                read_id_sha256=fingerprint(ids),
                validation=len(valid),
                validation_sha256=fingerprint(valid),
                raw_samples=sum(self.raw_samples[uid] for uid in ids + valid),
            )
        return audit


def freeze(model, optimizer):
    """Keep C2 AdamW moments for the heads and remove the entire encoder group state."""
    heads, tail = optimizer.param_groups
    check(
        heads["group_name"] == "poly_heads"
        and tail["group_name"] == "encoder_tail"
        and set(tail["params"])
        == {p for p in model.basecaller.parameters() if p.requires_grad}
        and tail["params"],
        "unexpected C2 optimizer groups",
    )
    model.basecaller.requires_grad_(False).eval()
    model.unfreeze_last_layers = 0
    for param in tail["params"]:
        optimizer.state.pop(param, None)
    tail["params"] = []
    check(
        set(heads["params"]) == set(model.trainable_parameters()),
        "D1 trainable parameters differ from C2 heads",
    )


def restore_config(parent_joint, joint):
    """Use the parent sampling metadata for strict restore, changing only D3's LR."""
    if joint["v5b"]["ablation"] == "D1":
        return parent_joint
    check(
        joint["v5b"]["ablation"] == "D3"
        and parent_joint["encoder_learning_rate"] == 1e-5
        and joint["encoder_learning_rate"] == 1e-6
        and joint["unfreeze_last_layers"] == 1
        and joint["head_learning_rate"] == parent_joint["head_learning_rate"],
        "unexpected D3 learning rate or encoder depth",
    )
    return {**parent_joint, "encoder_learning_rate": joint["encoder_learning_rate"]}


def verify_optimizer(model, optimizer, joint, step):
    """Check restored learning rates, active groups and AdamW age before updates."""
    heads, tail = optimizer.param_groups
    check(
        heads["group_name"] == "poly_heads"
        and heads["lr"] == joint["head_learning_rate"]
        and tail["group_name"] == "encoder_tail"
        and tail["lr"] == joint["encoder_learning_rate"]
        and int(optimizer.state[model.length_head.log_alpha]["step"]) == step,
        "unexpected AdamW rates or step",
    )
    encoder = {p for p in model.basecaller.parameters() if p.requires_grad}
    check(
        set(tail["params"]) == encoder
        and bool(encoder) == bool(joint["unfreeze_last_layers"])
        and model.unfreeze_last_layers == joint["unfreeze_last_layers"]
        and all(int(optimizer.state[p]["step"]) == step for p in encoder),
        "unexpected encoder state",
    )


def restore(study, checkpoint, parent, weights, device, target, start_epoch=2):
    """Restore model, moments and RNGs. Only a C2 fork may change policy."""
    study.verify_weights()
    check(start_epoch in (2, 3), "unexpected branch origin")
    joint = parent["joint_config"]
    if start_epoch == 2:
        joint = restore_config(joint, target)
    else:
        check(
            {k: v for k, v in joint.items() if k != "v5b"}
            == {k: v for k, v in target.items() if k != "v5b"},
            "continuation cannot change training configuration",
        )
    arm = target["v5b"]["ablation"]
    model_config = toml.load(study.source.model / "config.toml")
    meta = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    check(
        meta["model_config"] == model_config
        and meta["manifest_schema_version"] == single_manifest_version(study.records)
        and meta["bonito_commit"] == git_commit(PROJECT / "src/bonito")
        and meta["random_seed"] == study.seed
        and meta["epoch"] == start_epoch
        and meta["global_step"] == start_epoch * study.draws["sequence"],
        "invalid parent checkpoint metadata",
    )
    model = JointHolypolyModel(
        load_bonito_v5_model(study.source.model, device=str(device)),
        unfreeze_last_layers=joint["unfreeze_last_layers"],
        **head_config_from_checkpoint(meta),
    ).to(device)
    optimizer = create_joint_optimizer(
        model,
        head_learning_rate=joint["head_learning_rate"],
        encoder_learning_rate=joint["encoder_learning_rate"],
        weight_decay=joint["weight_decay"],
    )
    state = load_checkpoint(
        checkpoint,
        model=model,
        optimizer=optimizer,
        device=device,
        data_order_seed=study.seed,
        loss_weights=weights,
        joint_config=joint,
        allow_learning_rate_change=start_epoch == 2 and arm == "D3",
    )
    check(
        state.epoch == start_epoch and state.global_step == meta["global_step"],
        "wrong restore position",
    )
    if start_epoch == 2 and arm == "D1":
        freeze(model, optimizer)
    verify_optimizer(model, optimizer, target, state.global_step)
    return model, optimizer, state.global_step, model_config


def loaders(study, stack, standard, pipeline, epoch=3):
    """Match C3 batch order, generator seeds, normalization and CPU prefetch."""
    result = {}
    for key in ("length", "sequence"):
        reader = stack.enter_context(
            Pod5SignalReader(
                signal_shift=float(standard["mean"]),
                signal_scale=float(standard["stdev"]),
                max_open_files=pipeline["pod5_reader_cache_size"],
            )
        )
        for split in (ManifestSplit.TRAIN, ManifestSplit.VALIDATION):
            train = split == ManifestSplit.TRAIN
            if key == "length":
                dataset = PolyTrainingDataset(study.records, reader, split=split)
                collate = partial(
                    collate_poly_training_examples,
                    supervise_status=True,
                    require_s_local=True,
                )
            else:
                dataset = SequenceDataset(study.sequences, reader, split=split)
                collate = collate_sequence_examples
            seed = study.seed + epoch + (1_000_000 if key == "sequence" else 0)
            result[key, train] = DataLoader(
                dataset,
                batch_size=study.batch if key == "length" else 1,
                sampler=study.sampler(key, train),
                generator=torch.Generator().manual_seed(seed) if train else None,
                collate_fn=collate,
                num_workers=0,
            )
    return result


def train(study, parent, summary, out, work, data, log, audits):
    """Run consecutive branch epochs in a fresh directory, validating after each."""
    device = torch.device("cuda:0")
    require_single_cuda_device(device)
    check(torch.cuda.device_count() == 1, "choose one GPU")
    set_random_seed(study.seed)
    joint = summary["joint_config"]
    origin = summary["branch_origin"]
    weights = PolyLossWeights(**summary["loss_config"])
    check(
        list(audits) == list(range(origin["epoch"] + 1, study.epochs + 1)),
        "nonconsecutive branch epochs",
    )
    model, optimizer, start, config = restore(
        study,
        Path(origin["checkpoint"]),
        parent,
        weights,
        device,
        joint,
        origin["epoch"],
    )
    summary.update(
        parameter_counts=model.parameter_counts(),
        start_step=start,
        gpu=torch.cuda.get_device_name(0),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        optimizer_rates={g["group_name"]: g["lr"] for g in optimizer.param_groups},
    )
    write_json(out / "plan.json", summary)
    with (log / "train.jsonl").open("x", buffering=1) as handle:
        for epoch, audit in audits.items():
            if origin["epoch"] == 3:
                study._generate("C", epoch)
            check(study.audit() == audit, "epoch schedule changed after preflight")
            study.predictions = []
            write_json(out / f"sampling_{epoch:04d}.json", audit)
            start = run_epoch(
                study,
                summary,
                work,
                data,
                handle,
                epoch,
                model,
                optimizer,
                start,
                config,
                device,
            )
    summary.update(finished_utc=datetime.now(UTC).isoformat(), status="complete")
    write_json(out / "run_summary.json", summary)
    print(
        json.dumps(
            {
                "status": "complete",
                "result": str(out),
                "step": start,
                "smoke": summary["smoke"],
                "frozen_verified": True,
            }
        ),
        flush=True,
    )


def run_epoch(
    study, summary, work, data, handle, epoch, model, optimizer, start, config, device
):
    """Use the live optimizer across epochs and record each validation separately."""
    joint = summary["joint_config"]
    arm = joint["v5b"]["ablation"]
    origin = summary["branch_origin"]
    out = Path(summary["result_dir"])
    audit = study.audit()
    weights = PolyLossWeights(**summary["loss_config"])
    criterion = PolyAuxiliaryLoss(weights)
    timings = summary.setdefault("stage_seconds", {})
    pipeline = summary["input_pipeline"]
    prefetch = pipeline["prefetch_batches"]
    before = {
        k: v.detach().cpu().clone() for k, v in model.basecaller.state_dict().items()
    }
    tail = {
        name
        for name, param in model.basecaller.named_parameters(remove_duplicate=False)
        if param.requires_grad
    }
    poly = optimizer.param_groups[0]["params"]
    heads = [p.detach().clone() for p in poly]
    with ExitStack() as stack:
        batches = loaders(study, stack, config["standardisation"], pipeline, epoch)
        with timed_stage(f"{arm} epoch {epoch} train", device, timings):
            tr, ts = train_joint_epoch(
                model,
                batches["length", True],
                batches["sequence", True],
                criterion,
                optimizer,
                lambda_basecall=joint["lambda_basecall"],
                device=device,
                gradient_clip_norm=joint["gradient_clip_norm"],
                global_step=start,
                prefetch_batches=prefetch,
                monitor_frozen_sequences=True,
                progress_desc=f"{arm} epoch {epoch} train",
            )
        check(
            tr.examples == audit["length"]["draws"]
            and tr.global_step == start + audit["sequence"]["draws"]
            and ts["sequence_examples"] == audit["sequence"]["draws"]
            and ts["sequence_unique_reads"] == audit["sequence"]["unique"],
            f"training budget differs from {arm} plan",
        )
        check(
            any(not torch.equal(v, p) for v, p in zip(heads, poly, strict=True)),
            "no Poly update",
        )
        verify_optimizer(model, optimizer, joint, tr.global_step)
        with timed_stage(f"{arm} epoch {epoch} validation", device, timings):
            val, vs = validate_joint_epoch(
                model,
                batches["length", False],
                batches["sequence", False],
                criterion,
                device=device,
                global_step=tr.global_step,
                prefetch_batches=prefetch,
                progress_desc=f"{arm} epoch {epoch} validation",
                timings=timings,
                sequence_examples=audit["sequence"]["validation"],
                observe=study.observe,
            )
    check(
        [p.member for p in study.predictions] == study.validation["length"]
        and vs["sequence_examples"] == audit["sequence"]["validation"],
        "validation membership changed",
    )
    changed = {
        k
        for k, v in model.basecaller.state_dict().items()
        if not torch.equal(before[k], v.cpu())
    }
    check(
        changed <= tail
        and bool(changed) == bool(joint["unfreeze_last_layers"])
        and all(
            p.grad is None for p in model.basecaller.parameters() if not p.requires_grad
        ),
        "unexpected Bonito parameter or buffer change",
    )
    summary["encoder_tensors_updated"] = len(changed)
    score = save_epoch(out, epoch, study.predictions, vs)
    for split, metrics, seq in [("train", tr, ts), ("validation", val, vs)]:
        row = joint_log_record(
            metrics,
            seq,
            epoch=epoch,
            split=split,
            lambda_basecall=joint["lambda_basecall"],
            loss_config=summary["loss_config"],
            joint_config=joint,
        )
        row.update(model.length_head_scalars(), stage_seconds=timings)
        row["learning_rates"] = summary["optimizer_rates"]
        print(json.dumps(row, allow_nan=False), file=handle)
    if not summary["smoke"]:
        context = CheckpointContext(
            random_seed=study.seed,
            data_order_seed=study.seed,
            bonito_commit=summary["bonito_commit"],
            git_commit=summary["git_commit"],
            model_config=config,
            manifest_schema_version=single_manifest_version(study.records),
            loss_weights=weights,
            joint_config=joint,
            branch_origin=origin,
            input_pipeline=pipeline,
            learning_rate_changes=tuple(summary["learning_rate_changes"]),
        )
        dest = work / "models" / summary["run_id"] / "heads.pt"
        save_checkpoint(
            dest,
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            global_step=tr.global_step,
            context=context,
            work_root=work,
            data_root=data,
            archive_epoch=True,
        )
        summary["checkpoint_sha256"] = sha256(dest)
        check(
            sha256(dest.parent / f"heads.epoch_{epoch:04d}.pt")
            == summary["checkpoint_sha256"],
            f"{arm} checkpoint copies differ",
        )
    summary.update(
        completed_epoch=epoch if not summary["smoke"] else None,
        global_step=tr.global_step,
        stage_seconds=timings,
        frozen_verified=True,
        peak_gpu_mib=torch.cuda.max_memory_allocated() / 2**20,
        equal_positive=score,
    )
    return tr.global_step


def prepare_c(args, work, data, out):
    """Check the C training contract and recreate the first three schedules."""
    parent_dir = out.parent / args.parent
    parent = read(parent_dir / "run_summary.json")
    joint = parent["joint_config"]
    saved = joint["v5b"]
    check(
        parent["run_id"] == args.parent
        and parent["completed_epoch"] == 3
        and saved["arm"] == "C"
        and not saved["smoke_steps"]
        and saved["validation_only"]
        and joint["unfreeze_last_layers"] == 1,
        "need the completed three-epoch V5-B C run",
    )
    source = resolve_inputs(args.dataset_dir, args.provenance, work, data)
    study = Replay(
        source,
        ("C",),
        joint["random_seed"],
        3,
        joint["length_batch_size"],
        saved["variable_weight"],
        0,
    )
    opts = v5b_command._joint_args(args, study, args.run_id)
    opts.dry_run = True
    # Reuse all joint input checks. The stock plan describes three fresh epochs.
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        reference = joint_command.run(opts, experiment=study)
    current = reference["joint_config"]
    current["v5b"].pop("study_budget")
    expected = {k: v for k, v in saved.items() if k != "study_budget"}
    check(
        current == {**joint, "v5b": expected}
        and reference["loss_config"] == parent["loss_config"]
        and reference["input_pipeline"] == parent["input_pipeline"]
        and reference["pod5_root"] == parent["pod5_root"],
        "parent training contract differs",
    )
    audit = study.select_epoch(read(parent_dir / "sampling_0003.json"), args.smoke)
    raw = Path(reference["pod5_root"]).resolve(strict=True)
    return study, parent, audit, raw


def preflight(args, work, data, out, log):
    """Require an exact C2 lineage, schedule, and unchanged joint data contract."""
    study, parent, audit, raw = prepare_c(args, work, data, out)
    joint = parent["joint_config"]
    expected = {k: v for k, v in joint["v5b"].items() if k != "study_budget"}
    checkpoint = work / "models" / args.parent / "heads.epoch_0002.pt"
    check(
        checkpoint.resolve(strict=True) == checkpoint
        and not any(checkpoint.is_relative_to(p) for p in [data, raw, PROJECT]),
        "unsafe parent checkpoint",
    )
    gate = read(
        out.parent.parent / "v5b_gate_diagnostic" / args.gate_run / "complete.json"
    )
    origin = gate["models"]["C2"]
    check(
        gate["status"] == "complete"
        and origin["epoch"] == 2
        and origin["global_step"] == 2 * study.draws["sequence"]
        and Path(origin["checkpoint"]).parent.name == args.parent
        and origin["sha256"] == sha256(checkpoint),
        "C2 checkpoint hash mismatch",
    )
    for path in (out, log, work / "models" / args.run_id, work / "cache" / args.run_id):
        check(
            path.resolve() == path
            and not path.exists()
            and not path.is_symlink()
            and path.is_relative_to(work)
            and not any(path.is_relative_to(p) for p in [data, raw, PROJECT]),
            f"unsafe or existing output {path}",
        )
    origin = dict(
        parent_run_id=args.parent,
        checkpoint=str(checkpoint),
        sha256=origin["sha256"],
        epoch=2,
        global_step=origin["global_step"],
        parent_git_commit=origin["git_commit"],
    )
    config = {
        **joint,
        "unfreeze_last_layers": 1 if args.ablation == "D3" else 0,
        "encoder_learning_rate": (
            1e-6 if args.ablation == "D3" else joint["encoder_learning_rate"]
        ),
        "v5b": {
            **expected,
            "smoke_steps": 3 if args.smoke else 0,
            "draws_per_epoch": {k: v["draws"] for k, v in audit.items()},
            "validation_counts": {k: v["validation"] for k, v in audit.items()},
            "validation_sha256": {k: v["validation_sha256"] for k, v in audit.items()},
            "order_sha256": [{k: v["index_sha256"] for k, v in audit.items()}],
            "ablation": args.ablation,
            "schedule_epoch": 3,
        },
    }
    started = datetime.now(UTC).isoformat()
    requested = restore_config(joint, config)
    changes = joint_command._resume_learning_rate_changes(
        {**origin, "joint_config": joint}, requested, started
    )
    summary = dict(
        started_utc=started,
        learning_rate_changes=changes,
        command=[sys.executable, *sys.argv],
        config=str(args.config),
        run_id=args.run_id,
        result_dir=str(out),
        log_dir=str(log),
        branch_origin=origin,
        joint_config=config,
        loss_config=parent["loss_config"],
        input_pipeline={
            **parent["input_pipeline"],
            "frozen_sequence_monitor": "per-step",
        },
        pod5_root=str(raw),
        test_evaluated=False,
        smoke=args.smoke,
        manifest_schema_version=single_manifest_version(study.records),
        label_source="construct_nominal_weak_supervision",
        coordinates="raw sample [start,end)",
        git_commit=git_commit(PROJECT),
        bonito_commit=git_commit(PROJECT / "src/bonito"),
        python=sys.version,
        physical_gpu=os.getenv("CUDA_VISIBLE_DEVICES"),
        code_sha256={
            name: sha256(Path(__file__).with_name(name))
            for name in ["train.py", "run.sh"]
        },
        limitations=parent["limitations"],
        logical_signal_gib=sum(v["raw_samples"] for v in audit.values()) * 4 / 2**30,
    )
    return study, parent, summary, audit


def main():
    """Validate or launch one isolated C2 branch in a new output directory."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--ablation", choices=("D1", "D3"), default="D1")
    parser.add_argument("--config", type=Path, default=Path("configs/local.yaml"))
    parser.add_argument(
        "--dataset-dir", type=Path, default=Path("metadata/polyA2p5per-v5-a-70000")
    )
    parser.add_argument("--provenance", type=Path, default=PROVENANCE)
    parser.add_argument("--parent", default="v5b-pilot-s20260923-C")
    parser.add_argument("--gate-run", default="full-20260923-20261219T074142Z")
    parser.add_argument("--run-id")
    parser.add_argument("--smoke", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.run_id:
        prefix = f"v5b-{args.ablation.lower()}-" + ("smoke-" if args.smoke else "")
        args.run_id = prefix + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    check(
        all(
            re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name)
            for name in [args.run_id, args.parent, args.gate_run]
        ),
        "bad run name",
    )
    paths = load_config(args.config).paths
    work = paths.work_root.resolve(strict=True)
    data = paths.data_root.resolve(strict=True)
    out = work / "results/training_evaluation" / args.run_id
    log = work / "logs" / args.run_id
    if args.run:
        check(
            re.fullmatch(r"[0-9]+", os.getenv("CUDA_VISIBLE_DEVICES", "")),
            "set one physical GPU_ID",
        )
    print(args.ablation, "preflight", args.run_id, flush=True)
    study, parent, summary, audit = preflight(args, work, data, out, log)
    print(
        json.dumps(
            dict(
                run=args.run_id,
                ablation=args.ablation,
                encoder_learning_rate=summary["joint_config"]["encoder_learning_rate"],
                smoke=args.smoke,
                output=str(out),
                progress=str(log / "progress.log"),
                streams=audit,
                signal_gib=summary["logical_signal_gib"],
            ),
            indent=2,
        )
    )
    if not args.run:
        return
    launch(study, parent, summary, out, work, data, log, {3: audit})


def launch(study, parent, summary, out, work, data, log, audits):
    """Create isolated outputs and leave a failure marker for interrupted runs."""
    out.mkdir(parents=True)
    log.mkdir(parents=True)
    with (
        (log / "progress.log").open("x", buffering=1) as progress,
        redirect_stderr(progress),
    ):
        try:
            for key in (
                "XDG_CACHE_HOME",
                "CUDA_CACHE_PATH",
                "TORCHINDUCTOR_CACHE_DIR",
                "TRITON_CACHE_DIR",
                "TORCH_HOME",
                "TMPDIR",
                "TORCH_EXTENSIONS_DIR",
            ):
                folder = work / "cache" / summary["run_id"] / key.lower()
                folder.mkdir(parents=True)
                os.environ[key] = str(folder)
            train(study, parent, summary, out, work, data, log, audits)
        except BaseException as exc:
            traceback.print_exc(file=progress)
            write_json(
                out / "failure.json",
                dict(run_id=summary["run_id"], failure_reason=str(exc)),
            )
            raise


if __name__ == "__main__":
    main()

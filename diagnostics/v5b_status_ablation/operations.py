"""Single-GPU replay and status supervision experiments outside the training CLI."""

import json
from dataclasses import replace
from functools import partial

import numpy as np
import pandas as pd
import toml
import torch
from analysis_tables import archived, paired, publish, score
from cohort import check, sha
from conflict import aggregate, diagnose
from control import monitor, restore_control, save_control, streams
from measures import save_table
from probe import annotate, evaluate, pooling
from run import write_json
from study import utc
from torch.utils.data import DataLoader

from diagnostics.v5b_d1.train import verify_optimizer
from holypoly.models.joint_model import JointHolypolyModel, create_joint_optimizer
from holypoly.models.model import load_bonito_v5_model
from holypoly.training.data import collate_poly_training_examples
from holypoly.training.engine import CheckpointContext, ResumeState, set_random_seed
from holypoly.training.joint_engine import train_joint_epoch, validate_sequences
from holypoly.training.losses import PolyAuxiliaryLoss, PolyLossWeights
from holypoly.training.v5b_sampling import fingerprint


class LocationOnlyLoss(PolyAuxiliaryLoss):
    """Apply the same masked CE to location logits and leave regression intact."""

    def forward(self, output, location_targets, training_length_nt, status_targets):
        """The common loss averages the two inputs. Both now point to location."""
        length = replace(output.length, status_logits=output.location.status_logits)
        return super().forward(
            replace(output, length=length),
            location_targets,
            training_length_nt,
            status_targets,
        )


def new_model(inputs):
    """Build the original joint v5 architecture from the verified Bonito model."""
    return JointHolypolyModel(
        load_bonito_v5_model(
            inputs.files["model_config"].parent, device=str(inputs.device)
        ),
        unfreeze_last_layers=inputs.cfg["unfreeze_last_layers"],
        **inputs.meta["head"],
    ).to(inputs.device)


def validate_snapshot(saved, mode, step, plan, cfg):
    """Require the actual pool, source, draw streams and partial/full epoch tag."""
    base = plan["start_epoch"]
    full = step == plan["steps"]
    details = saved["joint_config"].get("diagnostic_control", {})
    check(
        saved["global_step"] == base * plan["steps"] + step
        and saved["epoch"] == base + int(full)
        and saved["branch_origin"]["sha256"] == plan["checkpoint_sha256"]
        and saved["joint_config"] == dict(cfg, diagnostic_control=details)
        and details["diagnostic_only"]
        and details["target_epoch"] == base + 1
        and details["epoch_complete"] == full
        and details["completed_steps_in_epoch"] == step
        and details["status_pooling"] == mode
        and details["streams"] == plan["streams"],
        "wrong pooling, schedule or step in diagnostic weights",
    )


def restore_snapshot(model, inputs, job):
    """Verify trusted archive bytes before loading, using only one live model."""
    mode, step, path, digest = job
    check(sha(path) == digest, f"snapshot digest changed: {path}")
    saved = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    plan = inputs.plan
    if step:
        validate_snapshot(saved, mode, step, plan, inputs.cfg)
    else:
        check(
            saved["epoch"] == 5
            and saved["global_step"] == inputs.parent["global_step"]
            and saved["joint_config"] == inputs.cfg,
            "C5 configuration mismatch",
        )
    check(
        saved["loss_config"] == plan["loss"]
        and saved["random_seed"] == saved["data_order_seed"] == plan["seed"]
        and saved["model_config"] == toml.load(inputs.files["model_config"])
        and saved["manifest_schema_version"] == plan["manifest_schema"]
        and json.loads(json.dumps(saved["head_config"])) == plan["model"],
        "checkpoint architecture or objective differs",
    )
    model.load_state_dict(saved["model_state_dict"], strict=True)
    model.eval()


def validation(inputs, model, datasets, mode, policy, tag, out):
    """Measure full ordered validation plus the fixed reference-head subset."""
    rows = evaluate(
        model,
        datasets["length_validation"],
        inputs.frame,
        inputs.cfg["length_batch_size"],
        inputs.device,
        mode,
    )
    check(np.isfinite(rows.predicted_nt).all(), "nonfinite regression output")
    references = ([ex] for ex in datasets["sequence_validation"])
    seq = validate_sequences(model, references, device=inputs.device)
    check(
        seq["sequence_examples"] == inputs.plan["streams"]["sequence_validation"]["n"],
        "wrong sequence validation size",
    )
    result = score(rows, tag, mode, policy, seq["reference_edit_rate"])
    save_table(result[0].reset_index(), out / "reads.tsv")
    write_json(out / "metrics.json", dict(**result[1], sequence=seq))
    print(utc(), tag, result[1])
    return result


def replay(stage, folder, inputs):
    """P1 validates every checkpoint. P2 measures matched train-batch gradients."""
    plan = inputs.plan
    datasets = streams(inputs.sixth, inputs.reader)
    model = new_model(inputs)
    slots = inputs.slots
    jobs = [("sum", 0, inputs.c5, plan["checkpoint_sha256"]), *inputs.jobs]
    evaluations, pairs, verification, gradients = [], [], [], []
    by_step = {}
    for job in jobs:
        mode, step, path, digest = job
        tag = f"{mode}_{step:04d}" if step else "C5"
        out = folder / tag
        out.mkdir()
        print(utc(), stage, tag, path)
        restore_snapshot(model, inputs, job)
        if stage == "p2":
            data = diagnose(
                model,
                mode,
                datasets,
                slots,
                inputs.cfg,
                plan["loss"],
                inputs.device,
                tag,
            )
            save_table(data, out / "batches.tsv")
            gradients.append(data)
            continue
        result = validation(inputs, model, datasets, mode, "shared", tag, out)
        rows = result[0]
        evaluations.append(result)
        if step in (0, plan["steps"]):
            if step == 0:
                lengths = inputs.frame.C_e5
                statuses = inputs.frame.C_e5_status
            else:
                anchor = archived(
                    inputs.source, "control_" + mode, inputs.train["arms"][mode], plan
                )
                lengths, statuses = anchor.saved_nt, anchor.shared_status
            audit, issues = annotate(tag, rows.copy(), lengths, statuses)
            verification.append(dict(model=tag, **audit))
            save_table(issues.reset_index(), out / "exceptions.tsv")
            print(utc(), tag, audit)
        if step:
            pairs.extend(paired(evaluations[0][0], rows))
            if mode == "sum":
                by_step[step] = rows
            else:
                pairs.extend(paired(by_step[step], rows))
    if stage == "p2":
        write_json(
            folder / "batches.json",
            dict(
                batch_indices=slots,
                streams=plan["streams"],
                mode="eval",
                optimizer_updates=0,
            ),
        )
        save_table(aggregate(pd.concat(gradients)), folder / "conflicts.tsv")
    else:
        publish(folder, evaluations, pairs)
        save_table(pd.DataFrame(verification), folder / "replay.tsv")
        check(
            not any(r["status_changed"] or r["group_changed"] for r in verification),
            "replay changed decisions, inspect p1/replay.tsv before training",
        )


def train_block(
    model, optimizer, datasets, policy, mode, inputs, epoch, start, stop, weights
):
    """Respect the exact two stream orders and keep the final incomplete batch."""
    cfg = inputs.cfg
    width = cfg["length_batch_size"]
    positions = range(start * width, min(stop * width, len(datasets["length_train"])))
    loader = DataLoader(
        datasets["length_train"],
        sampler=positions,
        batch_size=width,
        generator=torch.Generator().manual_seed(inputs.plan["seed"] + epoch),
        collate_fn=partial(
            collate_poly_training_examples, supervise_status=True, require_s_local=True
        ),
    )
    heads = ([datasets["sequence_train"][i]] for i in range(start, stop))
    criterion = (
        LocationOnlyLoss(weights)
        if policy == "location"
        else PolyAuxiliaryLoss(weights)
    )
    origin = (epoch - 1) * inputs.plan["steps"]
    with pooling(model.length_head, mode), monitor(model.length_head) as measured:
        lengths, seq = train_joint_epoch(
            model,
            loader,
            heads,
            criterion,
            optimizer,
            lambda_basecall=cfg["lambda_basecall"],
            device=inputs.device,
            gradient_clip_norm=cfg["gradient_clip_norm"],
            global_step=origin + start,
        )
    check(
        lengths.global_step == origin + stop
        and lengths.examples == len(positions)
        and len(measured) == seq["sequence_examples"] == stop - start,
        "stream lengths or optimizer steps differ",
    )
    verify_optimizer(model, optimizer, cfg, lengths.global_step)
    check(
        all(len(entry) == (2 if policy == "location" else 3) for entry in measured),
        "unexpected status classifier gradient path",
    )
    grads = [
        dict(
            step=start + i,
            n=row[0],
            gelu_zero=int(row[1]),
            length_status_connected=len(row) == 3,
            grad_norm=float(row[2]) if len(row) == 3 else np.nan,
        )
        for i, row in enumerate(measured, 1)
    ]
    print(
        utc(),
        mode,
        policy,
        "steps",
        stop,
        "length",
        lengths.losses["length_loss"],
        "status",
        lengths.losses["status_loss"],
    )
    return dict(start=start, stop=stop, losses=lengths.losses, **seq), grads


def start_arm(inputs, epoch, weights):
    """Pair C5 continuation or the original seed, fresh heads and fresh AdamW."""
    cfg = inputs.cfg
    seed = inputs.plan["seed"]
    set_random_seed(seed)
    if epoch == 6:
        model, opt, state = restore_control(
            inputs.c5, inputs.meta, cfg, weights, inputs.device, 5
        )
        origin = dict(
            checkpoint=str(inputs.c5),
            sha256=inputs.plan["checkpoint_sha256"],
            epoch=5,
            global_step=state.global_step,
        )
    else:
        model = new_model(inputs)
        digest = inputs.study.initialize(model)
        check(
            digest == inputs.initial, "initial parameters differ from archived C pilot"
        )
        opt = create_joint_optimizer(
            model,
            head_learning_rate=cfg["head_learning_rate"],
            encoder_learning_rate=cfg["encoder_learning_rate"],
            weight_decay=cfg["weight_decay"],
        )
        state = ResumeState(epoch=0, global_step=0, random_seed=seed)
        origin = dict(
            initial_parameters_sha256=digest,
            epoch=0,
            global_step=0,
            bonito_sha256=inputs.plan["source"]["bonito_weights"],
        )
    return model, opt, state, origin


def rng_state(device):
    """Capture CPU and CUDA states to verify identical dropout draws."""
    return torch.get_rng_state(), torch.cuda.get_rng_state(device)


def train_pair(stage, folder, inputs, info):
    """P3 changes only status supervision. P4 includes both pooling controls."""
    epoch = 6 if stage == "p3" else 1
    if epoch == 6:
        check(sha(inputs.c5) == inputs.plan["checkpoint_sha256"], "changed C5")
    sets = dict(inputs.sixth if epoch == 6 else inputs.first)
    cfg = inputs.cfg
    width = cfg["length_batch_size"]
    n = inputs.steps
    for name, count in (("length_train", n * width), ("sequence_train", n)):
        sets[name] = sets[name][:count]
    datasets = streams(sets, inputs.reader)
    schedule = {
        k: dict(n=len(v), order=fingerprint([r.read_id for r in v]))
        for k, v in sets.items()
    }
    weights = PolyLossWeights(**inputs.plan["loss"])
    arms = [("sum", "shared"), ("sum", "location")]
    if epoch == 1:
        arms.insert(1, ("mean", "shared"))
    checks = sorted({min(256, n), n})
    write_json(
        folder / "schedule.json",
        dict(
            epoch=epoch, steps=n, streams=schedule, arms=arms, validation_steps=checks
        ),
    )
    starts, results, pairs = {}, [], []
    baseline = {}
    for mode, policy in arms:
        name = mode + "_" + policy
        out = folder / name
        out.mkdir()
        model, opt, state, origin = start_arm(inputs, epoch, weights)
        print(utc(), "Starting", stage, name, origin)
        initial_rng = rng_state(inputs.device)
        before = {
            k: v.detach().clone() for k, v in model.basecaller.state_dict().items()
        }
        tail = {
            k
            for k, p in model.basecaller.named_parameters(remove_duplicate=False)
            if p.requires_grad
        }
        cls = model.length_head.status_classifier
        original = [p.detach().clone() for p in cls.parameters()]
        ablation = dict(
            stage=stage,
            run_id=inputs.out.name,
            policy=policy,
            pooling=mode,
            epoch=epoch,
            diagnostic_only=True,
            streams=schedule,
        )
        sampling = dict(
            cfg["v5b"],
            schedule_epochs=[epoch],
            order_sha256=[inputs.index_orders[epoch]],
        )
        context = CheckpointContext(
            random_seed=inputs.plan["seed"],
            bonito_commit=info["bonito"],
            model_config=toml.load(inputs.files["model_config"]),
            manifest_schema_version=inputs.plan["manifest_schema"],
            loss_weights=weights,
            git_commit=info["git"],
            data_order_seed=inputs.plan["seed"],
            joint_config=dict(cfg, v5b=sampling, status_ablation=ablation),
            branch_origin=origin,
        )
        logs, grads = [], []
        for start in range(0, n, 64):
            stop = min(n, start + 64)
            log, block = train_block(
                model, opt, datasets, policy, mode, inputs, epoch, start, stop, weights
            )
            logs.append(log)
            grads.extend(block)
            if stop not in checks:
                continue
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
                "unexpected change in frozen Bonito parameters",
            )
            if policy == "location":
                check(
                    all(
                        p.grad is None and torch.equal(v, p)
                        for v, p in zip(original, cls.parameters(), strict=True)
                    ),
                    "unused length status classifier changed",
                )
            rng = (*initial_rng, *rng_state(inputs.device))
            check(
                all(
                    torch.equal(x, y)
                    for x, y in zip(starts.setdefault(stop, rng), rng, strict=True)
                ),
                "unpaired RNG",
            )
            save_control(
                stop,
                folder=out,
                mode=mode,
                plan=dict(streams=schedule, steps=n),
                state=state,
                model=model,
                optimizer=opt,
                context=context,
                work=inputs.work,
                data=inputs.data,
            )
            dest = out / f"validation_{stop:04d}"
            dest.mkdir()
            result = validation(
                inputs, model, datasets, mode, policy, f"{name}_{stop:04d}", dest
            )
            results.append(result)
            if name == "sum_shared":
                baseline[stop] = result[0]
            else:
                pairs.extend(paired(baseline[stop], result[0]))
        save_table(pd.DataFrame(grads), out / "gradients.tsv")
        write_json(
            out / "training.json",
            dict(
                blocks=logs,
                origin=origin,
                global_step=state.global_step + n,
                frozen_verified=True,
                encoder_tensors_updated=len(changed),
                params=ablation,
                sha256={p.name: sha(p) for p in out.glob("*.pt")},
            ),
        )
        del model, opt, cls, before
    publish(folder, results, pairs)
    write_json(
        folder / "checks.json",
        dict(
            matched_rng=True,
            steps=n,
            global_step=(epoch - 1) * inputs.plan["steps"] + n,
            validation_steps=checks,
        ),
    )


def run_gpu(stage, folder, inputs, info):
    """Run one isolated task on the caller's single visible GPU."""
    set_random_seed(inputs.plan["seed"])
    if stage in ("p1", "p2"):
        replay(stage, folder, inputs)
    else:
        train_pair(stage, folder, inputs, info)

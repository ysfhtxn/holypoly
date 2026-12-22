"""Matched single-GPU continuations of C5 and the two P4 shared-status arms."""

from dataclasses import replace

import pandas as pd
import toml
import torch
from analysis_tables import paired, publish
from cohort import check, sha
from control import controlled_updates, restore_control, save_control, streams
from experiment import order
from measures import save_table
from operations import rng_state, validation
from run import write_json

from diagnostics.v5b_d1.train import verify_optimizer
from holypoly.training.engine import CheckpointContext, set_random_seed
from holypoly.training.losses import PolyLossWeights


def first_config(job, mode):
    """Reconstruct the exact archived P4 joint configuration for strict restoration."""
    path, digest, params = job.starts[mode]
    sampling = dict(
        job.cfg["v5b"], schedule_epochs=[1], order_sha256=[job.pilot_orders[0]]
    )
    control = dict(
        status_pooling=mode,
        completed_steps_in_epoch=job.plan["steps"],
        streams=params["streams"],
        diagnostic_only=True,
        run_id=path.parent.parent.name,
        target_epoch=1,
        epoch_complete=True,
    )
    cfg = dict(
        job.cfg, v5b=sampling, status_ablation=params, diagnostic_control=control
    )
    return path, digest, cfg


def restore(job, mode, rate, weights):
    """Restore moments and RNG before changing only the named Poly heads rate."""
    if rate is not None:
        path, digest, cfg = job.c5, job.plan["checkpoint_sha256"], job.cfg
        epoch = 5
    else:
        path, digest, cfg = first_config(job, mode)
        epoch = 1
    check(sha(path) == digest, f"check training origin {path}")
    set_random_seed(job.plan["seed"])
    model, opt, state = restore_control(path, job.meta, cfg, weights, job.device, epoch)
    target = dict(job.cfg)
    if rate is not None:
        heads, encoder = opt.param_groups
        check(
            heads["group_name"] == "poly_heads"
            and encoder["group_name"] == "encoder_tail",
            "unexpected AdamW groups",
        )
        target["head_learning_rate"] = heads["lr"] = rate
    verify_optimizer(model, opt, target, state.global_step)
    origin = dict(
        checkpoint=str(path),
        sha256=digest,
        epoch=epoch,
        global_step=state.global_step,
        head_learning_rate=cfg["head_learning_rate"],
    )
    return model, opt, state, target, origin


def check_steps(stage, n):
    """Include all archived P0 comparison steps and the exact final batch."""
    steps = (256, 512, 1024, 1536, 2048, 2560, 3072) if stage == "p0" else (2048,)
    return [k for k in steps if k < n] + [n]


def train_epoch(
    job,
    info,
    folder,
    stage,
    arm,
    mode,
    model,
    opt,
    state,
    cfg,
    weights,
    origin,
    matched,
    records,
):
    """Keep 64-step monitoring and validate larger snapshots on the paired cohort."""
    epoch = state.epoch + 1
    source = job.sixth if epoch == 6 else job.pilot_streams[epoch]
    selected = dict(source)
    n = job.steps
    selected["length_train"] = source["length_train"][: n * cfg["length_batch_size"]]
    selected["sequence_train"] = source["sequence_train"][:n]
    sets = streams(selected, job.reader)
    checks = check_steps(stage, n)
    plan = dict(job.plan, steps=n, save_steps=checks[:-1], streams=order(selected))
    sampling = dict(
        cfg["v5b"], schedule_epochs=[epoch], order_sha256=[job.index_orders[epoch]]
    )
    details = dict(
        arm=arm,
        pooling=mode,
        epoch=epoch,
        status_policy="shared",
        stage=stage,
        diagnostic_only=True,
        run_id=job.out.name,
        head_learning_rate=cfg["head_learning_rate"],
        encoder_learning_rate=cfg["encoder_learning_rate"],
        validation_steps=checks,
        streams=plan["streams"],
    )
    write_json(folder / "schedule.json", details)
    changes = ()
    if stage == "p0":
        changes = (
            dict(
                group_name="poly_heads",
                global_step=state.global_step,
                previous=origin["head_learning_rate"],
                current=cfg["head_learning_rate"],
            ),
        )
    context = CheckpointContext(
        random_seed=plan["seed"],
        data_order_seed=plan["seed"],
        bonito_commit=info["bonito"],
        git_commit=info["git"],
        model_config=toml.load(job.files["model_config"]),
        manifest_schema_version=plan["manifest_schema"],
        loss_weights=weights,
        joint_config=dict(cfg, v5b=sampling, stability=details),
        learning_rate_changes=changes,
        branch_origin=origin,
    )
    before = {k: v.detach().clone() for k, v in model.basecaller.state_dict().items()}
    tail = {
        k
        for k, p in model.basecaller.named_parameters(remove_duplicate=False)
        if p.requires_grad
    }
    results = []

    def match(step):
        """Pair CPU and CUDA generator states at each common training position."""
        states = rng_state(job.device)
        ref = matched.setdefault((epoch, step), states)
        check(
            all(torch.equal(x, y) for x, y in zip(states, ref, strict=True)),
            f"training RNG mismatch at epoch {epoch} step {step}",
        )

    def snapshot(step):
        """Persist an independent, tagged checkpoint and its raw validation table."""
        match(step)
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
            "frozen Bonito parameters changed",
        )
        save_control(
            step,
            folder=folder,
            mode=mode,
            plan=plan,
            state=state,
            model=model,
            optimizer=opt,
            context=context,
            work=job.work,
            data=job.data,
        )
        tag = f"{arm}_e{epoch}_{step:04d}"
        dest = folder / f"validation_{step:04d}"
        dest.mkdir()
        with torch.random.fork_rng(devices=[job.device]):
            result = validation(job, model, sets, mode, "shared", tag, dest)
        result[1].update(
            epoch=epoch,
            step=step,
            arm=arm,
            head_learning_rate=cfg["head_learning_rate"],
        )
        results.append(result)
        path = dest / "reads.tsv"
        records[tag] = dict(path=str(path.relative_to(job.out)), sha256=sha(path))

    match(0)
    end = controlled_updates(
        model,
        opt,
        sets,
        job.frame,
        mode,
        plan,
        state,
        cfg,
        weights,
        job.device,
        folder,
        snapshot,
    )
    check(end == state.global_step + n, "unexpected optimizer step")
    snapshot(n)
    check([r[1]["step"] for r in results] == checks, "missing validation steps")
    write_json(
        folder / "training.json",
        dict(
            origin=origin,
            global_step=end,
            frozen_verified=True,
            sha256={p.name: sha(p) for p in folder.glob("*.pt")},
        ),
    )
    return results, replace(
        state, epoch=epoch if n == job.plan["steps"] else epoch - 1, global_step=end
    )


def train_stage(job, info, stage, folder):
    """Pair the two learning rates or continue both P4 arms through epochs 2 and 3."""
    weights = PolyLossWeights(**job.plan["loss"])
    if stage == "p0":
        arms = [("lr3e-4", "sum", 3e-4), ("lr1e-4", "sum", 1e-4)]
        epochs = (6,)
        baseline = job.baseline.assign(arm="lr1e-3", epoch=6)
    else:
        arms = [("sum", "sum", None), ("mean", "mean", None)]
        epochs = job.pilot_epochs
        baseline = job.first_stats.query("status_policy == 'shared'").copy()
        baseline["epoch"] = 1
        baseline["arm"] = baseline.pooling
    baseline["step"] = baseline.model.str.rsplit("_", n=1).str[-1].astype(int)
    baseline["head_learning_rate"] = job.cfg["head_learning_rate"]
    matched, records, results, pairs, reference = {}, {}, [], [], {}
    for arm, mode, rate in arms:
        model, opt, state, cfg, origin = restore(job, mode, rate, weights)
        print(stage, arm, "restored", origin)
        for epoch in epochs:
            check(state.epoch == epoch - 1, "incomplete previous epoch")
            dest = folder / f"{arm}_e{epoch}"
            dest.mkdir()
            scores, state = train_epoch(
                job,
                info,
                dest,
                stage,
                arm,
                mode,
                model,
                opt,
                state,
                cfg,
                weights,
                origin,
                matched,
                records,
            )
            for score in scores:
                key = epoch, score[1]["step"]
                if key in reference:
                    pairs.extend(paired(reference[key], score[0]))
                else:
                    reference[key] = score[0]
            results.extend(scores)
        del model, opt
    publish(folder, results, pairs)
    comparison = pd.concat([baseline, pd.DataFrame([r[1] for r in results])])
    save_table(
        comparison.sort_values(["epoch", "step", "arm"]), folder / "comparison.tsv"
    )
    write_json(
        folder / "checks.json",
        dict(
            matched_rng=True,
            steps=job.steps,
            global_step=state.global_step,
            epochs=epochs,
            arms=arms,
        ),
    )
    return records

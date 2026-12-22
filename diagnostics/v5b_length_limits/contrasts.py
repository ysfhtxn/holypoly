"""Fresh matched joint training. P3 removes 150 nt from both training pools."""

from collections import Counter, defaultdict
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from cohort import FILE, NT, check, read_json, sha
from measures import save_table
from mechanism import utc
from mechanism_inputs import NAME
from portable import input_paths
from run import write_json
from scoring import evaluate, hinges, summarize

from holypoly.training.v5b_sampling import fingerprint, schedule

LENGTHS = (0, 20, 40, 60, 80, 100, 150)


def arms(stages):
    """Use the same freshly trained full-length baseline for P2 and P3."""
    names = ["original"]
    if "p2" in stages:
        names.extend(["fixed", "global"])
    if "p3" in stages:
        names.append("holdout100")
    return names


def sources(args, results, work, data, plan):
    """Use original C metadata for the budget and initialization digest only."""
    origin = read_json(Path(plan["checkpoint"]).parent / "training.json")["origin"]
    name = Path(origin["checkpoint"]).parent.name
    check(NAME.fullmatch(name), "invalid C5 parent")
    root = results / "training_evaluation"
    parent = read_json(root / name / "run_summary.json")
    pilot_name = parent["branch_origin"]["parent_run_id"]
    check(NAME.fullmatch(pilot_name), "invalid C pilot")
    pilot = read_json(root / pilot_name / "run_summary.json")
    cfg = parent["joint_config"]
    check(
        parent["checkpoint_sha256"] == origin["sha256"] == plan["origin_sha256"]
        and parent["loss_config"] == plan["loss"]
        and not parent["test_evaluated"]
        and cfg["v5b"]["inputs"] == plan["hashes"]
        and cfg["v5b"]["arm"] == "C"
        and cfg["length_batch_size"] == plan["batch"] == 16
        and cfg["sequence_batch_size"] == 1
        and cfg["v5b"]["draws_per_epoch"] == {"length": 55990, "sequence": 3500}
        and cfg["head_learning_rate"] == 0.001
        and cfg["encoder_learning_rate"] == 1e-5
        and cfg["lambda_basecall"] == plan["lambda_basecall"] == 0.1
        and cfg["random_seed"] == plan["training_seed"]
        and not cfg["location_supervision"]
        and pilot["initialize_from"] is None
        and pilot["joint_config"]["v5b"]["arm"] == "C"
        and pilot["joint_config"]["v5b"]["inputs"] == plan["hashes"],
        "unexpected training source or budget",
    )
    files = input_paths(args, parent, plan, work, data, Path(plan["raw_root"]))
    return parent, pilot["initial_parameters_sha256"], files


def schedule_for(study, cap, budget):
    """Filter before scheduling, then recheck every sampled ID in both streams."""
    allowed = {nt for nt in LENGTHS if nt <= cap}
    eligible = {
        r.read_id
        for r in study.records
        if r.split == "train" and r.nominal_length_nt in allowed
    }
    streams = {}
    for key, source in (("length", study.records), ("sequence", study.sequences)):
        rows = [r for r in source if r.split == "train" and r.read_id in eligible]
        members = [study.members[r.read_id] for r in rows]
        check(
            {m.nt for m in members} == allowed
            and all(m.read_id == r.read_id for r, m in zip(rows, members, strict=True)),
            "missing length group or forbidden training ID",
        )
        streams[key] = rows, members
    schedules = []
    for epoch, steps in enumerate(budget, 1):
        epoch_rows, audit = {}, {}
        for key, (rows, members) in streams.items():
            width = study.batch if key == "length" else 1
            order, stats = schedule(
                members,
                stream=key,
                arm="C",
                draws=study.draws[key],
                batch_size=width,
                seed=study.seed,
                epoch=epoch,
                variable_weight=study.weight,
            )
            selected = [rows[i] for i in order[: steps * width]]
            ids = [r.read_id for r in selected]
            counts = Counter(study.members[uid].nt for uid in ids)
            check(
                (steps - 1) * width < len(ids) <= steps * width
                and set(ids) <= eligible
                and set(counts) <= allowed,
                "holdout leakage or missing training draws",
            )
            epoch_rows[key + "_train"] = selected
            audit[key] = dict(
                pool=len(rows),
                n=len(ids),
                unique=len(set(ids)),
                order=fingerprint(ids),
                counts=dict(counts),
                full_order=stats["read_id_sha256"],
            )
        schedules.append((epoch_rows, audit))
    return schedules


def validation(study, df, smoke):
    """Use the archived validation IDs, including the unseen group, only for scoring."""
    sets = {}
    for key, source in (("length", study.records), ("sequence", study.sequences)):
        groups = defaultdict(list)
        valid = [r for r in source if r.split == "validation"]
        if key == "length":
            check(
                [r.read_id for r in valid] == list(df.index), "validation IDs changed"
            )
        for r in valid:
            groups[study.members[r.read_id].nt].append(r)
        check(set(groups) == set(LENGTHS), "incomplete validation")
        if key == "sequence":
            valid = []
            for nt, group in sorted(groups.items()):
                picks = np.random.default_rng(study.seed + nt).choice(
                    len(group), 1 if smoke else 32, replace=False
                )
                valid.extend(group[i] for i in sorted(picks))
        elif smoke:
            valid = [r for group in groups.values() for r in group[:2]]
        sets[key + "_validation"] = valid
    frame = df.loc[
        [r.read_id for r in sets["length_validation"]],
        [
            NT,
            FILE,
            "label_source",
            "label_status",
            "quality_tier",
            "speed_reliability",
            "s_local",
            "valid_frames",
            "chunk_start_sample",
            "chunk_end_sample",
        ],
    ]
    return sets, frame


def head_for(head, arm):
    """Disable only per-frame modulation for the two constant-Rate controls."""
    check(arm in ("original", "fixed", "global", "holdout100"), "unknown Rate variant")
    return dict(head, rate_beta=0.0) if arm in ("fixed", "global") else dict(head)


def configure_rate(model, arm):
    """Keep the same initial alpha. Only the fixed control freezes it."""
    head = model.length_head
    head.log_alpha.requires_grad_(arm != "fixed")
    check(
        all(
            p.requires_grad == (arm in ("original", "holdout100"))
            for p in head.rate_proj.parameters()
        ),
        "incorrect Rate trainability",
    )


def update(model, optimizer, reader, rows, step, cfg, epoch, weights, device, tag):
    """Consume exactly one schedule, retaining the last partial length batch."""
    import torch
    from torch.utils.data import DataLoader

    from holypoly.training.data import (
        ManifestSplit,
        PolyTrainingDataset,
        collate_poly_training_examples,
    )
    from holypoly.training.joint_engine import train_joint_epoch
    from holypoly.training.losses import PolyAuxiliaryLoss
    from holypoly.training.sequence_data import SequenceDataset

    lengths = DataLoader(
        PolyTrainingDataset(rows["length_train"], reader),
        batch_size=cfg["length_batch_size"],
        generator=torch.Generator().manual_seed(cfg["random_seed"] + epoch),
        collate_fn=partial(
            collate_poly_training_examples, supervise_status=True, require_s_local=True
        ),
    )
    heads = SequenceDataset(rows["sequence_train"], reader, split=ManifestSplit.TRAIN)
    check(len(lengths) == len(heads), "unpaired training batches")
    result, seq = train_joint_epoch(
        model,
        lengths,
        ([x] for x in heads),
        PolyAuxiliaryLoss(weights),
        optimizer,
        lambda_basecall=cfg["lambda_basecall"],
        device=device,
        gradient_clip_norm=cfg["gradient_clip_norm"],
        global_step=step,
        progress_desc=f"{tag} e{epoch}",
    )
    check(
        result.global_step == step + len(heads)
        and result.examples == len(lengths.dataset)
        and seq["sequence_examples"] == len(heads)
        and int(optimizer.state[model.length_head.gate_proj.weight]["step"])
        == result.global_step,
        "incomplete training",
    )
    return result, seq


def train_arm(
    folder,
    tag,
    study,
    initial,
    schedules,
    valid,
    reader,
    frame,
    record,
    parent,
    plan,
    device,
    work,
    data,
):
    """Start at Bonito v5, train the joint heads and last block, then evaluate once."""
    import toml
    import torch

    from holypoly.models.joint_model import JointHolypolyModel, create_joint_optimizer
    from holypoly.models.model import load_bonito_v5_model
    from holypoly.training.data import ManifestSplit, PolyTrainingDataset
    from holypoly.training.engine import (
        CheckpointContext,
        save_checkpoint,
        set_random_seed,
    )
    from holypoly.training.joint_engine import validate_sequences
    from holypoly.training.losses import PolyLossWeights
    from holypoly.training.sequence_data import SequenceDataset

    folder.mkdir()
    started = utc()
    seed = study.seed
    set_random_seed(seed)
    head = head_for(plan["model_config"], tag)
    model = JointHolypolyModel(
        load_bonito_v5_model(study.source.model, device=str(device)),
        unfreeze_last_layers=1,
        **head,
    ).to(device)
    configure_rate(model, tag)
    check(study.initialize(model) == initial, "fresh C initialization mismatch")
    cfg = dict(parent["joint_config"])
    source = cfg.pop("v5b")
    cfg.pop("status_train_counts")
    description = dict(
        variant=tag,
        max_training_nt=100 if tag == "holdout100" else 150,
        diagnostic_only=True,
        alpha_trainable=tag != "fixed",
        draws=[a for _, a in schedules],
        sampling="C",
        variable_weight=source["variable_weight"],
        inputs=source["inputs"],
        head_rates=[cfg["head_learning_rate"]] * min(len(schedules), 5)
        + ([plan["schedule"]["head_learning_rate"]] if len(schedules) == 6 else []),
        validation={
            key: fingerprint([r.read_id for r in rows]) for key, rows in valid.items()
        },
    )
    cfg.update(rate_beta=head["rate_beta"], length_limits=description)
    write_json(folder / "schedule.json", description)
    optimizer = create_joint_optimizer(
        model,
        head_learning_rate=cfg["head_learning_rate"],
        encoder_learning_rate=cfg["encoder_learning_rate"],
        weight_decay=cfg["weight_decay"],
    )
    weights = PolyLossWeights(**plan["loss"])
    frozen = {k: v.detach().clone() for k, v in model.basecaller.state_dict().items()}
    tail = {
        k
        for k, p in model.basecaller.named_parameters(remove_duplicate=False)
        if p.requires_grad
    }
    step = 0
    for epoch, (rows, audit) in enumerate(schedules, 1):
        lr = description["head_rates"][epoch - 1]
        optimizer.param_groups[0]["lr"] = lr
        result, seq = update(
            model, optimizer, reader, rows, step, cfg, epoch, weights, device, tag
        )
        step = result.global_step
        write_json(
            folder / f"epoch_{epoch}.json",
            dict(
                finished=utc(),
                steps=step,
                head_lr=lr,
                losses=result.losses,
                sequence=seq,
                sampling=audit,
                **model.length_head_scalars(),
            ),
        )
        print(utc(), tag, "steps", step, result.losses)
    changed = {
        k
        for k, v in model.basecaller.state_dict().items()
        if not torch.equal(v, frozen[k])
    }
    check(
        changed
        and changed <= tail
        and all(p.grad is None for p in model.parameters() if not p.requires_grad),
        "frozen parameters changed or encoder did not train",
    )
    del frozen
    completed, partial_steps = divmod(step, study.draws["sequence"])
    description["partial_steps"] = partial_steps
    cfg["head_learning_rate"] = description["head_rates"][-1]
    ctx = CheckpointContext(
        random_seed=seed,
        data_order_seed=seed,
        bonito_commit=record["bonito"],
        git_commit=record["git"],
        model_config=toml.load(plan["files"]["model_config"]),
        manifest_schema_version=plan["manifest_schema"],
        loss_weights=weights,
        joint_config=cfg,
        branch_origin=dict(
            initial_parameters_sha256=initial,
            bonito_weights_sha256=plan["hashes"]["bonito_weights"],
            global_step=0,
        ),
    )
    path = folder / "final.pt"
    save_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        epoch=completed,
        global_step=step,
        context=ctx,
        data_root=data,
        work_root=work,
    )
    saved = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    check(
        saved["joint_config"] == cfg
        and saved["global_step"] == step
        and saved["epoch"] == completed
        and saved["optimizer_state_dict"]["state"],
        "saved checkpoint mismatch",
    )
    del saved
    scored = evaluate(
        model,
        PolyTrainingDataset(valid["length_validation"], reader),
        frame,
        plan,
        device,
        folder,
        tag,
    )
    refs = SequenceDataset(
        valid["sequence_validation"], reader, split=ManifestSplit.VALIDATION
    )
    sequence = validate_sequences(model, ([x] for x in refs), device=device)
    check(sequence["sequence_examples"] == len(refs), "incomplete sequence validation")
    write_json(
        folder / "complete.json",
        dict(
            started=started,
            finished=utc(),
            global_step=step,
            frozen_verified=True,
            initial_parameters_sha256=initial,
            sequence=sequence,
            alpha=model.length_head_scalars()["alpha"],
            checkpoint_sha256=sha(path),
        ),
    )
    return scored, sequence["reference_edit_rate"]


def run_training(out, stages, smoke, df, plan, inputs, device, record, work, data):
    """Cache the exact union of sampled reads once and pair all validation reports."""
    from portable import replay_inputs
    from study import collect, load_cache, requests

    parent, initial, files = inputs
    raw = Path(plan["raw_root"])
    cache = out / "cache"
    study = replay_inputs(parent, files, data, raw, cache)
    study.verify_weights()
    valid, frame = validation(study, df, False)
    # Check the archived orders even in a smoke run, before fetching training signals.
    sixth = study._generate("C", 6)
    for key, stream in plan["schedule"]["streams"].items():
        if key.endswith("_train"):
            digest = sixth[key.split("_")[0]]["read_id_sha256"]
        else:
            digest = fingerprint([r.read_id for r in valid[key]])
        check(digest == stream["order"], f"archive schedule mismatch for {key}")
    if smoke:
        valid, frame = validation(study, df, smoke)
    budget = (
        [smoke] if smoke else [study.draws["sequence"]] * 5 + [plan["step_in_epoch"]]
    )
    schedules = {150: schedule_for(study, 150, budget)}
    if "p3" in stages:
        schedules[100] = schedule_for(study, 100, budget)
    if not smoke:
        for key, stats in sixth.items():
            check(
                schedules[150][-1][1][key]["full_order"] == stats["read_id_sha256"],
                f"incorrect {key} training order",
            )
    selected = {"length_train": {}, "sequence_train": {}}
    for epochs in schedules.values():
        for rows, _ in epochs:
            for key, items in rows.items():
                selected[key].update((r.read_id, r) for r in items)
    sets = dict(valid, **{key: list(v.values()) for key, v in selected.items()})
    files = requests(sets, raw)
    print(
        utc(),
        "training with validation",
        sum(map(len, files.values())),
        "unique IDs",
        round(sum(sum(ids.values()) for ids in files.values()) * 4 / 2**30, 3),
        "GiB signal",
    )
    entries = collect(sets, raw, plan["standardisation"], cache)
    write_json(out / "signals.json", dict(entries=entries))
    reader = load_cache(sets, raw, cache, entries)
    folder = out / "training"
    folder.mkdir()
    scores, fits = {}, {}
    for tag in arms(stages):
        print(utc(), "fresh model", tag, "budget", budget)
        cap = 100 if tag == "holdout100" else 150
        rows, edit = train_arm(
            folder / tag,
            tag,
            study,
            initial,
            schedules[cap],
            valid,
            reader,
            frame,
            record,
            parent,
            plan,
            device,
            work,
            data,
        )
        if tag == "original":
            baseline = rows
        scores[tag] = summarize(rows, tag, baseline).assign(reference_edit_rate=edit)
        fits[tag] = hinges(rows, tag)
        print(scores[tag].head(1).to_string(index=False))
        for stage, group in (
            ("p2", ["original", "fixed", "global"]),
            ("p3", ["original", "holdout100"]),
        ):
            if stage in stages and tag == group[-1]:
                path = out / stage
                path.mkdir()
                save_table(
                    pd.concat([scores[k] for k in group]), path / "comparison.tsv"
                )
                save_table(pd.concat([fits[k] for k in group]), path / "slopes.tsv")
                print(stage, "complete", path)

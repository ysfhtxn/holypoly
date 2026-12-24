"""Optional, budget-matched first-epoch probes, independent of all trained weights."""

from collections import Counter

import numpy as np
import pandas as pd
from cohort import NT, check
from contrasts import LENGTHS
from measures import save_table
from paired import TARGETS
from run import write_json

from holypoly.training.v5b_sampling import fingerprint, schedule


def pick(study, exclude, steps):
    """Remove one nominal group from both training pools before sampling."""
    selected, audit = {}, {}
    eligible = {
        r.read_id
        for r in study.records
        if r.split == "train" and r.nominal_length_nt != exclude
    }
    for key, records in (("length", study.records), ("sequence", study.sequences)):
        width = study.batch if key == "length" else 1
        pool = [r for r in records if r.split == "train" and r.read_id in eligible]
        members = [study.members[r.read_id] for r in pool]
        allowed = set(LENGTHS) - {exclude}
        check({m.nt for m in members} == allowed, "incomplete leave-out pool")
        order, stats = schedule(
            members,
            stream=key,
            arm="C",
            draws=width * steps,
            batch_size=width,
            seed=study.seed,
            epoch=1,
            variable_weight=study.weight,
        )
        rows = [pool[j] for j in order]
        counts = Counter(study.members[r.read_id].nt for r in rows)
        check(
            len(rows) == width * steps and set(counts) == allowed,
            "wrong training lengths",
        )
        selected[key + "_train"] = rows
        audit[key] = dict(
            counts=dict(counts), order=stats["read_id_sha256"], pool=len(pool)
        )
    return selected, audit


def fit(study, initial, train, reader, valid, frame, parent, plan, device, folder, tag):
    """Use the existing joint update and scoring paths, discarding the short model."""
    from contrasts import update
    from scoring import evaluate

    from holypoly.models.joint_model import JointHolypolyModel, create_joint_optimizer
    from holypoly.models.model import load_bonito_v5_model
    from holypoly.training.data import PolyTrainingDataset
    from holypoly.training.engine import set_random_seed
    from holypoly.training.losses import PolyLossWeights

    cfg = parent["joint_config"]
    set_random_seed(study.seed)
    model = JointHolypolyModel(
        load_bonito_v5_model(study.source.model, device=str(device)),
        unfreeze_last_layers=1,
        **plan["model_config"],
    ).to(device)
    check(study.initialize(model) == initial, "fresh initialization mismatch")
    optimizer = create_joint_optimizer(
        model,
        head_learning_rate=cfg["head_learning_rate"],
        encoder_learning_rate=cfg["encoder_learning_rate"],
        weight_decay=cfg["weight_decay"],
    )
    result, seq = update(
        model,
        optimizer,
        reader,
        train,
        0,
        cfg,
        1,
        PolyLossWeights(**plan["loss"]),
        device,
        tag,
    )
    write_json(
        folder / "training.json",
        dict(
            steps=result.global_step,
            seed=study.seed,
            initial_sha256=initial,
            losses=result.losses,
            sequence=seq,
            head_lr=cfg["head_learning_rate"],
            encoder_lr=cfg["encoder_learning_rate"],
        ),
    )
    return evaluate(
        model, PolyTrainingDataset(valid, reader), frame, plan, device, folder, tag
    )


def short_runs(out, inputs, plan, data, panel, steps, device):
    """Run a fresh baseline plus four single-length exclusions on one common panel."""
    from portable import replay_inputs
    from scoring import summarize
    from study import collect, load_cache

    raw, parent, initial, files = inputs
    cache = out / "cache"
    study = replay_inputs(parent, files, data, raw, cache)
    study.verify_weights()
    val = {r.read_id: r for r in study.records if r.split == "validation"}
    check(fingerprint(list(val)) == plan["order"], "wrong validation split")
    valid = [val[uid] for uid in panel.index]
    for rec, row in zip(valid, panel.itertuples(), strict=True):
        check(
            rec.nominal_length_nt == rec.true_length_nt == row.nominal_length_nt
            and rec.label_source == row.label_source
            and rec.label_status == row.label_status
            and rec.s_local is not None
            and np.isclose(rec.s_local, row.s_local)
            and rec.pod5_file_id == row.pod5_file_id
            and rec.manifest_version == plan["manifest_schema"]
            and rec.input_length_samples == plan["settings"]["chunk_size_samples"]
            and rec.chunk_start_sample == row.chunk_start_sample
            and rec.chunk_end_sample == row.chunk_end_sample,
            "validation record mismatch",
        )
    schedules = {}
    streams = {"length_train": {}, "sequence_train": {}}
    for exclude in (None, *TARGETS):
        tag = "baseline" if exclude is None else f"without_{exclude}"
        train, audit = pick(study, exclude, steps)
        schedules[tag] = train
        for key, records in train.items():
            streams[key].update((r.read_id, r) for r in records)
            check(set(streams[key]).isdisjoint(val), "train/validation overlap")
        folder = out / tag
        folder.mkdir()
        write_json(folder / "sampling.json", audit)
    sets = {key: list(v.values()) for key, v in streams.items()}
    sets["length_validation"] = valid
    entries = collect(sets, raw, plan["standardisation"], cache)
    write_json(out / "signals.json", dict(entries=entries))
    reader = load_cache(sets, raw, cache, entries)
    summaries = []
    for tag, train in schedules.items():
        print("P2 early training", tag, steps, "steps")
        rows = fit(
            study,
            initial,
            train,
            reader,
            valid,
            panel,
            parent,
            plan,
            device,
            out / tag,
            tag,
        )
        if tag == "baseline":
            baseline = rows
        scores = summarize(rows, tag, baseline)
        summaries.append(scores[scores.stratum == NT])
    table = pd.concat(summaries, ignore_index=True)
    table["held_out"] = table.model.eq("without_" + table.group)
    save_table(table, out / "p2_early.tsv")
    print("P2 early observations only")
    print(
        table[table.held_out | table.model.eq("baseline")][
            [
                "model",
                "group",
                "n",
                "mean_gate_sum",
                "bias_nt",
                "within_10_pct",
                "failures",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )

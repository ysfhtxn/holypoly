"""Observe matched prefixes of the original two learning trajectories."""

import numpy as np
import pandas as pd
from cohort import NT, check, read_json
from contrasts import schedule_for, update
from measures import save_table
from paired import MODELS
from run import write_json

from holypoly.training.v5b_sampling import fingerprint

STEPS = (0, 32, 64, 128, 256, 512, 1024)


def segment(train, start, end, width):
    """Take a consecutive [start,end) slice of paired optimizer steps."""
    rows = {
        key: train[key][start * n : end * n]
        for key, n in (("length_train", width), ("sequence_train", 1))
    }
    check(
        0 <= start < end
        and len(rows["length_train"]) == width * (end - start)
        and len(rows["sequence_train"]) == end - start,
        "incomplete training prefix",
    )
    return rows


def summarize(rows, tag, step):
    """Compare raw and status outputs on a fixed weak-label validation panel."""
    frame = rows.assign(
        mean_gate=rows.gate_sum / rows.valid_frames,
        failures=rows.shared_status.eq("failure"),
        zero_calls=rows.shared_status.eq("zero_nt"),
    )
    result = frame.groupby(NT).agg(
        n=("predicted_nt", "size"),
        gate=("mean_gate", "mean"),
        mean_prediction_nt=("predicted_nt", "mean"),
        rate_correction_nt=("rate_correction_nt", "mean"),
        alpha=("alpha", "first"),
        failures=("failures", "sum"),
        zero_calls=("zero_calls", "sum"),
    )
    return result.reset_index().assign(model=tag, step=step)


def arm(
    tag, study, initial, cfg, train, reader, valid, panel, plan, device, folder, steps
):
    """One initialization and optimizer per arm, with evaluation between updates."""
    from scoring import evaluate

    from holypoly.models.joint_model import JointHolypolyModel, create_joint_optimizer
    from holypoly.models.model import load_bonito_v5_model
    from holypoly.training.data import PolyTrainingDataset
    from holypoly.training.engine import set_random_seed
    from holypoly.training.losses import PolyLossWeights

    set_random_seed(study.seed)
    model = JointHolypolyModel(
        load_bonito_v5_model(study.source.model, device=str(device)),
        unfreeze_last_layers=1,
        **plan["model_config"],
    ).to(device)
    check(study.initialize(model) == initial, "initial parameters differ")
    optimizer = create_joint_optimizer(
        model,
        head_learning_rate=cfg["head_learning_rate"],
        encoder_learning_rate=cfg["encoder_learning_rate"],
        weight_decay=cfg["weight_decay"],
    )
    dataset = PolyTrainingDataset(valid, reader)
    weights = PolyLossWeights(**plan["loss"])
    results = []
    start = 0
    for end in STEPS:
        if end > steps:
            break
        path = folder / f"step_{end:04d}"
        path.mkdir()
        if end:
            selected = segment(train, start, end, study.batch)
            result, seq = update(
                model, optimizer, reader, selected, start, cfg, 1, weights, device, tag
            )
            check(result.global_step == end, "optimizer step drift")
            write_json(
                path / "training.json",
                dict(
                    start=start,
                    end=end,
                    losses=result.losses,
                    sequence=seq,
                    initial_sha256=initial,
                ),
            )
        scores = evaluate(model, dataset, panel, plan, device, path, tag)
        summary = summarize(scores, tag, end)
        results.append(summary)
        print(
            "P2",
            tag,
            end,
            summary.loc[summary[NT] == 150, ["gate", "mean_prediction_nt"]]
            .round(4)
            .to_dict("records"),
        )
        start = end
    return pd.concat(results, ignore_index=True)


def run_trace(src, out, inputs, plan, data, panel, steps, device):
    """Recreate only the requested prefix from the two full epoch-one schedules."""
    from portable import replay_inputs
    from study import collect, load_cache, requests

    raw, parent, initial, files = inputs
    cache = out / "cache"
    study = replay_inputs(parent, files, data, raw, cache)
    study.verify_weights()
    lookup = {r.read_id: r for r in study.records if r.split == "validation"}
    check(fingerprint(list(lookup)) == plan["order"], "validation split changed")
    valid = [lookup[uid] for uid in panel.index]
    for row, rec in zip(panel.itertuples(), valid, strict=True):
        check(
            rec.label_source == row.label_source
            and rec.label_status == row.label_status
            and rec.nominal_length_nt == rec.true_length_nt == row.nominal_length_nt
            and rec.pod5_file_id == row.pod5_file_id
            and rec.chunk_start_sample == row.chunk_start_sample
            and rec.chunk_end_sample == row.chunk_end_sample
            and rec.s_local is not None
            and np.isclose(rec.s_local, row.s_local)
            and rec.manifest_version == plan["manifest_schema"]
            and rec.input_length_samples == plan["settings"]["chunk_size_samples"],
            "validation panel mismatch",
        )
    schedules = {}
    unique = {"length_train": {}, "sequence_train": {}}
    for tag, cap in zip(MODELS, (150, 100), strict=True):
        train, audit = schedule_for(study, cap, [steps])[0]
        expected = read_json(src / "training" / tag / "schedule.json")["draws"][0]
        for key in ("length", "sequence"):
            check(
                audit[key]["full_order"] == expected[key]["full_order"],
                f"{tag} {key} epoch order differs",
            )
            stream = key + "_train"
            unique[stream].update((r.read_id, r) for r in train[stream])
            check(set(unique[stream]).isdisjoint(lookup), "train/validation overlap")
        schedules[tag] = train
        (out / tag).mkdir()
        write_json(out / tag / "sampling.json", audit)
    sets = {key: list(v.values()) for key, v in unique.items()}
    sets["length_validation"] = valid
    requested = requests(sets, raw)
    print(
        "P2 selected",
        sum(len(ids) for ids in requested.values()),
        "unique reads",
        round(sum(sum(ids.values()) for ids in requested.values()) * 4 / 2**20, 2),
        "MiB",
    )
    entries = collect(sets, raw, plan["standardisation"], cache)
    write_json(out / "signals.json", dict(entries=entries))
    reader = load_cache(sets, raw, cache, entries)
    cfg = parent["joint_config"]
    write_json(
        out / "p2_config.json",
        dict(
            initial_sha256=initial,
            seed=study.seed,
            lr_head=cfg["head_learning_rate"],
            lr_encoder=cfg["encoder_learning_rate"],
            weight_decay=cfg["weight_decay"],
            gradient_clip_norm=cfg["gradient_clip_norm"],
            length_batch_size=study.batch,
            sequence_batch_size=1,
            unfreeze_last_layers=1,
            variable_weight=study.weight,
        ),
    )
    scores = [
        arm(
            tag,
            study,
            initial,
            cfg,
            schedules[tag],
            reader,
            valid,
            panel,
            plan,
            device,
            out / tag,
            steps,
        )
        for tag in MODELS
    ]
    result = pd.concat(scores, ignore_index=True)
    save_table(result, out / "p2_summary.tsv")

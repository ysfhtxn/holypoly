"""Dense, matched short trajectories on the previous 512-step signal cache."""

from pathlib import Path

import numpy as np
import pandas as pd
from cohort import NT, check, read_json, table
from contrasts import configure_rate, head_for, schedule_for, update
from measures import save_table
from paired import MODELS
from portable import replay_inputs
from probe import checked
from run import write_json
from scoring import evaluate
from trajectory import segment, summarize

from holypoly.training.v5b_sampling import fingerprint

STEPS = (0, 32, 64, 128, *range(256, 513, 32))


def schedule_and_cache(study, trace, done, entries, panel, plan, raw):
    """Rebuild both streams, including held-out exclusions, before opening the cache."""
    from study import load_cache, requests

    lookup = {r.read_id: r for r in study.records if r.split == "validation"}
    check(fingerprint(list(lookup)) == plan["order"], "validation IDs changed")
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
            "validation metadata changed",
        )
    schedules = {}
    unique = {"length_train": {}, "sequence_train": {}}
    for tag, cap in zip(MODELS, (150, 100), strict=True):
        train, audit = schedule_for(study, cap, [STEPS[-1]])[0]
        old = read_json(checked(trace, tag + "/sampling.json", done))
        for stream in ("length", "sequence"):
            previous = old[stream]
            check(
                all(
                    audit[stream][key] == previous[key]
                    for key in ("order", "full_order", "n", "unique", "pool")
                ),
                f"sampling drift in {tag} {stream}",
            )
            key = stream + "_train"
            unique[key].update((r.read_id, r) for r in train[key])
            check(set(unique[key]).isdisjoint(lookup), "train/validation overlap")
        schedules[tag] = train
    sets = {key: list(rows.values()) for key, rows in unique.items()}
    sets["length_validation"] = valid
    files = requests(sets, raw)
    paths = {p.name: p for p in files}
    check(
        len(paths) == len(files)
        and sorted(paths) == sorted(Path(e["path"]).name for e in entries),
        "ambiguous or missing training cache files",
    )
    relocated = [dict(e, path=str(paths[Path(e["path"]).name])) for e in entries]
    reader = load_cache(sets, raw, trace / "cache", relocated)
    return schedules, valid, reader


def initialize(study, initial, plan, cfg, device, fixed):
    """Verify the same fresh parameters before clamping alpha=1 and beta=0."""
    import torch

    from holypoly.models.joint_model import JointHolypolyModel, create_joint_optimizer
    from holypoly.models.model import load_bonito_v5_model
    from holypoly.training.engine import set_random_seed

    set_random_seed(study.seed)
    key = "fixed" if fixed else "original"
    model = JointHolypolyModel(
        load_bonito_v5_model(study.source.model, device=str(device)),
        unfreeze_last_layers=1,
        **head_for(plan["model_config"], key),
    ).to(device)
    configure_rate(model, key)
    check(study.initialize(model) == initial, "initial parameters differ")
    if fixed:
        with torch.no_grad():
            model.length_head.log_alpha.zero_()
        check(
            not model.length_head.log_alpha.requires_grad
            and model.length_head.integral_config.rate_beta == 0,
            "unit Rate must stay fixed",
        )
    optimizer = create_joint_optimizer(
        model,
        head_learning_rate=cfg["head_learning_rate"],
        encoder_learning_rate=cfg["encoder_learning_rate"],
        weight_decay=cfg["weight_decay"],
    )
    return model, optimizer


def observed(rows, tag, step, prev):
    """Measure transitions over the same reads, retaining shared status failures."""
    summary = summarize(rows, tag, step).set_index(NT)
    delta = rows.predicted_nt - rows[NT]
    valid = rows.shared_status.ne("failure")
    current = rows.gate_sum / rows.valid_frames
    before = current if prev is None else prev.gate_sum / prev.valid_frames
    check(current.index.equals(before.index), "unpaired step scores")
    extra = pd.DataFrame(
        {
            NT: rows[NT],
            "gate_delta": current - before,
            "dropped": (current < before).astype(int),
            "bias_nt": delta.where(valid),
            "abs_diff_nt": delta.abs().where(valid),
            "within10_pct": 100 * (valid & delta.abs().le(10)),
        }
    )
    groups = extra.groupby(NT)
    return (
        summary.join(
            groups[["gate_delta", "bias_nt", "abs_diff_nt", "within10_pct"]].mean()
        )
        .join(groups.dropped.sum())
        .reset_index()
    )


def arm(
    folder,
    tag,
    fixed,
    study,
    initial,
    cfg,
    train,
    reader,
    valid,
    panel,
    plan,
    device,
    steps,
):
    """Use one continuous optimizer. Evaluation does not advance training RNG."""
    import torch

    from holypoly.training.data import PolyTrainingDataset
    from holypoly.training.losses import PolyLossWeights

    model, optimizer = initialize(study, initial, plan, cfg, device, fixed)
    dataset = PolyTrainingDataset(valid, reader)
    weights = PolyLossWeights(**plan["loss"])
    name = ("unit_rate_" if fixed else "") + tag
    start = 0
    prev = None
    summaries = []
    for end in steps:
        path = folder / f"step_{end:04d}"
        path.mkdir(parents=True)
        if end:
            selected = segment(train, start, end, study.batch)
            result, seq = update(
                model, optimizer, reader, selected, start, cfg, 1, weights, device, name
            )
            check(result.global_step == end, "step drift")
            write_json(
                path / "training.json",
                dict(start=start, end=end, losses=result.losses, sequence=seq),
            )
        with torch.random.fork_rng(
            devices=[0] if str(device).startswith("cuda") else []
        ):
            scores = evaluate(model, dataset, panel, plan, device, path, name)
        if fixed:
            check(
                scores.alpha.eq(1).all()
                and np.allclose(scores.rate_correction_nt, 0, atol=1e-6),
                "unit Rate drift",
            )
        summary = observed(scores, tag, end, prev)
        summaries.append(summary)
        print(
            name,
            end,
            summary.loc[
                summary[NT].eq(150), ["gate", "mean_prediction_nt", "zero_calls"]
            ]
            .round(4)
            .to_dict("records"),
        )
        prev = scores
        start = end
    return pd.concat(summaries, ignore_index=True)


def compare(out, tag, steps, trace, done, panel, stages):
    """Report endpoint repeatability and paired unit-Rate changes on common steps."""
    records = []
    for step in steps:
        key = f"{tag}/step_{step:04d}/reads.tsv"
        old = table(checked(trace, key, done)) if key in done["sha256"] else None
        native = table(out / "p0" / key) if "p0" in stages else old
        cases = []
        if "p0" in stages and old is not None:
            cases.append(("p0_replay", native, old))
        if "p5-train" in stages and native is not None:
            cases.append(
                ("p5_unit_minus_native", table(out / "p5_train" / key), native)
            )
        for kind, obs, baseline in cases:
            check(
                all(
                    df.index.equals(panel.index)
                    and df[NT].equals(panel[NT])
                    and df.valid_frames.equals(panel.valid_frames)
                    for df in (obs, baseline)
                ),
                "comparison panel mismatch",
            )
            change = obs.predicted_nt - baseline.predicted_nt
            gate = (obs.gate_sum - baseline.gate_sum) / panel.valid_frames
            ok = obs.shared_status.ne("failure") & baseline.shared_status.ne("failure")
            paired = (
                (obs.predicted_nt - panel[NT]).abs()
                - (baseline.predicted_nt - panel[NT]).abs()
            ).where(ok)
            frame = panel[[NT]].assign(
                model=tag,
                step=step,
                comparison=kind,
                delta_nt=change,
                peak_nt=change.abs(),
                delta_gate=gate,
                peak_gate=gate.abs(),
                paired_delta_abs_nt=paired,
                status_changed=(obs.shared_status != baseline.shared_status).astype(
                    int
                ),
            )
            records.append(frame.reset_index())
    return records


def train(out, training, panel, plan, data, device, stages, smoke):
    """Consume a single immutable cache for both datasets and both Rate settings."""
    trace, done, entries, raw, parent, initial, files = training
    study = replay_inputs(parent, files, data, raw, out / "cache")
    study.verify_weights()
    schedules, valid, reader = schedule_and_cache(
        study, trace, done, entries, panel, plan, raw
    )
    steps = (0, smoke) if smoke else STEPS
    cfg = parent["joint_config"]
    write_json(
        out / "training_config.json",
        dict(
            initial_sha256=initial,
            steps=steps,
            seed=study.seed,
            joint_config=cfg,
            loss=plan["loss"],
            unit_rate=dict(alpha=1, beta=0, trainable=False),
            sampling={
                tag: read_json(checked(trace, tag + "/sampling.json", done))
                for tag in MODELS
            },
            smoke=bool(smoke),
        ),
    )
    for stage in ("p0", "p5-train"):
        if stage not in stages:
            continue
        key = stage.replace("-", "_")
        pieces = [
            arm(
                out / key / tag,
                tag,
                stage == "p5-train",
                study,
                initial,
                cfg,
                schedules[tag],
                reader,
                valid,
                panel,
                plan,
                device,
                steps,
            )
            for tag in MODELS
        ]
        save_table(pd.concat(pieces, ignore_index=True), out / f"{key}_summary.tsv")
    records = [
        frame
        for tag in MODELS
        for frame in compare(out, tag, steps, trace, done, panel, stages)
    ]
    paired = pd.concat(records, ignore_index=True)
    save_table(paired, out / "paired_steps_reads.tsv")
    summary = (
        paired.groupby(["comparison", "model", NT, "step"])
        .agg(
            n=("delta_nt", "size"),
            delta_nt=("delta_nt", "mean"),
            max_abs_delta_nt=("peak_nt", "max"),
            delta_gate=("delta_gate", "mean"),
            max_abs_delta_gate=("peak_gate", "max"),
            status_changed=("status_changed", "sum"),
            paired_n=("paired_delta_abs_nt", "count"),
            paired_delta_abs_nt=("paired_delta_abs_nt", "mean"),
        )
        .reset_index()
    )
    save_table(summary, out / "paired_steps.tsv")
    print(
        summary[summary[NT].eq(150) & summary.step.isin([256, 512])]
        .round(5)
        .to_string(index=False)
    )

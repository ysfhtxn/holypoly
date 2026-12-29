"""Single-GPU training for V5-M, with unchanged reference CRF and Poly losses."""

from dataclasses import asdict

import numpy as np
import pandas as pd
import toml
from cohort import check, sha
from controls import initialize
from d_training import correction, train_median, with_speed
from m_batches import PolyBatches, evaluate, nearest_windows
from m_metrics import compare_gate, publish
from measures import save_table
from mechanism import utc
from portable import replay_inputs
from run import write_json
from tracking import STEPS, cache_reader, streams
from trajectory import segment

from holypoly.models.joint_model import create_joint_optimizer
from holypoly.models.t1_rate import install_t1_rate
from holypoly.training.data import ManifestSplit
from holypoly.training.engine import CheckpointContext, save_checkpoint
from holypoly.training.joint_engine import train_joint_epoch
from holypoly.training.losses import PolyAuxiliaryLoss, PolyLossWeights
from holypoly.training.sequence_data import SequenceDataset


def configure(model, spec, scale, cfg):
    """Attach a zero-initialized T1 projection after checking common weights."""
    install_t1_rate(
        model, spec["mode"], spec["rate_beta"], scale, fixed=spec["fixed_gate"]
    )
    return create_joint_optimizer(
        model,
        head_learning_rate=cfg["head_learning_rate"],
        encoder_learning_rate=cfg["encoder_learning_rate"],
        weight_decay=cfg["weight_decay"],
    )


def update(model, optimizer, batches, heads, start, cfg, weights, device, tag):
    """Use the production three-loss joint update, including all CRF monitors."""
    check(len(batches) == len(heads), "unpaired training batches")
    stats, seq = train_joint_epoch(
        model,
        batches,
        ([x] for x in heads),
        PolyAuxiliaryLoss(weights),
        optimizer,
        lambda_basecall=cfg["lambda_basecall"],
        device=device,
        gradient_clip_norm=cfg["gradient_clip_norm"],
        global_step=start,
        progress_desc=tag,
        prefetch_batches=0,
        monitor_frozen_sequences=True,
    )
    head = model.length_head
    param = head.gate_proj.weight if tag in ("d4", "d10") else head.rate_proj.weight
    check(
        stats.global_step == start + len(heads)
        and stats.examples == len(batches.loader.dataset)
        and seq["sequence_examples"] == len(heads)
        and int(optimizer.state[param]["step"]) == stats.global_step,
        "incomplete paired optimizer updates",
    )
    return stats, seq


def checkpoint(job, tag, model, optimizer, weights, audit, median):
    """Save the actual projection, optimizer, schedule, speed rule and lineage."""
    spec = job.arms[tag]
    info = job.record
    cfg = dict(job.parent["joint_config"])
    cfg.pop("v5b")
    cfg.pop("status_train_counts", None)
    cfg.update(
        rate_beta=spec["rate_beta"],
        unfreeze_last_layers=model.unfreeze_last_layers,
        zero_nt_length_weight=weights.zero_nt_length_weight,
        s_local_source="v5d_reliability",
        v5m=dict(
            tag=tag,
            **spec,
            train_median=median,
            sd_limit=job.limit,
            sampling=audit,
            steps=job.steps,
            diagnostic_only=True,
            source_sha256=job.source_hash,
            windows_sha256=job.plan["windows_sha256"]
            if spec["mode"] == "local_nearest"
            else None,
        ),
    )
    origin = dict(initial_parameters_sha256=job.initial, global_step=0)
    if spec["fixed_gate"]:
        origin.update(
            parent="d4",
            parent_steps=job.steps,
            parent_sha256=sha(job.out / "d4" / "final.pt"),
        )
    context = CheckpointContext(
        random_seed=info["seed"],
        data_order_seed=info["seed"],
        bonito_commit=info["bonito"],
        git_commit=info["git"],
        model_config=toml.load(job.files["model_config"]),
        manifest_schema_version=job.plan["manifest_schema"],
        loss_weights=weights,
        joint_config=cfg,
        branch_origin=origin,
    )
    save_checkpoint(
        job.out / tag / "final.pt",
        model=model,
        optimizer=optimizer,
        epoch=0,
        global_step=job.steps,
        context=context,
        data_root=job.data,
        work_root=job.work,
    )


def run_arm(job, tag, study, reader, stream, timing, device, parent):
    """Run a new AdamW schedule. Only the fixed-Gate intervention inherits D4."""
    spec = job.arms[tag]
    cfg = job.parent["joint_config"]
    folder = job.out / tag
    folder.mkdir()
    if spec["fixed_gate"]:
        check(parent is not None, "missing in-run D4")
        model = parent
        model.zero_grad(set_to_none=True)
    else:
        head = dict(job.plan["model_config"], rate_beta=0.0)
        model, optimizer = initialize(study, job.initial, head, cfg, device)
    if spec["mode"] != "constant":
        optimizer = configure(model, spec, job.limit, cfg)
    weights = PolyLossWeights(
        **dict(job.plan["loss"], zero_nt_length_weight=spec["zero_nt_length_weight"])
    )
    nearest = timing.s_nearest2.to_dict() if timing is not None else None

    def loader(records):
        """Keep validation and training on the same frozen timing definition."""
        return PolyBatches(model, records, reader, job.plan, spec, nearest, device)

    start = 0
    for step in [s for s in STEPS if 0 < s < job.steps] + [job.steps]:
        part = segment(stream["rows"], start, step, study.batch)
        batches = loader(part["length_train"])
        heads = SequenceDataset(
            part["sequence_train"], reader, split=ManifestSplit.TRAIN
        )
        stats, seq = update(
            model, optimizer, batches, heads, start, cfg, weights, device, tag
        )
        check(stats.global_step == step, "optimizer step drift")
        write_json(
            folder / f"step_{step:04d}.json",
            dict(
                start=start,
                end=step,
                finished=utc(),
                losses=stats.losses,
                sequence=seq,
                **model.length_head_scalars(),
            ),
        )
        start = step
    checkpoint(job, tag, model, optimizer, weights, stream["audit"], stream["median"])
    rows, gate = evaluate(
        job, tag, loader(stream["valid"]), stream["corrected"], timing
    )
    write_json(
        folder / "training.json",
        dict(
            finished=utc(),
            spec=spec,
            loss=asdict(weights),
            steps=job.steps,
            sha256=sha(folder / "final.pt"),
            counts=model.parameter_counts(),
        ),
    )
    return rows, gate, model


def inputs(job, study):
    """Validate split safety, speed denominators and the archived 512-step prefix."""
    schedules, audits, sets, _ = streams(
        study, job.full, dict(job.plan, orders=job.orders), job.prefix, job.steps
    )
    valid = sets["length_validation"]
    selected = {s["stream"]: s["cap_nt"] for s in job.arms.values()}
    subset = {
        k: [r for stream in selected for r in schedules[stream][k]]
        for k in ("length_train", "sequence_train")
    }
    subset["length_validation"] = valid
    quality = pd.read_csv(
        job.files["quality"],
        sep="\t",
        dtype={"read_id": str},
        usecols=[
            "read_id",
            "s_local",
            "speed_log_sd",
            "status",
            "start_sample",
            "end_sample",
        ],
        float_precision="round_trip",
    ).set_index("read_id")
    check(quality.index.is_unique, "duplicate speed evidence")
    timing = None
    if hasattr(job, "windows"):
        timing = nearest_windows(job, subset["length_train"] + valid, quality)
        timing["split"] = np.where(
            timing.index.isin(job.full.index), "validation", "train"
        )
        save_table(timing.reset_index(), job.out / "timing.tsv")
        print(
            "Nearest speed fallback", int(timing.head_fallback.sum()), "/", len(timing)
        )
    prepared = {}
    for stream, cap in selected.items():
        med = train_median(study.records, cap)
        check(
            cap != 150 or np.isclose(med, job.plan["train_median"]),
            "archived training median drift",
        )
        draws = schedules[stream]
        train = draws["length_train"]
        adjusted = correction(quality, train + valid, med, job.limit)
        mapping = adjusted.to_dict()
        prepared[stream] = dict(
            rows=dict(draws, length_train=with_speed(train, mapping)),
            valid=with_speed(valid, mapping),
            median=med,
            corrected=adjusted,
            audit=audits[stream],
        )
    write_json(
        job.out / "training_config.json",
        dict(
            seed=study.seed,
            initial_sha256=job.initial,
            base_joint_config=job.parent["joint_config"],
            sampling={k: v["audit"] for k, v in prepared.items()},
            steps=job.steps,
            reference_medians={k: v["median"] for k, v in prepared.items()},
            sd_limit=job.limit,
            arms=job.arms,
            losses={
                k: dict(
                    job.plan["loss"], zero_nt_length_weight=s["zero_nt_length_weight"]
                )
                for k, s in job.arms.items()
            },
        ),
    )
    save_table(pd.concat(job.calls.values()).reset_index(), job.out / "early_calls.tsv")
    reader = cache_reader(subset, job.raw, job.src, job.entries)
    return reader, prepared, timing


def train(job, device):
    """Load cached signals once. Retain D4 only until the frozen-Gate comparison."""
    study = replay_inputs(job.parent, job.files, job.data, job.raw, job.out / "cache")
    study.verify_weights()
    reader, prepared, timing = inputs(job, study)
    scores = {}
    parent = reference_gate = None
    for tag, spec in job.arms.items():
        print(utc(), "start", tag, spec)
        rows, gate, model = run_arm(
            job, tag, study, reader, prepared[spec["stream"]], timing, device, parent
        )
        if tag == "d4" and "fixed_gate" in job.arms:
            parent, reference_gate = model, gate
        if spec["fixed_gate"]:
            rows = compare_gate(scores["d4"], rows, reference_gate, gate)
            parent = reference_gate = None
        scores[tag] = rows
        folder = job.out / tag
        save_table(rows.reset_index(), folder / "reads.tsv")
        write_json(
            folder / "complete.json",
            dict(
                status="complete",
                finished=utc(),
                sha256={p.name: sha(p) for p in folder.iterdir() if p.is_file()},
            ),
        )
        print(utc(), "finished", tag, "alpha", rows.alpha.iloc[0])
        del model, gate
    publish(job, scores)

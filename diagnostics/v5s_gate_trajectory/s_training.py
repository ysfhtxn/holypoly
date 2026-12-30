"""V5-S. Continue R controls and train new Pair + Nearest arms on matched draws."""

import json
import random
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pandas as pd
import toml
import torch
from cohort import NT, check, sha
from controls import initialize, sampling
from m_batches import evaluate
from m_training import configure, inputs, update
from measures import save_table
from mechanism import utc
from n_metrics import check_sampling
from portable import replay_inputs
from probe import checked
from r_metrics import phase
from r_training import GateBatches
from run import write_json
from s_metrics import PREFIX, publish
from tracking import STEPS
from trajectory import segment

from holypoly.models.paired_gate import install_gate
from holypoly.training.data import ManifestSplit
from holypoly.training.engine import CheckpointContext, load_checkpoint, save_checkpoint
from holypoly.training.losses import PolyLossWeights
from holypoly.training.sequence_data import SequenceDataset


def joint_config(job, tag, audit, median, *, previous):
    """Rebuild the exact R checkpoint config or describe this S endpoint."""
    spec = job.arms[tag]
    cfg = dict(job.parent["joint_config"])
    cfg.pop("v5b")
    cfg.pop("status_train_counts", None)
    cfg.update(
        rate_beta=spec["rate_beta"],
        zero_nt_length_weight=spec["zero_nt_length_weight"],
        s_local_source="v5d_reliability",
    )
    cfg["v5r" if previous else "v5s"] = dict(
        tag=tag,
        **spec,
        train_median=median,
        sd_limit=job.limit,
        sampling=audit,
        steps=PREFIX if previous else job.budgets[tag]["end"],
        diagnostic_only=True,
        source_sha256=job.meta["source_sha256"] if previous else job.source_hash,
        windows_sha256=job.plan["windows_sha256"]
        if spec["mode"] == "local_nearest"
        else None,
    )
    return cfg


def restore(job, tag, model, optimizer, device, weights, audit, median):
    """Verify the file before deserialization and restore all training states."""
    file = checked(job.source, f"{tag}/final.pt", job.receipt)
    state = load_checkpoint(
        file,
        model=model,
        optimizer=optimizer,
        device=device,
        data_order_seed=job.plan["training_seed"],
        loss_weights=weights,
        joint_config=joint_config(job, tag, audit, median, previous=True),
    )
    head = model.length_head
    check(
        state.global_step == PREFIX
        and state.epoch == 0
        and state.random_seed == job.plan["training_seed"]
        and all(
            int(optimizer.state[param]["step"]) == PREFIX
            for param in (head.gate_proj.weight, head.log_alpha)
        ),
        f"invalid V5-R optimizer or RNG origin for {tag}",
    )


def verify_replay(tag, rows, old):
    """Reject a changed validation panel, clock, status, or prediction at step 512."""
    check(
        rows.index.equals(old.index)
        and rows[NT].equals(old[NT])
        and np.array_equal(rows.s_used, old.s_used)
        and rows.valid_frames.equals(old.valid_frames),
        "resume grid changed",
    )
    result = dict(
        model=tag,
        n=len(rows),
        max_delta_nt=float((rows.predicted_nt - old.predicted_nt).abs().max()),
        max_delta_gate=float((rows.gate_coverage - old.gate_coverage).abs().max()),
        status_changed=int(rows.shared_status.ne(old.shared_status).sum()),
        max_delta_alpha=float((rows.alpha - old.alpha).abs().max()),
    )
    check(
        result["max_delta_nt"] <= 0.01
        and result["max_delta_gate"] <= 1e-4
        and result["max_delta_alpha"] <= 1e-7
        and result["status_changed"] == 0,
        f"V5-R resume replay mismatch {result}",
    )
    return result


def checkpoint(job, tag, model, optimizer, weights, audit, median):
    """Save one independent partial-epoch checkpoint with the actual consumed draws."""
    start = job.budgets[tag]["start"]
    origin = dict(initial_parameters_sha256=job.initial, global_step=start)
    if start:
        origin.update(
            parent=tag, parent_sha256=job.receipt["sha256"][f"{tag}/final.pt"]
        )
    context = CheckpointContext(
        random_seed=job.record["seed"],
        data_order_seed=job.record["seed"],
        bonito_commit=job.record["bonito"],
        git_commit=job.record["git"],
        model_config=toml.load(job.files["model_config"]),
        manifest_schema_version=job.plan["manifest_schema"],
        loss_weights=weights,
        joint_config=joint_config(job, tag, audit, median, previous=False),
        branch_origin=origin,
    )
    save_checkpoint(
        job.out / tag / "final.pt",
        model=model,
        optimizer=optimizer,
        epoch=0,
        global_step=job.budgets[tag]["end"],
        context=context,
        data_root=job.data,
        work_root=job.work,
    )


def observe(job, tag, step, model, loader, stream, timing, device):
    """Use the same native batches for every panel and protect the training RNG."""
    frame = job.full if step == job.budgets[tag]["end"] else job.panel
    cap = job.arms[tag]["cap_nt"]
    view = SimpleNamespace(
        **dict(
            vars(job),
            steps=step,
            full=frame,
            calls={cap: job.calls[cap].loc[frame.index]},
        )
    )
    ids = set(frame.index)
    records = [r for r in stream["valid"] if r.read_id in ids]
    was_training = model.training
    py_state, np_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            rows, gate = evaluate(
                view, tag, loader(records), stream["corrected"], timing
            )
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        model.train(was_training)
    data = phase(rows, gate, job.plan, job.arms[tag])
    folder = job.out / tag
    np.savez_compressed(
        folder / f"gate_{step:04d}.npz",
        read_ids=np.asarray(rows.index, dtype=str),
        offsets=np.r_[0, np.cumsum(rows.valid_frames.to_numpy(np.int64))],
        gate=gate,
    )
    save_table(data.reset_index(), folder / f"reads_{step:04d}.tsv")
    long = data[data[NT].eq(150)]
    print(
        utc(),
        tag,
        step,
        "150nt",
        len(long),
        "hits10",
        int(long.combined_nt.sub(150).abs().le(10).sum()),
        "frequent_flips",
        int(long.frequent_flips.sum()),
        "gate",
        round(long.gate_coverage.mean(), 4),
    )
    return data


def run_arm(job, tag, study, reader, stream, timing, device):
    """Continue only after confirming both the 512-step schedule and replay."""
    folder = job.out / tag
    folder.mkdir()
    spec, budget = job.arms[tag], job.budgets[tag]
    start, end = budget["start"], budget["end"]
    cfg = job.parent["joint_config"]
    weights = PolyLossWeights(
        **dict(job.plan["loss"], zero_nt_length_weight=spec["zero_nt_length_weight"])
    )
    model, optimizer = initialize(
        study, job.initial, dict(job.plan["model_config"], rate_beta=0.0), cfg, device
    )
    install_gate(model, spec["gate_mode"])
    if spec["mode"] != "constant":
        optimizer = configure(model, spec, job.limit, cfg)
    near = timing.s_nearest2.to_dict() if timing is not None else None

    def loader(records):
        """Keep Rate timing aligned by read ID for both training and validation."""
        return GateBatches(model, records, reader, job.plan, spec, near, device)

    def audit(count):
        """Inspect both stream prefixes, including the draws consumed before resume."""
        rows = segment(stream["rows"], 0, count, study.batch)
        result = sampling(study, rows, spec["cap_nt"])
        check_sampling(result, spec["cap_nt"], count, study.batch)
        return result

    history = {}
    replay = None
    if start:
        prefix = audit(start)
        check(
            json.loads(json.dumps(prefix)) == job.prefix[spec["stream"]],
            "V5-R prefix order mismatch",
        )
        restore(job, tag, model, optimizer, device, weights, prefix, stream["median"])
    if start in budget["observations"]:
        history[start] = observe(job, tag, start, model, loader, stream, timing, device)
    if start:
        replay = verify_replay(tag, history[start], job.refs[tag])
        write_json(folder / "resume_check.json", replay)
    monitor = tag if spec["mode"] != "constant" else spec["base"]
    for step in [s for s in STEPS if start < s < end] + [end]:
        part = segment(stream["rows"], start, step, study.batch)
        heads = SequenceDataset(
            part["sequence_train"], reader, split=ManifestSplit.TRAIN
        )
        stats, seq = update(
            model,
            optimizer,
            loader(part["length_train"]),
            heads,
            start,
            cfg,
            weights,
            device,
            monitor,
        )
        check(
            stats.global_step
            == step
            == int(optimizer.state[model.length_head.gate_proj.weight]["step"]),
            "Gate optimizer drift",
        )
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
        if step in budget["observations"]:
            history[step] = observe(
                job, tag, step, model, loader, stream, timing, device
            )
        start = step
    check(list(history) == budget["observations"], "incomplete Gate trajectory")
    actual = audit(end)
    checkpoint(job, tag, model, optimizer, weights, actual, stream["median"])
    write_json(
        folder / "training.json",
        dict(
            budget=budget,
            steps=end,
            sampling=actual,
            spec=spec,
            loss=asdict(weights),
            counts=model.parameter_counts(),
            finished=utc(),
            sha256=sha(folder / "final.pt"),
        ),
    )
    write_json(
        folder / "complete.json",
        dict(
            status="complete",
            finished=utc(),
            sha256={p.name: sha(p) for p in folder.iterdir() if p.is_file()},
        ),
    )
    return history, replay


def train(job, device):
    """Share verified signal and timing caches across the unique requested arms."""
    study = replay_inputs(job.parent, job.files, job.data, job.raw, job.out / "cache")
    study.verify_weights()
    reader, prepared, timing = inputs(job, study)
    for name, stream in prepared.items():
        if job.steps == 2048:
            check(
                json.loads(json.dumps(stream["audit"])) == job.expected[name],
                f"V5-D draw order changed for {name}",
            )
    history, checks = {}, []
    for tag, spec in job.arms.items():
        print(utc(), "starting", tag, job.budgets[tag])
        history[tag], replay = run_arm(
            job, tag, study, reader, prepared[spec["stream"]], timing, device
        )
        if replay is not None:
            checks.append(replay)
    check(len(checks) == len(job.refs), "missing resume checks")
    save_table(pd.DataFrame(checks), job.out / "resume_check.tsv")
    publish(job, history)

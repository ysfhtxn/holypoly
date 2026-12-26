"""Fresh matched P5 trajectories with direct duration probes and drift reports."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from archives import read_long
from cohort import NT, check, read_json
from contrasts import sources, update
from controls import ARMS, initialize
from curves import summarize
from followup import probe_paths
from insertions import DOSES, METRICS, comparison, edit, observe, with_margins
from isolate import EXTRA
from main import parent
from measures import save_table
from mechanism import utc
from paired import MODELS
from portable import replay_inputs
from probe import checked
from run import write_json
from tracking import STEPS, cache_reader, save_final, streams
from trajectory import segment


def training_inputs(job, args, paths, results, limit, receipt):
    """Read verified metadata, stat training inputs and bind both archived schedules."""
    local = probe_paths(job.plan, paths, job.work)
    job.raw = Path(local["raw_root"])
    check(not job.out.is_relative_to(job.raw), "output under raw root")
    job.parent, job.initial, job.files = sources(
        args, results, job.work, job.data, local
    )
    prior, done = parent(
        results, "v5c_mechanism", job.old["source"], job.old["source_sha256"]
    )
    baseline = read_json(checked(prior, "training_config.json", done))
    current = read_json(checked(job.source, "training_config.json", job.receipt))
    check(
        current["initial"] == baseline["initial_sha256"] == job.initial
        and current["joint_config"]
        == baseline["joint_config"]
        == job.parent["joint_config"]
        and current["loss"] == baseline["loss"] == job.plan["loss"]
        and current["seed"] == baseline["seed"] == job.plan["training_seed"]
        and baseline["steps"] == 512
        and tuple(job.old["observations"]) == STEPS,
        "training origin or optimizer mismatch",
    )
    job.prefix = baseline["sampling"]
    job.expected = current["sampling"]
    job.orders = {}
    for name in MODELS:
        schedule = read_json(checked(limit, f"training/{name}/schedule.json", receipt))
        job.orders[name] = {
            k + "_train": schedule["draws"][0][k]["full_order"]
            for k in ("length", "sequence")
        }
    archive = read_long(checked(job.source, "p1_reads.tsv", job.receipt))
    archive = archive[
        archive.model.isin(job.tags) & archive.read_id.isin(job.panel.index)
    ]
    check(
        len(archive) == len(job.tags) * len(STEPS) * len(job.panel)
        and not archive.duplicated(["model", "step", "read_id"]).any()
        and set(archive.step) == set(STEPS),
        "incomplete prior prediction trajectory",
    )
    job.history = archive.set_index(["model", "step", "read_id"]).sort_index()
    job.observations = (0, 2) if args.smoke else STEPS
    job.controls = ("tuned", "frozen") if args.frozen_control else ("tuned",)
    print(
        "P5 fresh training",
        job.tags,
        job.controls,
        job.observations[-1],
        "steps each",
        len(job.observations),
        "observations, input MiB",
        round(sum(f.stat().st_size for f in job.files.values()) / 2**20, 1),
    )


def freeze_encoder(model, cfg):
    """Keep both heads trainable. The original CRF term is now monitoring only."""
    from holypoly.models.joint_model import create_joint_optimizer

    model.basecaller.requires_grad_(False)
    model.unfreeze_last_layers = 0
    return create_joint_optimizer(
        model,
        head_learning_rate=cfg["head_learning_rate"],
        encoder_learning_rate=cfg["encoder_learning_rate"],
        weight_decay=cfg["weight_decay"],
    )


def sample_curve(job, model, raw, tag, mode, step, device):
    """Measure both doses at the current step, preserving the training RNG."""
    import torch

    batch = job.plan["batch"]
    results = []
    with (
        torch.random.fork_rng(devices=[0] if str(device).startswith("cuda") else []),
        torch.no_grad(),
    ):
        model.eval()
        for i in range(0, len(raw), batch):
            s = slice(i, i + batch)
            rows = job.panel.iloc[s]
            spec = job.positions.iloc[s]
            speed = torch.tensor(
                rows.s_local.to_numpy(), device=device, dtype=torch.float32
            )
            base = observe(model, raw[s], spec.original_samples.to_numpy(), speed)
            for dose in DOSES:
                y, n, cuts = edit(raw[s], spec, dose)
                new = observe(model, y, n, speed)
                results.append(comparison(rows, base, new, cuts, dose))
                del new
            del base
    df = with_margins(pd.concat(results, ignore_index=True), ["read_id"])
    df = df.assign(
        model=tag, encoder=mode, step=step, alpha=model.length_head_scalars()["alpha"]
    )
    df["native_abs_drift_nt"] = np.nan
    df["extended_abs_drift_nt"] = np.nan
    if step in STEPS:
        ref = job.history.loc[(tag, step)].loc[df.read_id]
        df["native_abs_drift_nt"] = abs(
            df.native_nt.to_numpy() - ref.predicted_nt.to_numpy()
        )
    if step == STEPS[-1]:
        vals = job.reference.loc[tag].reindex(
            pd.MultiIndex.from_frame(df[["copies", "read_id"]])
        )
        df["extended_abs_drift_nt"] = abs(
            df.predicted_nt.to_numpy() - vals.predicted_nt.to_numpy()
        )
    return df


def trace_arm(job, study, reader, schedule, audit, tag, mode, raw, device):
    """Maintain one optimizer across all doses and save the true endpoint state."""
    from holypoly.training.losses import PolyLossWeights

    cfg = job.parent["joint_config"]
    head = dict(job.plan["model_config"], rate_beta=ARMS[tag]["rate_beta"])
    model, optimizer = initialize(study, job.initial, head, cfg, device)
    if mode == "frozen":
        optimizer = freeze_encoder(model, cfg)
    weights = PolyLossWeights(**job.plan["loss"])
    folder = job.out / f"{tag}_{mode}"
    folder.mkdir()
    start = 0
    parts = []
    for step in job.observations:
        if step:
            training = segment(schedule, start, step, study.batch)
            stats, seq = update(
                model, optimizer, reader, training, start, cfg, 1, weights, device, tag
            )
            check(stats.global_step == step, "incorrect trajectory length")
            write_json(
                folder / f"step_{step:04d}.json",
                dict(
                    start=start,
                    end=step,
                    losses=stats.losses,
                    sequence=seq,
                    finished=utc(),
                ),
            )
        frame = sample_curve(job, model, raw, tag, mode, step, device)
        save_table(frame, folder / f"step_{step:04d}.tsv")
        parts.append(frame)
        print(
            utc(),
            tag,
            mode,
            step,
            "4 to 8 response",
            frame.loc[frame.copies.eq(8), "marginal_response"].mean(),
            flush=True,
        )
        start = step
    context = SimpleNamespace(**vars(job))
    context.parent = dict(
        job.parent,
        joint_config=dict(cfg, unfreeze_last_layers=model.unfreeze_last_layers),
    )
    save_final(folder, model, optimizer, context, tag, start, weights, audit)
    return pd.concat(parts, ignore_index=True)


def paired_control(df):
    """Compare frozen minus tuned on the same reads for the 4→8 increment."""
    keys = ["model", "step", NT, "read_id"]
    metrics = ["marginal_response", "step_delta_nt", "prefix_delta_nt", "inserted_nt"]
    high = df[df.copies.eq(DOSES[-1])]
    tuned, frozen = (
        high[high.encoder.eq(mode)].set_index(keys)[metrics].sort_index()
        for mode in ("tuned", "frozen")
    )
    check(
        tuned.index.is_unique and tuned.index.equals(frozen.index) and not tuned.empty,
        "unmatched encoder controls",
    )
    gap = (frozen - tuned).add_prefix("delta_")
    gap["higher_response"] = gap.delta_marginal_response.gt(0)
    gap["tuned_response"] = tuned.marginal_response
    gap["frozen_response"] = frozen.marginal_response
    return summarize(gap.reset_index(), keys[:-1], list(gap))


def train_curves(job, raw, device):
    """Verify all orders before any updates. Never choose a checkpoint by validation."""
    study = replay_inputs(job.parent, job.files, job.data, job.raw, job.out / "cache")
    study.verify_weights()
    schedules, audits, sets, _ = streams(
        study,
        job.panel,
        dict(job.plan, orders=job.orders),
        job.prefix,
        job.observations[-1],
    )
    check(
        job.smoke or json.loads(json.dumps(audits)) == job.expected,
        "2048-step sampling mismatch",
    )
    write_json(
        job.out / "training_config.json",
        dict(
            initial=job.initial,
            seed=study.seed,
            sampling=audits,
            loss=job.plan["loss"],
            joint_config=job.parent["joint_config"],
            unfreeze_last_layers={k: int(k == "tuned") for k in job.controls},
            observations=job.observations,
        ),
    )
    reader = cache_reader(sets, job.raw, job.src, job.entries)
    parts = []
    for tag in job.tags:
        key = ARMS[tag]["stream"]
        for mode in job.controls:
            parts.append(
                trace_arm(
                    job,
                    study,
                    reader,
                    schedules[key],
                    audits[key],
                    tag,
                    mode,
                    raw,
                    device,
                )
            )
    df = pd.concat(parts, ignore_index=True)
    keys = ["model", "encoder", "step", "copies"]
    check(
        not df.duplicated([*keys, "read_id"]).any()
        and len(df)
        == len(job.panel)
        * len(job.tags)
        * len(job.controls)
        * len(job.observations)
        * 2,
        "incomplete P5",
    )
    fields = METRICS + EXTRA + ["alpha", "native_abs_drift_nt", "extended_abs_drift_nt"]
    save_table(df, job.out / "p5_reads.tsv")
    save_table(summarize(df, keys, fields), job.out / "p5_summary.tsv")
    save_table(summarize(df, [*keys, NT], fields), job.out / "p5_by_length.tsv")
    if "frozen" in job.controls:
        save_table(paired_control(df), job.out / "p5_paired.tsv")

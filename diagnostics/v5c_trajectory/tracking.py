"""Matched 2048-step trajectories. Validation never changes the optimizer or RNG."""

from pathlib import Path

import numpy as np
import pandas as pd
from cohort import NT, check, sha
from contrasts import schedule_for, update
from controls import ARMS, compare, initialize, sampling
from curves import frame_ms, summarize
from measures import save_table
from mechanism import utc
from paired import MODELS
from portable import replay_inputs
from run import write_json
from scoring import evaluate
from scoring import summarize as metrics
from trajectory import segment

from holypoly.training.v5b_sampling import fingerprint

TAGS = ("c0", "c2", "c3", "c5")
STEPS = (
    0,
    64,
    128,
    192,
    256,
    320,
    384,
    448,
    512,
    640,
    768,
    896,
    1024,
    1280,
    1536,
    1792,
    2048,
)


def cache_reader(sets, raw, source, entries):
    """Expose only requested standardized float32 signals from the larger archive."""
    import torch
    from study import requests

    pending = requests(sets, raw)
    lookup = {p.name: p for p in pending}
    check(len(lookup) == len(pending), "ambiguous POD5 filenames")
    result = {}
    for entry in entries:
        path = lookup.get(Path(entry["path"]).name)
        if path is None:
            continue
        check(path in pending, "duplicate cache file")
        expected = pending.pop(path)
        archive = source / "cache" / entry["name"]
        check(
            archive.resolve() == archive
            and archive.parent == source / "cache"
            and sha(archive) == entry["sha256"],
            "signal cache changed",
        )
        with np.load(archive, allow_pickle=False) as saved:
            ids = pd.Index(saved["read_ids"])
            offsets = saved["offsets"]
            values = saved["signal"]
            check(
                ids.is_unique
                and len(ids) == entry["count"]
                and offsets.shape == (len(ids) + 1,)
                and offsets[0] == 0
                and (np.diff(offsets) > 0).all()
                and values.shape == (offsets[-1],)
                and values.dtype == np.float32,
                "invalid signal archive",
            )
            indices = ids.get_indexer(list(expected))
            check((indices >= 0).all(), "required read absent from archived cache")
            for i in np.sort(indices):
                uid = ids[i]
                x = values[offsets[i] : offsets[i + 1]]
                check(
                    len(x) == expected[uid] and np.isfinite(x).all(), "changed signal"
                )
                result[path, uid] = torch.from_numpy(x.copy())
            del values
    check(not pending, "missing signal cache")
    print("Loaded", len(result), "selected cached signals")
    return lambda path, uid: result[path, uid]


def streams(study, full, original, orders, steps):
    """Validate both training streams and the 512-step prefix."""
    lookup = {r.read_id: r for r in study.records if r.split == "validation"}
    check(fingerprint(list(lookup)) == original["order"], "validation order changed")
    valid = [lookup[uid] for uid in full.index]
    for rec, row in zip(valid, full.itertuples(), strict=True):
        check(
            rec.nominal_length_nt == rec.true_length_nt == row.nominal_length_nt
            and rec.label_source == row.label_source
            and rec.label_status == row.label_status
            and rec.pod5_file_id == row.pod5_file_id
            and rec.chunk_start_sample == row.chunk_start_sample
            and rec.chunk_end_sample == row.chunk_end_sample
            and rec.manifest_version == original["manifest_schema"]
            and rec.input_length_samples == original["settings"]["chunk_size_samples"]
            and np.isclose(rec.s_local, row.s_local),
            "validation metadata changed",
        )
    schedules, audits = {}, {}
    unique = {"length_train": {}, "sequence_train": {}}
    for stream, cap in zip(MODELS, (150, 100), strict=True):
        rows, audit = schedule_for(study, cap, [max(512, steps)])[0]
        prefix = sampling(study, segment(rows, 0, 512, study.batch), cap)
        for key in unique:
            previous = orders[stream][key]
            current = prefix[key]
            check(
                current["order"] == previous["order"]
                and current["n"] == previous["n"]
                and current["unique"] == previous["unique"]
                and {str(k): v for k, v in current["counts"].items()}
                == previous["counts"],
                f"512-step order drift: {stream} {key}",
            )
        chosen = segment(rows, 0, steps, study.batch)
        schedules[stream] = chosen
        audits[stream] = sampling(study, chosen, cap)
        for key, items in chosen.items():
            unique[key].update((r.read_id, r) for r in items)
            check(set(unique[key]).isdisjoint(lookup), "validation leakage")
            check(
                audit[key.split("_")[0]]["full_order"]
                == original["orders"][stream][key],
                "epoch schedule changed",
            )
    sets = {k: list(v.values()) for k, v in unique.items()}
    return schedules, audits, dict(sets, length_validation=valid), lookup


def annotate(df, plan, step):
    """Record Gate fraction and Gate-weighted mean Rate in the native valid mask."""
    head = plan["model_config"]
    factor = head["poly_stride"] / df.s_local.clip(*head["s_local_clamp"])
    gate = df.gate_sum / df.valid_frames
    rate = df.predicted_nt / (factor * df.gate_sum.where(df.gate_sum > 0))
    check(
        gate.between(0, 1.000001).all()
        and df.alpha.gt(0).all()
        and ((rate / df.alpha - 1).abs().dropna() <= head["rate_beta"] + 1e-5).all(),
        "invalid Gate or Rate",
    )
    if head["rate_beta"] == 0:
        check(np.allclose(df.rate_correction_nt, 0, atol=1e-6), "unexpected local Rate")
    delta = (df.predicted_nt - df[NT]).abs().mask(df.shared_status.eq("failure"))
    return df.assign(
        step=step,
        gate=gate,
        all_open=gate.ge(0.999),
        effective_ms=df.gate_sum * frame_ms(plan),
        mean_rate=rate,
        rate_relative=rate / df.alpha - 1,
        abs_nt=delta,
        within10_pct=delta.le(10) * 100,
        zero=df.shared_status.eq("zero_nt"),
        failure=df.shared_status.eq("failure"),
        status_ok=df.shared_status.eq(df.label_status),
        joint_hit10_pct=(delta.le(10) & df.shared_status.eq(df.label_status)) * 100,
    )


def history(data):
    """Track Rate, Gate and status by validation stratum."""
    fields = [
        "gate",
        "all_open",
        "effective_ms",
        "alpha",
        "mean_rate",
        "rate_relative",
        "rate_correction_nt",
        "predicted_nt",
        "abs_nt",
        "within10_pct",
        "joint_hit10_pct",
        "zero",
        "failure",
        "status_ok",
    ]
    return summarize(data, ["model", "step", NT], fields)


def drift(df, prior, step):
    """Quantify numerical training divergence without pretending this is a resume."""
    old = prior[prior.step.eq(step)].set_index("read_id")
    check(df.index.equals(old.index) and df[NT].equals(old[NT]), "changed 512 panel")
    gap = (df.predicted_nt - old.predicted_nt).abs()
    return dict(
        model=df.model.iloc[0],
        step=step,
        n=len(df),
        max_abs_nt=gap.max(),
        mean_abs_nt=gap.mean(),
        above_001_nt=gap.gt(0.01).sum(),
        max_abs_gate=(df.gate - old.gate).abs().max(),
        status_changed=df.shared_status.ne(old.shared_status).sum(),
    )


def save_final(folder, model, optimizer, context, tag, steps, weights, audit):
    """Archive a partial first epoch with its actual draws."""
    import toml

    from holypoly.training.engine import CheckpointContext, save_checkpoint

    info = context.record
    params = dict(context.parent["joint_config"])
    params.pop("v5b")
    params.pop("status_train_counts", None)
    params.update(
        rate_beta=ARMS[tag]["rate_beta"],
        trajectory=dict(
            arm=tag,
            **ARMS[tag],
            sampling=audit,
            steps=steps,
            source_sha256=info["source_sha256"],
            diagnostic_only=True,
        ),
    )
    ctx = CheckpointContext(
        random_seed=info["seed"],
        data_order_seed=info["seed"],
        bonito_commit=info["bonito"],
        git_commit=info["git"],
        model_config=toml.load(context.files["model_config"]),
        manifest_schema_version=context.plan["manifest_schema"],
        loss_weights=weights,
        joint_config=params,
        branch_origin=dict(initial_parameters_sha256=context.initial, global_step=0),
    )
    save_checkpoint(
        folder / "final.pt",
        model=model,
        optimizer=optimizer,
        epoch=0,
        global_step=steps,
        context=ctx,
        data_root=context.data,
        work_root=context.work,
    )


def arm(job, tag, study, rows, audit, lookup, reader, device):
    """Keep one continuous optimizer and score full validation at the final step."""
    import torch

    from holypoly.training.data import PolyTrainingDataset
    from holypoly.training.losses import PolyLossWeights

    cfg = job.parent["joint_config"]
    head = dict(job.plan["model_config"], rate_beta=ARMS[tag]["rate_beta"])
    plan = dict(job.plan, model_config=head)
    model, optimizer = initialize(study, job.initial, head, cfg, device)
    weights = PolyLossWeights(**plan["loss"])
    path = job.out / tag
    path.mkdir()
    stages = job.record["observations"]
    start = 0
    trajectory, changes = [], []
    for end in stages:
        folder = path / f"step_{end:04d}"
        folder.mkdir()
        if end:
            part = segment(rows, start, end, study.batch)
            result, seq = update(
                model, optimizer, reader, part, start, cfg, 1, weights, device, tag
            )
            check(result.global_step == end, "optimizer step mismatch")
            write_json(
                folder / "training.json",
                dict(
                    start=start,
                    end=end,
                    finished=utc(),
                    losses=result.losses,
                    sequence=seq,
                ),
            )
        final = end == stages[-1]
        if final:
            save_final(path, model, optimizer, job, tag, end, weights, audit)
        frame = job.full if final else job.panel
        dataset = PolyTrainingDataset([lookup[uid] for uid in frame.index], reader)
        with torch.random.fork_rng(
            devices=[0] if str(device).startswith("cuda") else []
        ):
            scored = annotate(
                evaluate(model, dataset, frame, plan, device, folder, tag), plan, end
            )
        selected = scored.loc[job.panel.index]
        if end in (128, 256, 512):
            item = drift(selected, job.previous[tag], end)
            changes.append(item)
            print("Prior control", item)
        trajectory.append(selected.reset_index())
        print(
            utc(),
            tag,
            end,
            "150 nt",
            history(selected.reset_index())
            .query("nominal_length_nt == 150")[
                ["gate", "alpha", "mean_rate", "predicted_nt", "zero"]
            ]
            .round(4)
            .to_dict("records"),
        )
        start = end
    trace = pd.concat(trajectory, ignore_index=True)
    save_table(trace, path / "trajectory.tsv")
    write_json(
        path / "complete.json",
        dict(
            finished=utc(),
            model=tag,
            steps=end,
            checkpoint_sha256=sha(path / "final.pt"),
            panel_order=fingerprint(job.panel.index),
        ),
    )
    return scored, trace, changes


def train(job, device):
    """Read cached signal once, then train the four independent controlled arms."""
    study = replay_inputs(job.parent, job.files, job.data, job.raw, job.out / "cache")
    study.verify_weights()
    schedules, audits, sets, lookup = streams(
        study,
        job.full,
        dict(job.plan, orders=job.orders),
        job.baseline["sampling"],
        job.steps,
    )
    write_json(
        job.out / "training_config.json",
        dict(
            initial=job.initial,
            seed=study.seed,
            sampling=audits,
            loss=job.plan["loss"],
            joint_config=job.parent["joint_config"],
        ),
    )
    reader = cache_reader(sets, job.raw, job.src, job.entries)
    scores, traces, comparisons, changes = {}, [], [], []
    for tag in TAGS:
        key = ARMS[tag]["stream"]
        result, trace, items = arm(
            job, tag, study, schedules[key], audits[key], lookup, reader, device
        )
        scores[tag] = result.reset_index()
        traces.append(trace)
        changes.extend(items)
        comparisons.append(metrics(result, tag).assign(**ARMS[tag], step=job.steps))
    data = pd.concat(traces, ignore_index=True)
    paired, summary = compare(scores)
    tables = dict(
        p0_reads=pd.concat(scores.values(), ignore_index=True),
        p0_summary=pd.concat(comparisons, ignore_index=True),
        p0_paired_reads=paired,
        p0_paired=summary,
        p1_reads=data,
        p1_summary=history(data),
    )
    if changes:
        tables["p1_replay"] = pd.DataFrame(changes)
    for name, frame in tables.items():
        save_table(frame, job.out / f"{name}.tsv")

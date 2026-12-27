"""Fresh joint training on verified C schedules with one selected GPU."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
from cohort import NT, check, sha
from contrasts import update
from controls import initialize
from d_metrics import combine, describe, pairings
from measures import save_table
from mechanism import utc
from portable import replay_inputs
from run import write_json
from scoring import evaluate
from tracking import STEPS, cache_reader, save_final, streams
from trajectory import segment


def train_median(records, cap):
    """Estimate samples/nt on distinct training reads within the current cap."""
    speeds = [
        r.s_local for r in records if r.split == "train" and r.nominal_length_nt <= cap
    ]
    check(
        len(speeds) and np.isfinite(speeds).all() and min(speeds) > 0,
        "invalid training speed pool",
    )
    return float(np.median(speeds))


def correction(quality, records, median, limit):
    """Shrink log samples/nt using V5-A move dispersion before the model clamp."""
    selected = {r.read_id: r.s_local for r in records}
    speeds = pd.Series(selected, dtype=float)
    check(
        quality.index.is_unique and speeds.index.isin(quality.index).all(),
        "missing timing evidence",
    )
    data = quality.loc[speeds.index]
    sd = data.speed_log_sd
    check(
        limit > 0
        and np.isfinite(sd).all()
        and sd.ge(0).all()
        and np.allclose(data.s_local, speeds, rtol=1e-7, atol=0),
        "timing speed or dispersion mismatch",
    )
    weight = 1 / (1 + (sd / limit) ** 2)
    result = median ** (1 - weight) * speeds.astype("float32").astype(float) ** weight
    check(np.isfinite(result).all() and result.gt(0).all(), "bad corrected speed")
    return result.astype("float32").astype(float)


def with_speed(records, values):
    """Create immutable copies and keep repeated training draws in original order."""
    return [replace(r, s_local=values[r.read_id]) for r in records]


def arm(job, study, device, reader, rows, valid, audit, tag, med, corrected):
    """Run one fixed-budget arm, with no evaluation feedback into training."""
    from holypoly.training.data import PolyTrainingDataset
    from holypoly.training.losses import PolyLossWeights

    spec = job.arms[tag]
    folder = job.out / tag
    folder.mkdir()
    cfg = job.parent["joint_config"]
    head = dict(job.plan["model_config"], rate_beta=0.0)
    model, optimizer = initialize(study, job.initial, head, cfg, device)
    weight = spec["zero_nt_length_weight"]
    loss = dict(job.plan["loss"], zero_nt_length_weight=weight)
    weights = PolyLossWeights(**loss)
    timing = dict(
        **spec,
        train_median=med,
        sd_limit=job.limit,
        diagnostic_only=True,
        source_hashes=job.plan["hashes"],
        tag=tag,
    )
    frame = job.full.copy()
    frame["original_s_local"] = frame.s_local
    frame["corrected_speed"] = corrected.loc[frame.index]
    if spec["timing"] == "reliable":
        values = corrected.to_dict()
        rows = dict(rows, length_train=with_speed(rows["length_train"], values))
        valid = with_speed(valid, values)
        frame["s_local"] = frame.corrected_speed
    check(
        np.allclose([r.s_local for r in valid], frame.s_local),
        "validation denominator mismatch",
    )
    start = 0
    for step in [x for x in STEPS if 0 < x < job.steps] + [job.steps]:
        part = segment(rows, start, step, study.batch)
        stats, seq = update(
            model, optimizer, reader, part, start, cfg, 1, weights, device, tag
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
    context = SimpleNamespace(**vars(job))
    context.parent = dict(
        job.parent,
        joint_config=dict(
            cfg,
            zero_nt_length_weight=weight,
            v5d=timing,
            s_local_source="v5d_reliability"
            if spec["timing"] == "reliable"
            else cfg["s_local_source"],
        ),
    )
    # Keep the V5-C trajectory fields as the parent definition of the C2/C5 arm.
    save_final(
        folder, model, optimizer, context, spec["baseline"], job.steps, weights, audit
    )
    data = evaluate(
        model,
        PolyTrainingDataset(valid, reader),
        frame,
        dict(job.plan, model_config=head),
        device,
        folder,
        tag,
    )
    check(np.allclose(data.rate_correction_nt, 0, atol=1e-6), "unexpected local Rate")
    data = combine(data, job.calls[spec["cap_nt"]], job.focus)
    data = data.assign(step=job.steps, **spec)
    save_table(data.reset_index(), folder / "combined.tsv")
    write_json(
        folder / "complete.json",
        dict(
            finished=utc(),
            timing=timing,
            loss=loss,
            steps=job.steps,
            sha256=sha(folder / "final.pt"),
        ),
    )
    return data


def posthoc(rows, clamp):
    """Replace only the inference denominator. Gate, alpha and status stay fixed."""
    before = rows.s_local.astype("float32").astype(float).clip(*clamp)
    after = rows.corrected_speed.clip(*clamp)
    ratio = before / after
    return rows.assign(
        predicted_nt=rows.predicted_nt * ratio, combined_nt=rows.combined_nt * ratio
    )


def publish(job, scores):
    """Expose raw, decoded and paired comparisons, including post-hoc speed controls."""
    parts = []
    for tag, df in scores.items():
        parts.append(
            describe(df, df).assign(model=tag, step=job.steps, **job.arms[tag])
        )
    overview = pd.concat(parts, ignore_index=True)
    save_table(overview, job.out / "comparison.tsv")
    for stage in set(overview.stage):
        data = pd.concat(
            [df for tag, df in scores.items() if job.arms[tag]["stage"] == stage]
        )
        save_table(data.reset_index(), job.out / f"{stage}_reads.tsv")
        save_table(overview[overview.stage.eq(stage)], job.out / f"{stage}_summary.tsv")
    contrasts = []
    for tag, ref, factor in pairings(job.arms):
        contrasts.append(
            describe(scores[tag], scores[ref]).assign(
                model=tag, reference=ref, factor=factor
            )
        )
        if factor == "timing":
            alt = posthoc(scores[ref], job.plan["model_config"]["s_local_clamp"])
            contrasts.append(
                describe(scores[tag], alt).assign(
                    model=tag, reference=ref + "_posthoc", factor="training_only"
                )
            )
            contrasts.append(
                describe(alt, scores[ref]).assign(
                    model=ref + "_posthoc", reference=ref, factor="inference_only"
                )
            )
    if contrasts:
        save_table(
            pd.concat(contrasts, ignore_index=True), job.out / "paired_summary.tsv"
        )
    drift = []
    for tag, source in (("d0", "c2"), ("d6", "c5"), ("d0", "stage_x_c2")):
        if tag not in scores or job.smoke or source not in job.reference:
            continue
        archived = job.reference[source]
        df = scores[tag].loc[archived.index]
        check(df[NT].equals(archived[NT]), "prior reference labels changed")
        delta = (df.predicted_nt - archived.predicted_nt).abs()
        drift.append(
            dict(
                model=tag,
                reference=source,
                steps=job.steps,
                n=len(df),
                mean_delta_nt=delta.mean(),
                max_delta_nt=delta.max(),
                above_001_nt=delta.gt(0.01).sum(),
                status_changed=df.shared_status.ne(archived.shared_status).sum(),
            )
        )
    if drift:
        save_table(pd.DataFrame(drift), job.out / "baseline_drift.tsv")


def train(job, device):
    """Verify manifests, schedules and timing QC, then load each cached signal once."""
    study = replay_inputs(job.parent, job.files, job.data, job.raw, job.out / "cache")
    study.verify_weights()
    schedules, audits, sets, _ = streams(
        study, job.full, dict(job.plan, orders=job.orders), job.prefix, job.steps
    )
    check(
        job.steps != 2048 or json.loads(json.dumps(audits)) == job.expected,
        "2048 step sampling mismatch",
    )
    # For single-stage runs load only the signals in the selected training streams.
    valid = sets["length_validation"]
    selected = {s["stream"]: s["cap_nt"] for s in job.arms.values()}
    subset = {
        k: [r for key in selected for r in schedules[key][k]]
        for k in ("length_train", "sequence_train")
    }
    subset["length_validation"] = valid
    quality = pd.read_csv(
        job.files["quality"],
        sep="\t",
        dtype={"read_id": str},
        usecols=["read_id", "s_local", "speed_log_sd"],
        float_precision="round_trip",
    ).set_index("read_id")
    medians, adjusted = {}, {}
    for stream, cap in selected.items():
        med = train_median(study.records, cap)
        check(
            cap != 150 or np.isclose(med, job.plan["train_median"]),
            "archived training median drift",
        )
        medians[stream] = med
        adjusted[stream] = correction(
            quality, schedules[stream]["length_train"] + valid, med, job.limit
        )
    write_json(
        job.out / "training_config.json",
        dict(
            seed=study.seed,
            initial_sha256=job.initial,
            base_joint_config=job.parent["joint_config"],
            sampling={k: audits[k] for k in selected},
            steps=job.steps,
            reference_medians=medians,
            sd_limit=job.limit,
            arms=job.arms,
            losses={
                tag: dict(
                    job.plan["loss"], zero_nt_length_weight=s["zero_nt_length_weight"]
                )
                for tag, s in job.arms.items()
            },
        ),
    )
    save_table(pd.concat(job.calls.values()).reset_index(), job.out / "early_calls.tsv")
    reader = cache_reader(subset, job.raw, job.src, job.entries)
    scores = {}
    for tag, spec in job.arms.items():
        stream = spec["stream"]
        print(utc(), "start", tag, spec, flush=True)
        scores[tag] = arm(
            job,
            study,
            device,
            reader,
            schedules[stream],
            valid,
            audits[stream],
            tag,
            medians[stream],
            adjusted[stream],
        )
        print(utc(), "finished", tag, "alpha", scores[tag].alpha.iloc[0], flush=True)
    publish(job, scores)

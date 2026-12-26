"""Matched training-cap × Rate controls on the audited 512-step C schedules."""

from collections import Counter

import numpy as np
import pandas as pd
from cohort import NT, check
from contrasts import configure_rate, update
from curves import frame_ms, summarize
from learning import schedule_and_cache
from measures import save_table
from paired import MODELS
from portable import replay_inputs
from run import write_json
from scoring import evaluate
from scoring import summarize as score_summary
from trajectory import segment

from holypoly.training.v5b_sampling import fingerprint

ARMS = {
    f"c{3 * i + j}": dict(stream=stream, cap_nt=cap, rate_beta=beta)
    for i, (stream, cap) in enumerate(zip(MODELS, (150, 100), strict=True))
    for j, beta in enumerate((0.25, 0.10, 0.0))
}
PAIRS = (
    ("c1", "c0"),
    ("c2", "c0"),
    ("c4", "c3"),
    ("c5", "c3"),
    ("c3", "c0"),
    ("c4", "c1"),
    ("c5", "c2"),
)


def specs(stages):
    """Return the exact per-arm configuration for logging and preflight."""
    return {tag: ARMS[tag] for tag in stages}


def sampling(study, schedule, cap):
    """Audit the actually consumed prefix of both training streams."""
    audit = {}
    for key, rows in schedule.items():
        ids = [r.read_id for r in rows]
        counts = Counter(study.members[uid].nt for uid in ids)
        check(
            counts and max(counts) <= cap and all(r.split == "train" for r in rows),
            f"unexpected length or split in {key}",
        )
        audit[key] = dict(
            n=len(ids),
            unique=len(set(ids)),
            order=fingerprint(ids),
            counts=dict(counts),
        )
    return audit


def initialize(study, initial, head, cfg, device):
    """Recreate identical weights. Keep alpha trainable even in the global arm."""
    from holypoly.models.joint_model import JointHolypolyModel, create_joint_optimizer
    from holypoly.models.model import load_bonito_v5_model
    from holypoly.training.engine import set_random_seed

    set_random_seed(study.seed)
    model = JointHolypolyModel(
        load_bonito_v5_model(study.source.model, device=str(device)),
        unfreeze_last_layers=1,
        **head,
    ).to(device)
    configure_rate(model, "global" if head["rate_beta"] == 0 else "original")
    check(study.initialize(model) == initial, "unexpected initial parameters")
    optimizer = create_joint_optimizer(
        model,
        head_learning_rate=cfg["head_learning_rate"],
        encoder_learning_rate=cfg["encoder_learning_rate"],
        weight_decay=cfg["weight_decay"],
    )
    return model, optimizer


def arm(out, tag, study, initial, cfg, rows, reader, valid, panel, plan, device, steps):
    """Run a fresh optimizer per arm and isolate evaluation from training RNG."""
    import torch

    from holypoly.training.data import PolyTrainingDataset
    from holypoly.training.losses import PolyLossWeights

    spec = ARMS[tag]
    beta = spec["rate_beta"]
    head = dict(plan["model_config"], rate_beta=beta)
    model, optimizer = initialize(study, initial, head, cfg, device)
    weights = PolyLossWeights(**plan["loss"])
    dataset = PolyTrainingDataset(valid, reader)
    start = 0
    summaries, scores = [], []
    for end in sorted({x for x in (128, 256, steps) if x <= steps}):
        folder = out / tag / f"step_{end:04d}"
        folder.mkdir(parents=True)
        part = segment(rows, start, end, study.batch)
        result, seq = update(
            model, optimizer, reader, part, start, cfg, 1, weights, device, tag
        )
        check(result.global_step == end, "wrong training step")
        write_json(
            folder / "training.json",
            dict(start=start, end=end, losses=result.losses, sequence=seq, **spec),
        )
        with torch.random.fork_rng(
            devices=[0] if str(device).startswith("cuda") else []
        ):
            df = evaluate(
                model,
                dataset,
                panel,
                dict(plan, model_config=head),
                device,
                folder,
                tag,
            )
        if beta == 0:
            check(
                np.allclose(df.rate_correction_nt, 0, rtol=0, atol=1e-6),
                "unexpected local modulation at beta=0",
            )
        summary = score_summary(df, tag).assign(step=end, **spec)
        summaries.append(summary)
        scores.append(
            df.assign(
                step=end,
                effective_ms=df.gate_sum * frame_ms(plan),
                gate=df.gate_sum / df.valid_frames,
                held_out=df[NT].gt(spec["cap_nt"]),
                **spec,
            )
        )
        print(
            tag.upper(),
            end,
            summary[summary.group.eq("150")][
                [
                    "n",
                    "mean_abs_nt",
                    "bias_nt",
                    "within_10_pct",
                    "zero_calls",
                    "failures",
                ]
            ]
            .round(4)
            .to_dict("records"),
        )
        start = end
    result = pd.concat(scores).reset_index()
    save_table(result, out / f"{tag}_reads.tsv")
    summary = pd.concat(summaries, ignore_index=True)
    summary["mean_effective_ms"] = summary.mean_gate_sum * frame_ms(plan)
    save_table(summary, out / f"{tag}_summary.tsv")
    return result, summary


def compare(scores):
    """Pair rate contrasts within a cap and cap contrasts at fixed beta."""
    parts = []
    for tag, ref in PAIRS:
        if not {tag, ref}.issubset(scores):
            continue
        a, b = scores[tag], scores[ref]
        keys = ["read_id", "step", NT, "label_source", "valid_frames"]
        check(
            a[keys].equals(b[keys]) and not a.duplicated(keys[:2]).any(),
            "unpaired read IDs or steps",
        )
        diff = (a.predicted_nt - a[NT]).abs().mask(a.shared_status.eq("failure"))
        base = (b.predicted_nt - b[NT]).abs().mask(b.shared_status.eq("failure"))
        parts.append(
            a[keys].assign(
                model=tag,
                reference=ref,
                delta_nt=a.predicted_nt - b.predicted_nt,
                delta_ms=a.effective_ms - b.effective_ms,
                delta_gate=a.gate - b.gate,
                delta_rate_nt=a.rate_correction_nt - b.rate_correction_nt,
                status=a.shared_status,
                reference_status=b.shared_status,
                status_changed=a.shared_status.ne(b.shared_status),
                paired=diff.notna() & base.notna(),
                delta_abs_nt=diff - base,
                delta_within10_pp=100
                * (diff.le(10).astype(int) - base.le(10).astype(int)),
            )
        )
    check(parts, "no paired controls")
    paired = pd.concat(parts, ignore_index=True)
    keys = ["model", "reference", "step", NT]
    metrics = [
        "delta_nt",
        "delta_ms",
        "delta_gate",
        "delta_rate_nt",
        "status_changed",
        "delta_abs_nt",
        "delta_within10_pp",
    ]
    result = summarize(paired, keys, metrics)
    counts = paired.groupby(keys).paired.sum().rename("paired_n")
    return paired, result.join(counts, on=keys)


def interactions(paired):
    """Compare cap effects at lower beta with cap effects at the original beta."""
    ids = ["read_id", "step", NT, "label_source", "valid_frames"]
    fields = [
        "delta_nt",
        "delta_ms",
        "delta_gate",
        "delta_rate_nt",
        "delta_abs_nt",
        "delta_within10_pp",
    ]

    def effect(tag, ref):
        """Select one matched 100 minus 150 nt training-cap contrast."""
        rows = paired[paired.model.eq(tag) & paired.reference.eq(ref)]
        check(not rows.duplicated(ids).any(), "duplicate cap effect")
        return rows.set_index(ids)[fields]

    base = effect("c3", "c0")
    contrasts = []
    for tag, ref in (("c4", "c1"), ("c5", "c2")):
        current = effect(tag, ref)
        check(current.index.equals(base.index), "unmatched training-cap effects")
        contrasts.append(
            (current - base)
            .reset_index()
            .assign(
                rate_beta=ARMS[tag]["rate_beta"], reference_beta=ARMS["c0"]["rate_beta"]
            )
        )
    rows = pd.concat(contrasts, ignore_index=True)
    keys = ["rate_beta", "reference_beta", "step", NT]
    summary = summarize(rows, keys, fields)
    counts = rows.groupby(keys).delta_abs_nt.count().rename("four_valid_n")
    return rows, summary.join(counts, on=keys)


def train(out, training, panel, plan, data, device, stages, steps):
    """Reuse a single read-only signal cache. Never load prior trained checkpoints."""
    trace, done, entries, raw, parent, initial, files = training
    study = replay_inputs(parent, files, data, raw, out / "cache")
    study.verify_weights()
    schedules, valid, reader = schedule_and_cache(
        study, trace, done, entries, panel, plan, raw
    )
    cfg = parent["joint_config"]
    selected = {
        key: segment(rows, 0, steps, study.batch) for key, rows in schedules.items()
    }
    audits = {
        key: sampling(study, selected[key], cap)
        for key, cap in zip(MODELS, (150, 100), strict=True)
    }
    write_json(
        out / "training_config.json",
        dict(
            seed=study.seed,
            initial_sha256=initial,
            joint_config=cfg,
            loss=plan["loss"],
            sampling=audits,
            controls=specs(stages),
            steps=steps,
        ),
    )
    scores, summaries = {}, {}
    for tag in stages:
        print("Start", tag.upper(), ARMS[tag])
        scores[tag], summaries[tag] = arm(
            out,
            tag,
            study,
            initial,
            cfg,
            selected[ARMS[tag]["stream"]],
            reader,
            valid,
            panel,
            plan,
            device,
            steps,
        )
    save_table(pd.concat(summaries.values(), ignore_index=True), out / "comparison.tsv")
    if len(scores) > 1:
        paired, summary = compare(scores)
        save_table(paired, out / "paired_reads.tsv")
        save_table(summary, out / "paired_summary.tsv")
        rows, effects = interactions(paired)
        save_table(rows, out / "interaction_reads.tsv")
        save_table(effects, out / "interaction_summary.tsv")
        print(
            summary[summary[NT].eq(150) & summary.step.eq(steps)]
            .round(4)
            .to_string(index=False)
        )

"""Matched two-epoch joint fine-tunes. Output diagnostic values, no weights."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from locked import denominators, digest, fixed_config, load_rows, read
from replay import DEVICE, load_model, predict, reader_for, run_info
from transfer import LENGTHS, SEED, key, now

from holypoly.models.joint_model import create_joint_optimizer
from holypoly.training.data import (
    ManifestSplit,
    PolyTrainingDataset,
    _parse_manifest_row,
    collate_poly_training_examples,
)
from holypoly.training.engine import set_random_seed
from holypoly.training.joint_engine import train_joint_epoch
from holypoly.training.losses import PolyAuxiliaryLoss, PolyLossWeights
from holypoly.training.sequence_data import SequenceDataset, SequenceRecord

ARMS = ("original", "half", "stable")
BATCH = 8
SEEDS = (SEED, SEED + 1)


def choose(path, counts):
    """Select fixed small strata by ID hash, never by observed error or speed."""
    pools = {(split, n): [] for split in counts for n in LENGTHS}
    for r in load_rows(path):
        if r["split"] in counts:
            pools[r["split"], int(r["nominal_length_nt"])].append(r)
    subset = []
    for (split, _n), rows in pools.items():
        assert len(rows) >= counts[split]
        subset.extend(sorted(rows, key=lambda x: key(x["read_id"]))[: counts[split]])
    return subset


def samples(out, alt, prov):
    """Verify matched manifests. Read signals only for preselected UUIDs."""
    archive = out.parent / "01_validation"
    history = read(archive / "analysis_check.json")
    cfg = prov["joint_config"]
    _, s0, clamp = fixed_config(archive)
    timing = Path(history["timing_dir"]) / "timing_reference.tsv"
    assert digest(timing) == history["timing_sha"]
    a_path = Path(cfg["length_manifest"])
    a_rows = choose(a_path, {"train": 64, "validation": 48})
    a_ids = {r["read_id"] for r in a_rows}
    refs = {t["read_id"]: t for t in load_rows(timing) if t["read_id"] in a_ids}
    assert len(refs) == len(a_rows)
    other = out.parent / "03_other_run"
    assert digest(alt) == read(other / "timing.json")["source_sha"]
    b_rows = choose(alt, {"test": 24})
    b_ids = {r["read_id"] for r in b_rows}
    assert not a_ids.intersection(b_ids) and len(b_ids) == 168
    refs.update(
        {
            r["read_id"]: r
            for r in load_rows(other / "timing.tsv")
            if r["read_id"] in b_ids
        }
    )
    records = []
    den = {}
    audit = []
    dirs = read(out.parent / "05_transfer_qc/collection.json")
    for i, r in enumerate(a_rows + b_rows):
        uid = r["read_id"]
        t = refs[uid]
        source = "A" if uid in a_ids else "B"
        assert (
            t["reference_status"] == "ok" and t.get("split", r["split"]) == r["split"]
        )
        s = float(t["reference_samples_per_base"])
        sd = float(t["reference_log_rate_sd"])
        assert np.isclose(float(r.get("s_local", s)), s)
        rec = _parse_manifest_row(
            dict(r, s_local=str(s)), i + 2, a_path if source == "A" else alt
        )
        assert (
            rec.pod5_path.resolve(strict=True).parent
            == Path(dirs[source]["pod"]).resolve()
        )
        assert (
            rec.true_length_nt == rec.nominal_length_nt
            and rec.label_source == prov["labels"]
        )
        assert (
            rec.head_boundary_sample == rec.chunk_start_sample
            and rec.chunk_end_sample == rec.raw_signal_length
        )
        den[uid] = denominators(s, sd, s0, clamp)
        records.append(rec)
        audit.append(
            dict(
                read_id=uid,
                source=source,
                split=r["split"],
                nominal_length_nt=rec.nominal_length_nt,
                s_local=s,
                log_sd=sd,
                label_source=rec.label_source,
            )
        )
    train = {r.read_id: r for r in records if r.split == ManifestSplit.TRAIN}
    seqs = []
    for row in load_rows(cfg["sequence_manifest"]):
        uid = row["read_id"]
        if uid not in train:
            continue
        rec = train[uid]
        assert (
            row["split"] == "train"
            and row["orientation"] == rec.orientation == "forward"
        )
        assert (
            row["source_manifest_sha256"] == cfg["length_manifest_sha256"]
            and row["reference_sha256"] == cfg["reference_sha256"]
        )
        assert (
            row["label_source"] == cfg["sequence_label_source"]
            and row["boundary_source"] == cfg["boundary_source"]
        )
        assert row["manifest_version"] == "reference-head-sequence-v1"
        assert (
            Path(row["pod5_path"]).resolve() == rec.pod5_path.resolve()
            and int(row["raw_signal_length"]) == rec.raw_signal_length
        )
        start, end = int(row["chunk_start_sample"]), int(row["chunk_end_sample"])
        target = row["sequence_target"]
        assert 0 <= start < end <= rec.chunk_start_sample and set(target) <= set("ACGT")
        assert (
            int(row["reference_end_base"]) - int(row["reference_start_base"])
            == len(target)
            == 96
        )
        seqs.append(
            SequenceRecord(
                uid,
                rec.pod5_path,
                rec.split,
                rec.raw_signal_length,
                start,
                end,
                target,
                row["source_manifest_sha256"],
                row["reference_sha256"],
            )
        )
    assert len({r.read_id for r in seqs}) == len(seqs) >= 400
    with reader_for(prov) as reader:
        data = PolyTrainingDataset(records, reader)
        examples = [data[i] for i in range(len(data))]
        sequences = SequenceDataset(seqs, reader, split=ManifestSplit.TRAIN)
        seq_examples = [sequences[i] for i in range(len(sequences))]
    df = pd.DataFrame(audit).set_index("read_id")
    assert len(train) == 448 and len(examples) == 952
    return examples[:448], examples[448:], seq_examples, den, df


def collate(examples, den, idx):
    """Change only the regression denominator for the requested arm."""
    speeds = {x.record.read_id: float(den[x.record.read_id][idx]) for x in examples}
    return collate_poly_training_examples(
        examples, supervise_status=True, require_s_local=True, local_speeds=speeds
    )


def split_effect(g0, r0, g1, r1, denom):
    """Symmetric product difference on aligned, valid frames, in nt."""
    gate = 3 * np.dot(g1 - g0, r1 + r0) / denom
    rate = 3 * np.dot(r1 - r0, g1 + g0) / denom
    return gate, rate


def assess(model, examples, den, meta, seed, arm, reference):
    """Cross every trained state with all inference denominators on the same IDs."""
    model.eval()
    alpha = model.length_head_scalars()["alpha"]
    rows = []
    frames = {}
    for i in range(0, len(examples), 16):
        part = examples[i : i + 16]
        # Hold the kernel batch shape fixed. Extra rows never enter the statistics.
        batch = collate(part + [part[-1]] * (16 - len(part)), den, 0)
        for uid, (nt, status, g, r) in zip(
            batch.read_ids[: len(part)],
            list(predict(model, batch.signal, batch.raw_padding_mask, batch.s_local))[
                : len(part)
            ],
            strict=True,
        ):
            g, r = g.astype(float), r.astype(float)
            frames[uid] = (g, r)
            g0, r0 = reference.get(uid, (g, r))
            row = dict(
                read_id=uid,
                **meta.loc[uid].to_dict(),
                seed=seed,
                arm=arm,
                alpha=alpha,
                status=status,
                gate_mean=g.mean(),
                rate_mean=r.mean(),
                gate_high=(g >= 0.99).mean(),
                gate_low=(g <= 0.01).mean(),
                rate_high=(r >= alpha * 1.2475).mean(),
                rate_low=(r <= alpha * 0.7525).mean(),
                prediction_status="ok",
            )
            for method, d in zip(ARMS, den[uid], strict=True):
                row[method] = nt * den[uid][0] / d
                gate, rate = split_effect(g0, r0, g, r, d)
                assert (
                    abs(gate + rate - (nt * den[uid][0] - 6 * np.dot(g0, r0)) / d)
                    < 0.001
                )
                row[method + "_gate_change"] = gate
                row[method + "_rate_change"] = rate
            rows.append(row)
    df = pd.DataFrame(rows)
    print(
        now(),
        seed,
        arm,
        df[df.nominal_length_nt > 0]
        .groupby("source")
        .apply(lambda x: (x[list(ARMS)].sub(x.nominal_length_nt, axis=0)).abs().mean())
        .round(3)
        .to_dict(),
        flush=True,
    )
    return df, frames


def main():
    """Train six runs in memory with identical initial weights and paired orders."""
    out = Path(sys.argv[1]).resolve(strict=True)
    assert not (out / "baseline.tsv").exists()
    info = run_info(out)
    model, ck, prov = load_model(out.parent / "01_validation")
    cfg = prov["joint_config"]
    assert (
        cfg["unfreeze_last_layers"] == 1
        and cfg["lambda_basecall"] == 0.1
        and cfg["sequence_batch_size"] == 1
    )
    criterion = PolyAuxiliaryLoss(PolyLossWeights(**prov["loss"]))
    rates = {
        g["group_name"]: g["lr"] for g in ck["optimizer_state_dict"]["param_groups"]
    }
    train, evaluation, seqs, den, meta = samples(out, Path(sys.argv[2]), prov)
    print(
        "selected", len(train), len(evaluation), len(seqs), "rates", rates, flush=True
    )
    info.update(
        training=len(train),
        evaluation=len(evaluation),
        seq_pool=len(seqs),
        seeds=SEEDS,
        batch=BATCH,
        epochs=2,
        lr=rates,
        optimizer="fresh AdamW",
        cfg=cfg,
        loss=prov["loss"],
        checkpoint=prov["sha256"]["checkpoint"],
        trainable=model.parameter_counts(),
    )
    base, _ = assess(model, evaluation, den, meta, 0, "epoch15", {})
    for source, filename, col in [
        ("A", "01_validation/reads.tsv", "regression_length_nt"),
        ("B", "03_other_run/predictions.tsv", "original"),
    ]:
        truth = pd.read_csv(out.parent / filename, sep="\t").set_index("read_id")
        pred = base[base.source == source].set_index("read_id")
        delta = (pred.original - truth.loc[pred.index, col]).abs()
        diff = delta.max()
        print(
            "baseline replay",
            source,
            "max",
            diff,
            "mean",
            delta.mean(),
            "above 0.001",
            sum(delta > 0.001),
            flush=True,
        )
        assert delta.notna().all() and delta.mean() < 0.001 and diff < 0.001
        info["replay_mean_nt_" + source] = float(delta.mean())
        info["replay_max_nt_" + source] = float(diff)
    base.to_csv(out / "baseline.tsv", sep="\t", index=False, mode="x")
    meta.to_csv(out / "selection.tsv", sep="\t", mode="x")
    logs = []
    for seed in SEEDS:
        reference = {}
        orders = {}
        for idx, arm in enumerate(ARMS):
            model.load_state_dict(ck["model_state_dict"], strict=True)
            assert model.length_head_scalars() == prov["scalars"]
            optimizer = create_joint_optimizer(
                model,
                head_learning_rate=rates["poly_heads"],
                encoder_learning_rate=rates["encoder_tail"],
                weight_decay=cfg["weight_decay"],
            )
            set_random_seed(seed)
            rng = np.random.default_rng(seed)
            initial = {
                k: p.detach().clone()
                for k, p in model.length_head.named_parameters()
                if "proj" in k
            }
            step = 0
            for epoch in [1, 2]:
                order = rng.permutation(len(train))
                batches = [
                    collate([train[j] for j in order[i : i + BATCH]], den, idx)
                    for i in range(0, len(train), BATCH)
                ]
                seq_batches = [
                    [seqs[j]] for j in rng.permutation(len(seqs))[: len(batches)]
                ]
                ids = [uid for b in batches for uid in b.read_ids] + [
                    b[0].record.read_id for b in seq_batches
                ]
                order_hash = hashlib.sha256("\n".join(ids).encode()).hexdigest()
                assert orders.setdefault(epoch, order_hash) == order_hash
                print(now(), "train", seed, arm, epoch, flush=True)
                tr, crf = train_joint_epoch(
                    model,
                    batches,
                    seq_batches,
                    criterion,
                    optimizer,
                    lambda_basecall=cfg["lambda_basecall"],
                    device=DEVICE,
                    gradient_clip_norm=cfg["gradient_clip_norm"],
                    global_step=step,
                )
                step = tr.global_step
                assert (
                    tr.batches == 56
                    and tr.examples == 448
                    and crf["sequence_examples"] == 56
                )
                changes = {
                    k: float(torch.linalg.vector_norm(p.detach() - initial[k]))
                    for k, p in model.length_head.named_parameters()
                    if k in initial
                }
                assert (
                    changes["gate_proj.weight"] > 0 and changes["rate_proj.weight"] > 0
                )
                log = dict(
                    seed=seed,
                    arm=arm,
                    epoch=epoch,
                    order_sha=order_hash,
                    step=step,
                    mae=tr.length_mae_nt,
                    status=tr.status_accuracy,
                    **tr.losses,
                    **crf,
                    **model.length_head_scalars(),
                    **changes,
                )
                print(now(), log, flush=True)
                logs.append(log)
            df, frames = assess(model, evaluation, den, meta, seed, arm, reference)
            if idx == 0:
                reference = frames
            df.to_csv(out / f"{seed}_{arm}.tsv", sep="\t", index=False, mode="x")
            del optimizer
    pd.DataFrame(logs).to_csv(out / "epochs.tsv", sep="\t", index=False, mode="x")
    info.update(peak_allocated=torch.cuda.max_memory_allocated(), end=now())
    with (out / "training.json").open("x") as f:
        json.dump(info, f, indent=2)
    print(now(), "finished", info["peak_allocated"], flush=True)


if __name__ == "__main__":
    main()

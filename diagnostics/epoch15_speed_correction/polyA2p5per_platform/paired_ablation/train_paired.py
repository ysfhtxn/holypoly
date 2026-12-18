"""Five paired seed blocks of independent A–D joint fine-tunes."""

import json
import os
import subprocess
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from collect import check_output, now, write
from intervention import (
    Cache,
    collate,
    finish,
    fresh,
    run_epoch,
    samples_for_epoch,
    start,
)
from locked import digest, read
from paired_data import CFG, HERE, data, signature
from replay import DEVICE

from holypoly.training.engine import set_random_seed
from holypoly.training.joint_engine import reference_crf_loss


def schedule_row(seed, arm, epoch, batches, layouts, seqs, kinds):
    """Keep order, speed and joint supervision fingerprints independently."""
    ids = [uid for b in batches for uid in b.read_ids]
    head_ids = [seq[0].record.read_id for seq in seqs]
    assert len(set(ids)) == len(ids) == 1792 and len(set(head_ids)) == 224
    assert set(head_ids).issubset(ids)
    den = [s for b in batches for s in b.s_local.tolist()]
    lengths = [int(n) for b in batches for n in b.raw_lengths_samples]
    offsets = [step for block in layouts for step in block]
    assert all(0 <= 12 * s <= 12000 - n for s, n in zip(offsets, lengths, strict=True))
    counts = Counter(kinds)
    moves = [
        dict(seed=seed, epoch=epoch, read_id=uid, offset_sample=12 * step, mode=kind)
        for uid, step, kind in zip(ids, offsets, kinds, strict=True)
    ]
    table = dict(
        epoch=epoch,
        arm=arm,
        seed=seed,
        order=signature(ids),
        seq_order=signature(head_ids),
        length=signature(lengths),
        speed=signature(den),
        positions=signature(offsets),
        left=counts["left"],
        near=counts["near"],
        wide=counts["wide"],
        valid_frames=sum((n + 5) // 6 for n in lengths),
        no_room=sum(n > 11988 for n in lengths),
    )
    return table, moves


def verify(records):
    """Verify matching within every available subset before accepting a run."""
    for seed in CFG["seeds"]:
        for ep in (1, 2):
            block = [r for r in records if r["seed"] == seed and r["epoch"] == ep]
            for key in ("order", "seq_order", "length", "valid_frames"):
                assert len({r[key] for r in block}) <= 1
            for key, pairs in [("positions", ["AC", "BD"]), ("speed", ["AB", "CD"])]:
                for pair in pairs:
                    assert len({r[key] for r in block if r["arm"] in pair}) <= 1
            if len(block) == 4:
                assert len({r["positions"] for r in block}) == 2
                assert len({r["speed"] for r in block}) == 2


@torch.no_grad()
def validate(model, cache, valid, seqs, half):
    """Evaluate using the original layout and native held-out head CRF objective."""
    model.eval()
    rows = []
    for i in range(0, len(valid), 8):
        items = valid[i : i + 8]
        b = collate(items, half)
        steps = [0] * len(items)
        h = cache.prepare(b, steps)
        z = finish(
            model,
            h,
            torch.tensor(steps, device=DEVICE),
            b.raw_lengths_samples.to(DEVICE),
            b.s_local.to(DEVICE),
        )
        y = z.length
        status = (z.location.status_logits + y.status_logits).argmax(-1).tolist()
        assert torch.isfinite(y.length_nt).all()
        for uid, nt, pred, target, true_status in zip(
            b.read_ids,
            y.length_nt.tolist(),
            status,
            b.true_length_nt.tolist(),
            b.status_targets.tolist(),
            strict=True,
        ):
            rows.append(
                dict(
                    read_id=uid,
                    predicted_length_nt=nt,
                    status=pred,
                    nominal_length_nt=target,
                    weak_status=true_status,
                )
            )
    crf = [
        float(reference_crf_loss(model, cache.sequence(model, x, DEVICE), x, DEVICE))
        for x in seqs
    ]
    ae = np.array(
        [
            abs(r["predicted_length_nt"] - r["nominal_length_nt"])
            for r in rows
            if r["nominal_length_nt"] > 0
        ]
    )
    assert len(rows) == 700 and len(ae) == 600
    return dict(
        val_mae=ae.mean(),
        val_within10=(ae <= 10).mean(),
        val_crf=np.mean(crf),
        val_seq_n=len(crf),
    ), rows


def train_one(model, ck, loss, sets, cache, seed, arm, records):
    """Use paired batches and restart the model, optimizer and RNG each time."""
    train, seqs, valid, vseq = sets
    optimizer = fresh(model, ck)
    set_random_seed(seed)
    rng = np.random.default_rng(seed)
    logs = []
    moves = []
    step = 0
    for epoch in range(1, CFG["epochs"] + 1):
        batches, layouts, sq, kinds = samples_for_epoch(
            train, seqs, rng, seed, arm, epoch
        )
        log, plan = schedule_row(seed, arm, epoch, batches, layouts, sq, kinds)
        verify([*records, *logs, log])
        moves += plan
        log.update(start=now())
        print(now(), "begin", seed, arm, epoch, flush=True)
        tr, crf = run_epoch(model, batches, layouts, sq, loss, optimizer, step, cache)
        step = tr.global_step
        assert tr.examples == 1792 and tr.batches == 224 and step == epoch * 224
        assert crf["sequence_examples"] == 224 and crf["sequence_unique_reads"] == 224
        log.update(
            end=now(),
            step=step,
            train_mae=tr.length_mae_nt,
            status_accuracy=tr.status_accuracy,
            **tr.losses,
            **crf,
            **model.length_head_scalars(),
        )
        log["joint_loss"] = tr.losses["total_loss"] + 0.1 * crf["basecalling_loss"]
        logs.append(log)
        print(now(), "epoch", seed, arm, epoch, log["joint_loss"], flush=True)
    augmented, half = CFG["arms"][arm]
    if augmented:
        moved = Counter(r["read_id"] for r in moves if r["offset_sample"] > 0)
        assert len(moved) == 1792 - logs[0]["no_room"] and max(moved.values()) == 1
    else:
        assert not any(r["offset_sample"] for r in moves)
    state = {
        n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad
    }
    for key in model.state_dict():
        if key not in state:
            assert torch.equal(
                model.state_dict()[key].cpu(), ck["model_state_dict"][key]
            ), key
    for name, needle in [
        ("gate", "gate_proj.weight"),
        ("rate", "rate_proj.weight"),
        ("encoder", "transformer_encoder.17."),
    ]:
        norm = (
            sum(
                float((p - ck["model_state_dict"][k]).square().sum())
                for k, p in state.items()
                if needle in k
            )
            ** 0.5
        )
        assert norm > 0 and np.isfinite(norm)
        logs[-1][name + "_change"] = norm
    summary, rows = validate(model, cache, valid, vseq, half)
    logs[-1].update(summary)
    payload = dict(
        trainable_state=state,
        optimizer_state_dict=optimizer.state_dict(),
        epoch=epoch,
        global_step=step,
        random_seed=seed,
        arm=arm,
        source_epoch=15,
        torch_version=str(torch.__version__),
        design=CFG,
        loss_config=asdict(loss.weights),
        joint_config=ck["joint_config"],
    )
    return payload, logs, moves, rows


def main():
    """Save immutable trainable-state deltas and recover completed blocks by hash."""
    root = check_output(Path(sys.argv[1]))
    pilot = read(root / "pilot.json")
    assert pilot["intervention"] == digest(HERE / "intervention.py")
    assert pilot["selection"] == digest(root / "lock.json")
    dest = check_output(root / "runs")
    dest.mkdir(exist_ok=True)
    assert not (dest / "completed.json").exists()
    begin = now()
    model, ck, prov, loss = start()
    sets = data(root)
    cache = Cache(model)
    info = dict(
        start=begin,
        command=sys.argv,
        checkpoint=prov["sha256"]["checkpoint"],
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        bonito=subprocess.check_output(
            ["git", "-C", "src/bonito", "rev-parse", "HEAD"], text=True
        ).strip(),
        gpu=torch.cuda.get_device_name(0),
        device=os.environ["CUDA_VISIBLE_DEVICES"],
        python=sys.version,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        sequence_validation_ids=signature([x.record.read_id for x in sets[3]]),
        n=list(map(len, sets)),
        trainable=model.parameter_counts(),
        schema=prov["manifest_schema"],
        source=digest(root / "lock.json"),
        pilot=digest(root / "pilot.json"),
        design=CFG,
        script=digest(__file__),
    )
    records = []
    refs = {}
    for seed in CFG["seeds"]:
        cache.reset_positions()
        for arm in CFG["arms"]:
            name = f"{seed}_{arm}"
            folder = dest / name
            if not folder.exists():
                payload, logs, moves, rows = train_one(
                    model, ck, loss, sets, cache, seed, arm, records
                )
                payload.update(
                    source=info["checkpoint"],
                    schema=info["schema"],
                    git=info["git"],
                    bonito=info["bonito"],
                )
                folder.mkdir()
                write(folder / "epochs.tsv", logs)
                write(folder / "validation.tsv", rows)
                if arm == "B":
                    write(folder / "layouts.tsv", moves)
                with (folder / "endpoint.pt").open("xb") as f:
                    torch.save(payload, f)
                del payload
                meta = {
                    **info,
                    "end": now(),
                    "epochs": logs,
                    "peak": torch.cuda.max_memory_allocated(),
                    "files": {p.name: digest(p) for p in folder.iterdir()},
                }
                with (folder / "record.json").open("x") as f:
                    json.dump(meta, f, indent=2)
                print(
                    now(),
                    "saved",
                    name,
                    "validation",
                    logs[-1]["val_mae"],
                    logs[-1]["val_within10"],
                    flush=True,
                )
            meta = read(folder / "record.json")
            for key in [
                "checkpoint",
                "script",
                "pilot",
                "source",
                "sequence_validation_ids",
            ]:
                assert meta[key] == info[key]
            for key, sha in meta["files"].items():
                assert digest(folder / key) == sha
            refs[name] = digest(folder / "record.json")
            records.extend(meta["epochs"])
            verify(records)
    assert (
        len(records) == 40
        and sum(r["step"] for r in records if r["epoch"] == 2) == 8960
    )
    write(dest / "epochs.tsv", records)
    info.update(end=now(), records=refs, table=digest(dest / "epochs.tsv"))
    with (dest / "completed.json").open("x") as f:
        json.dump(info, f, indent=2)
    print(now(), "training finished", flush=True)


if __name__ == "__main__":
    main()

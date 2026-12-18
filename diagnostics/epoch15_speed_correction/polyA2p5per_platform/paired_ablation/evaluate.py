"""Replay the locked endpoint panel on held-out and mechanism reads only."""

import copy
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from collect import check_output, now, source_dirs
from intervention import prefix, speeds, start
from locked import digest, read
from paired_data import CFG, HERE, signature
from position_probe import GRID, indices, offsets, placed
from replay import DEVICE
from run_frozen import read_signal

POSITIONS = (*GRID, "one", "forty")
FIELDS = (
    "original",
    "half",
    "status",
    "gate",
    "rate",
    "g0",
    "g1",
    "g2",
    "r0",
    "r1",
    "r2",
    "ma_g",
    "ma_r",
    "gate_nt",
    "rate_nt",
)
RUNS = ["zero"] + [f"{seed}_{arm}" for seed in CFG["seeds"] for arm in CFG["arms"]]


def load_panel(root, model, ck, prov):
    """Reuse only the exact frozen modules, loading every trainable tensor per arm."""
    path = root / "runs"
    done = read(path / "completed.json")
    assert done["design"] == CFG and done["checkpoint"] == prov["sha256"]["checkpoint"]
    assert done["script"] == digest(HERE / "train_paired.py")
    assert done["source"] == digest(root / "lock.json") and done["pilot"] == digest(
        root / "pilot.json"
    )
    assert len(done["records"]) == 20
    keys = {key for key, x in model.named_parameters() if x.requires_grad}
    enc = model.basecaller.encoder
    model.eval()
    modules = dict(
        last=enc.transformer_encoder[-1],
        location=model.location_head,
        length=model.length_head,
    )
    names = dict(
        last="multitask.basecaller.encoder.transformer_encoder.17.",
        location="multitask.location_head.",
        length="multitask.length_head.",
    )
    panel = [SimpleNamespace(**modules)]
    for run in RUNS[1:]:
        folder = path / run
        assert digest(folder / "record.json") == done["records"][run]
        meta = read(folder / "record.json")
        assert digest(folder / "endpoint.pt") == meta["files"]["endpoint.pt"]
        cp = torch.load(folder / "endpoint.pt", map_location="cpu", weights_only=False)
        assert f"{cp['random_seed']}_{cp['arm']}" == run and cp["global_step"] == 448
        assert (
            cp["epoch"] == 2
            and cp["source"] == done["checkpoint"]
            and cp["design"] == CFG
        )
        states = cp["trainable_state"]
        assert set(states) == keys
        pieces = {}
        used = set()
        for part, mod in modules.items():
            net = copy.deepcopy(mod).eval()
            weights = {}
            for key in mod.state_dict():
                full = names[part] + key
                weights[key] = states.get(full, ck["model_state_dict"][full])
                if full in states:
                    used.add(full)
            net.load_state_dict(weights, strict=True)
            pieces[part] = net
        assert used == keys
        panel.append(SimpleNamespace(**pieces))
    return panel


def single(tail, h, upsample, mask, raw, half, reference=None, verify=False):
    """Keep the full token sequence and report the integral before status decoding."""
    feat = upsample(tail.last(h))
    location = tail.location(feat, mask)
    length = tail.length(
        feat, mask, s_local=raw, location_status_logits=location.status_logits
    )
    g, r = length.frame_poly_prob, length.frame_rate
    valid = ~mask
    total = (g * r * valid).sum(1)
    status = (location.status_logits + length.status_logits).argmax(-1)
    if reference is not None:
        assert torch.equal(reference.feature_padding_mask, mask)
        assert torch.equal(reference.length.frame_poly_prob, g)
        assert torch.equal(reference.length.frame_rate, r)
        assert torch.equal(reference.length.length_nt, length.length_nt)
        assert torch.equal(reference.location.status_logits, location.status_logits)
        assert torch.equal(reference.length.status_logits, length.status_logits)
    if verify:
        assert torch.equal(length.valid_mask, valid)
        assert torch.equal(length.length_nt, 6 / raw * total)
        check = tail.length(
            feat, mask, s_local=half, location_status_logits=location.status_logits
        )
        assert torch.equal(check.length_nt, 6 / half * total)
        assert torch.equal(check.frame_poly_prob, g) and torch.equal(
            check.frame_rate, r
        )
        assert torch.equal(check.status_logits, length.status_logits)
    return (
        torch.stack((length.length_nt, 6 / half * total, status.float()), dim=1),
        g,
        r,
    )


def describe(panel, at, count, cache, raw):
    """Compute per-read aligned thirds and gate/rate effects versus original layout."""
    totals, gate, rate = [torch.stack(x, 0) for x in zip(*panel, strict=True)]
    # Float32 tensors [model, read, frame]. Positions are counted in head frames.
    time = torch.arange(gate.shape[-1], device=gate.device)[None]
    valid = time < count[:, None]
    ix = (time + at[:, None]).clamp_max(gate.shape[-1] - 1)
    take = ix[None].expand_as(gate)
    g = gate.gather(-1, take)
    r = rate.gather(-1, take)
    g0, r0 = (g, r) if cache is None else cache
    out = [totals]

    def mean(z, m):
        """Average within this read, not weighted by its duration."""
        return (z * m).sum(-1) / m.sum(-1).clamp_min(1)

    split1 = ((count + 2) // 3)[:, None]
    split2 = ((2 * count + 2) // 3)[:, None]
    thirds = [
        valid & (time < split1),
        valid & (time >= split1) & (time < split2),
        valid & (time >= split2),
    ]
    for x in [
        mean(g, valid),
        mean(r, valid),
        *[mean(z, m) for z in (g, r) for m in thirds],
        mean((g - g0).abs(), valid),
        mean((r - r0).abs(), valid),
        (valid * (g - g0) * (r + r0)).sum(-1) * 3 / raw,
        (valid * (r - r0) * (g + g0)).sum(-1) * 3 / raw,
    ]:
        out.append(x.unsqueeze(-1))
    return torch.cat(out, -1), (g, r)


def read_cohort(src, pod, prov):
    """Keep selection fixed including failures and check POD5 fingerprints."""
    meta = read(src / "holdout.json")
    assert meta["evidence"] == digest(src / "evidence.tsv")
    rows = pd.read_csv(src / "evidence.tsv", sep="\t", float_precision="round_trip")
    assert rows.read_id.is_unique and "nominal_length_nt" not in rows
    valid = rows[rows.timing.eq("ok")].copy()
    assert valid.raw_samples.between(1, 12000).all()
    return rows, valid, read_signal(valid, pod, prov, meta)


@torch.no_grad()
def batch_predictions(model, panel, x, s, check):
    """Keep every real sample, original zero-padding and full attention."""
    width = CFG["width"]
    lengths = [len(v) for v in x]
    plan = offsets(lengths, width)
    n = torch.tensor(lengths, device=DEVICE)
    count = (n + 5) // 6
    raw, half = torch.tensor(
        [speeds(v) for v in s], device=DEVICE, dtype=torch.float32
    ).T.contiguous()
    ref = None
    batch = []
    for name in POSITIONS:
        signal = placed(x, plan[name], width, DEVICE)
        token = torch.as_tensor(plan[name], device=DEVICE)
        h = prefix(model, signal)
        _, valid = indices(2 * token, 2000, count)
        native = None
        if name == "left" and check:
            pad = torch.arange(width, device=DEVICE)[None] >= n[:, None]
            native = model.forward_poly(signal, pad, s_local=raw)
        values = [
            single(
                tail,
                h,
                model.basecaller.encoder.upsample,
                ~valid,
                raw,
                half,
                native if j == 0 else None,
                verify=native is not None,
            )
            for j, tail in enumerate(panel)
        ]
        compact, current = describe(values, token * 2, count, ref, raw)
        if ref is None:
            ref = current
        batch.append(compact)
    arr = torch.stack(batch, 2).cpu().numpy()
    assert np.isfinite(arr).all()
    assert (
        np.max(
            np.abs(
                arr[:, :, :, 0] - arr[:, :, :1, 0] - arr[:, :, :, -2] - arr[:, :, :, -1]
            )
        )
        < 0.002
    )
    return arr


def evaluate(src, root, label, model, panel, prov):
    """Write sealed shards, permitting restart only with an identical model panel."""
    out = check_output(root / label)
    out.mkdir(exist_ok=True)
    _, _, pod, _ = source_dirs()
    rows, valid, signals = read_cohort(src, pod, prov)
    assert set(rows.file) == ({13} if label == "final" else {7, 9, 11})
    forbidden = {
        r.read_id for r in pd.read_csv(root / "selection.tsv", sep="\t").itertuples()
    }
    assert forbidden.isdisjoint(rows.read_id)
    stamp = dict(
        code=digest(__file__),
        inference=digest(HERE / "intervention.py"),
        panel=digest(root / "runs/completed.json"),
        source=digest(src / "holdout.json"),
        positions=POSITIONS,
        fields=FIELDS,
        runs=RUNS,
        ids=signature(valid.read_id.tolist()),
        protocol=digest(HERE / "design.json"),
    )
    token = signature(stamp)
    if (out / "complete.json").exists():
        assert read(out / "complete.json")["token"] == token
        return
    begin = now()
    paths = {}
    for left in range(0, len(valid), 80):
        ids = valid.read_id.iloc[left : left + 80].tolist()
        path = out / f"batch_{left:04}.npz"
        if not path.exists():
            parts = []
            for offset in range(left, left + len(ids), 8):
                block = valid.iloc[offset : min(offset + 8, left + len(ids))]
                parts.append(
                    batch_predictions(
                        model,
                        panel,
                        [signals[v] for v in block.read_id],
                        block.s_local.tolist(),
                        offset == left,
                    )
                )
            values = np.concatenate(parts, 1)
            with path.open("xb") as stream:
                np.savez_compressed(
                    stream, uid=np.array(ids), values=values, token=token
                )
        with np.load(path, allow_pickle=False) as data:
            assert data["uid"].tolist() == ids and str(data["token"]) == token
            assert data["values"].shape == (
                len(RUNS),
                len(ids),
                len(POSITIONS),
                len(FIELDS),
            )
        paths[path.name] = digest(path)
        print(now(), label, left + len(ids), len(valid), flush=True)
    with (out / "complete.json").open("x") as f:
        json.dump(
            dict(
                **stamp,
                token=token,
                command=sys.argv,
                gpu=torch.cuda.get_device_name(0),
                device=os.environ["CUDA_VISIBLE_DEVICES"],
                python=sys.version,
                torch=torch.__version__,
                cuda=torch.version.cuda,
                start=begin,
                end=now(),
                tables=paths,
                n=len(rows),
                valid=len(valid),
                peak=torch.cuda.max_memory_allocated(),
            ),
            f,
            indent=2,
        )


def main():
    """Score all endpoints in lockstep before looking at test labels."""
    root, prior = [check_output(Path(p)) for p in sys.argv[1:3]]
    model, ck, prov, _ = start()
    panel = load_panel(root, model, ck, prov)
    del ck
    print(now(), "endpoint count", len(panel), flush=True)
    for src, name in [(root / "reserve", "final"), (prior, "review")]:
        evaluate(src, root, name, model, panel, prov)


if __name__ == "__main__":
    main()

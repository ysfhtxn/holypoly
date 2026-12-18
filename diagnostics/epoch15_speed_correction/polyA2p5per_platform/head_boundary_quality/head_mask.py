"""Isolate head masking from re-encoding, without any weak-label access."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from collect import ARCHIVE, check_output, now, source_dirs, write
from endpoint import OFFSETS, eligible, windows
from holdout import LOCK
from locked import digest, read
from replay import load_model
from run_frozen import read_signal

HERE = Path(__file__).resolve().parent


def radius_frames(head):
    """Calculate the temporal radius of the loaded symmetric unit-stride TCN."""
    radius = 0
    for block in head.blocks:
        for conv in (block.conv1, block.conv2):
            assert conv.stride == (1,) and conv.kernel_size[0] % 2
            pad = (conv.kernel_size[0] // 2) * conv.dilation[0]
            assert conv.padding == (pad,)
            radius += pad
    return radius


def boundary_mask(padding, shift, side):
    """Add True padding to one side of prefix-valid [B,T] masks without shifting."""
    count = (~padding).sum(1, keepdim=True)
    t = torch.arange(padding.shape[1], device=padding.device)[None, :]
    if side not in ("end", "front") or shift <= 0 or (count <= shift).any():
        raise ValueError("invalid cut")
    if not torch.equal(padding, t >= count):
        raise ValueError("input was not right-padded")
    return padding | ((t >= count - shift) if side == "end" else (t < shift))


def encode(model, raw, speed, width):
    """Return full-width normalized features with the original raw padding policy."""
    batch = np.zeros((len(raw), 1, width), dtype=np.float32)
    mask = np.ones((len(raw), width), dtype=bool)
    for j, x in enumerate(raw):
        batch[j, 0, : len(x)] = x
        mask[j, : len(x)] = False
    return model.forward_poly(
        torch.from_numpy(batch).to(speed.device),
        torch.from_numpy(mask).to(speed.device),
        s_local=speed,
    )


def stacked(result):
    """Return [B,T,2] unmodified per-frame gate and rate in double precision."""
    return (
        torch.stack((result.frame_poly_prob, result.frame_rate), -1)
        .cpu()
        .numpy()
        .astype(float)
    )


def effects(item, side, shift, stride, radius, base, masked, rerun, cosine):
    """Split mass loss and inspect disjoint distance bins on genuine retained frames."""
    n = len(base)
    first = shift if side == "front" else 0
    last = n if side == "front" else n - shift
    scale = stride / np.clip(item.s_local, 4, 60)
    key = dict(read_id=item.read_id, side=side, shift=shift)
    retained = slice(first, last)
    triplet = np.stack((base[retained], masked[retained], rerun[: n - shift]))
    mass = triplet.prod(axis=2) * scale
    assert len(cosine) == mass.shape[1]
    totals = mass.sum(1)
    original = base.prod(1).sum() * scale
    whole = dict(
        **key,
        original=original,
        removed=original - totals[0],
        head_change=totals[1] - totals[0],
        reencode_change=totals[2] - totals[1],
        common_change=totals[2] - totals[0],
        net=totals[2] - original,
        masked_nt=totals[1],
        new_nt=totals[2],
    )
    distance = np.arange(last - first)
    if side == "end":
        distance = distance[::-1]
    spans = {
        "first10": distance < 10,
        "10_to_radius": (distance >= 10) & (distance < radius),
        "outside": distance >= radius,
        "next20": (distance >= radius) & (distance < radius + 20),
    }
    for offset in OFFSETS:
        matched = windows(item, stride, shift, offset)
        if matched:
            spans[f"w{offset}"] = matched[side]
    rows = []
    for name, region in spans.items():
        arr = triplet[:, region]
        weights = mass[:, region]
        assert arr.shape[1] > 0
        entry = dict(
            **key, zone=name, frames=arr.shape[1], cosine_loss=cosine[region].mean()
        )
        for j, tag in enumerate(["base", "head", "full"]):
            entry.update(
                {
                    tag + "_gate": arr[j, :, 0].mean(),
                    tag + "_rate": arr[j, :, 1].mean(),
                    tag + "_nt": weights[j].sum(),
                }
            )
        for j, tag in [(1, "head"), (2, "full")]:
            abs_diff = np.abs(arr[j] - arr[0])
            entry.update(
                {
                    tag + "_gate_max": abs_diff[:, 0].max(),
                    tag + "_gate_abs": abs_diff[:, 0].mean(),
                    tag + "_rate_max": abs_diff[:, 1].max(),
                }
            )
        rows.append(entry)
    return whole, rows


@torch.no_grad()
def experiment(model, d, signals, width, stride, radius):
    """Share the exact uncut feature tensor between the original and both head cuts."""
    mass, details = [], []
    step = LOCK["gate_batch"]
    for start in range(0, len(d), step):
        rows = list(d.iloc[start : start + step].itertuples())
        x = [signals[row.read_id] for row in rows]
        s = torch.tensor(
            [r.s_local for r in rows], device="cuda:0", dtype=torch.float32
        )
        pred = encode(model, x, s, width)
        features = pred.encoder_features
        frozen = features.clone()
        pad = pred.feature_padding_mask
        base = stacked(pred.length)
        counts = (~pad).sum(1).tolist()
        args = dict(s_local=s, location_status_logits=pred.location.status_logits)
        control = model.length_head(features, pad, **args)
        assert np.array_equal(stacked(control), base)
        assert torch.equal(control.length_nt, pred.length.length_nt)
        for shift in LOCK["shift_frames"]:
            for side in ["front", "end"]:
                mask = boundary_mask(pad, shift, side)
                changed = model.length_head(features, mask, **args)
                assert torch.equal(features, frozen) and torch.equal(
                    changed.valid_mask, ~mask
                )
                trimmed = [
                    v[shift * stride :] if side == "front" else v[: -shift * stride]
                    for v in x
                ]
                full = encode(model, trimmed, s, width)
                assert torch.equal((~full.feature_padding_mask).sum(1), (~mask).sum(1))
                head_arr, full_arr = stacked(changed), stacked(full.length)
                offset = shift if side == "front" else 0
                sim = 1 - torch.nn.functional.cosine_similarity(
                    features[:, offset : offset + features.size(1) - shift],
                    full.encoder_features[:, : features.size(1) - shift],
                    dim=2,
                )
                sim = sim.cpu().numpy()
                for i, (r, n) in enumerate(zip(rows, counts, strict=True)):
                    assert n == (r.raw_samples + stride - 1) // stride
                    whole, regions = effects(
                        r,
                        side,
                        shift,
                        stride,
                        radius,
                        base[i, :n],
                        head_arr[i, :n],
                        full_arr[i, : n - shift],
                        sim[i, : n - shift],
                    )
                    assert (
                        abs(whole["new_nt"] - full.length.length_nt[i].item()) < 0.001
                    )
                    assert abs(whole["masked_nt"] - changed.length_nt[i].item()) < 0.001
                    mass.append(whole)
                    details.extend(regions)
        if start % 80 == 0:
            print(now(), start, features.shape, flush=True)
    return pd.DataFrame(mass), pd.DataFrame(details), list(features.shape[1:])


def main():
    """Record measurements externally and cross-check against the prior model pass."""
    start = now()
    src, dest = map(lambda s: check_output(Path(s)), sys.argv[1:3])
    assert not dest.exists()
    meta = read(src / "holdout.json")
    prior = read(src / "02.json")
    assert meta["config"] == LOCK and meta["evidence"] == digest(src / "evidence.tsv")
    assert prior["hashes"]["endpoint.tsv"] == digest(src / "endpoint.tsv")
    _, _, pod, prov = source_dirs()
    assert prior["checkpoint"] == prov["sha256"]["checkpoint"] and prov["epoch"] == 15
    assert torch.cuda.device_count() == 1
    props = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(
        LOCK["gpu_cap_gib"] * 1024**3 / props.total_memory, 0
    )
    model, ck, _ = load_model(ARCHIVE)
    del ck
    model.requires_grad_(False).eval()
    assert model.parameter_counts()["trainable"] == 0 and prov["scalars"]["b_exit"] == 0
    width = prov["joint_config"]["chunk_size_samples"]
    stride = prov["head"]["poly_stride"]
    radius = radius_frames(model.length_head)
    d = pd.read_csv(src / "evidence.tsv", sep="\t", float_precision="round_trip")
    old = pd.read_csv(src / "endpoint.tsv", sep="\t")
    selected = d[d.apply(lambda r: eligible(r, stride, width), axis=1)]
    assert len(selected) == 242 and set(old.read_id) == set(selected.read_id)
    assert "nominal_length_nt" not in selected and stride == 6
    signals = read_signal(selected, pod, prov, meta)
    totals, zones, shape = experiment(model, selected, signals, width, stride, radius)
    matched = zones[zones.zone.str.startswith("w")].copy()
    matched["offset"] = matched.zone.str[1:].astype(int)
    compare = matched.merge(old, on=["read_id", "shift", "offset"], validate="m:1")
    assert len(compare) == len(matched) == 2 * len(old)
    errors = {}
    for key in ["gate", "rate", "nt"]:
        errors[key] = max(
            float((compare["base_" + key] - compare["reference_" + key]).abs().max()),
            float(
                (
                    compare["full_" + key]
                    - np.where(
                        compare.side.eq("end"),
                        compare["end_" + key],
                        compare["front_" + key],
                    )
                )
                .abs()
                .max()
            ),
        )
    print("archive max difference", errors, flush=True)
    info = dict(
        start=start,
        command=sys.argv,
        script=digest(__file__),
        protocol=digest(HERE / "PROTOCOL.md"),
        prior=digest(src / "02.json"),
        git=meta["git"],
        bonito=meta["bonito"],
        seed=prior["seed"],
        python=sys.version,
        gpu=props.name,
        device=os.environ["CUDA_VISIBLE_DEVICES"],
        torch=torch.__version__,
        cuda=torch.version.cuda,
        peak=torch.cuda.max_memory_allocated(),
        checkpoint=prior["checkpoint"],
        radius=radius,
        feature_shape=shape,
        errors=errors,
        stride=stride,
        n=len(selected),
    )
    dest.mkdir()
    for name, frame in [("mass", totals), ("zones", zones)]:
        write(dest / (name + ".tsv"), frame)
        info[name] = digest(dest / (name + ".tsv"))
    info["end"] = now()
    with (dest / "head.json").open("x") as f:
        json.dump(info, f, indent=2)


if __name__ == "__main__":
    main()

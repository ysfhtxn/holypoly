"""Move intact 2p5per candidates on the conv grid for paired inference."""

import json
import os
import subprocess
import sys
import tomllib
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from collect import ARCHIVE, check_output, now, source_dirs, write
from holdout import LOCK
from locked import digest, read
from replay import DEVICE, load_model
from run_frozen import read_signal

HERE = Path(__file__).resolve().parent
GRID = ("left", "q1", "center", "q3", "right")
MORE = ("one", "forty", "head_only", "conv_fixed")
STRIDE = 6
UP = 2
TOKEN = STRIDE * UP


def offsets(lengths, width):
    """Return integer Transformer-token offsets with fixed raw and head phase."""
    if width % TOKEN or min(lengths) < 1 or max(lengths) > width:
        raise ValueError("invalid candidate width")
    room = (width - np.asarray(lengths)) // TOKEN
    return {
        **{name: room * i // 4 for i, name in enumerate(GRID)},
        "one": np.minimum(room, 1),
        "forty": np.minimum(room, 40),
    }


def placed(signals, steps, width, device):
    """Write all original float32 samples once in a zero-filled [B,1,S] array."""
    batch = np.zeros((len(signals), 1, width), np.float32)
    for j, (signal, step) in enumerate(zip(signals, steps, strict=True)):
        start = step * TOKEN
        assert start >= 0 and start + len(signal) <= width
        batch[j, 0, start : start + len(signal)] = signal
        assert np.array_equal(signal, batch[j, 0, start : start + len(signal)])
    return torch.from_numpy(batch).to(device)


def indices(offset, size, counts):
    """Build [B,T] original indices and bool valid regions in placed coordinates."""
    relative = torch.arange(size, device=offset.device)[None] - offset[:, None]
    return relative.clamp(min=0), (relative >= 0) & (relative < counts[:, None])


def transplant(source, background, offset, counts):
    """Put left-aligned valid [B,T,C] vectors into a second fixed-width context."""
    idx, valid = indices(offset, source.shape[1], counts)
    selected = torch.gather(source, 1, idx.unsqueeze(-1).expand_as(source))
    return torch.where(valid.unsqueeze(-1), selected, background)


def align(x, offset, width):
    """Align signal-bearing frames to the same physical samples for all arms."""
    idx = offset[:, None] + torch.arange(width, device=x.device)[None]
    return x[
        torch.arange(len(x), device=x.device)[:, None], idx.clamp_max(x.size(1) - 1)
    ]


def compare_features(base, changed, steps, n, last):
    """Mean 1-cosine by read in real tokens, first/last 36 samples and interior."""
    size = min(base.size(1), last)
    left = base[:, :size]
    right = align(changed, steps, size)
    dist = 1 - torch.nn.functional.cosine_similarity(left, right, dim=-1)
    t = torch.arange(size, device=steps.device)[None]
    k = 6 if base.size(1) == 2000 else 3
    valid = t < n[:, None]
    regions = [
        valid,
        valid & (t < k),
        valid & (t >= n[:, None] - k),
        valid & (t >= k) & (t < n[:, None] - k),
    ]
    return torch.stack([(dist * m).sum(1) / m.sum(1) for m in regions], dim=-1)


def heads(model, features, offset, lengths, speed):
    """Use the actual model heads with a translated mask including the last frame."""
    _, valid = indices(offset * UP, features.shape[1], (lengths + STRIDE - 1) // STRIDE)
    return model.multitask._predict_poly(
        features, ~valid, lengths, None, s_local=speed, force_zero_exit_bias=False
    )


def frames(pred, steps, n):
    """Gather aligned gate and rate, preserving raw unrounded output for auditing."""
    y = pred.length
    assert torch.equal(y.valid_mask, ~pred.feature_padding_mask)
    fields = torch.stack((y.frame_poly_prob, y.frame_rate), dim=-1)
    arr = align(fields, steps * UP, n)
    status = (pred.location.status_logits + y.status_logits).argmax(-1)
    return (arr.cpu().numpy().astype(float), y.length_nt.tolist(), status.tolist())


def record(uid, arm, step, raw, speed, ref, alt, j):
    """Split the aligned integral change exactly, sharing interaction equally."""
    n = (raw + STRIDE - 1) // STRIDE
    g0, r0 = ref[0][j, :n].T
    g, r = alt[0][j, :n].T
    scale = STRIDE / np.clip(speed, 4, 60)
    delta_g = scale * ((g - g0) * (r + r0) * 0.5).sum()
    delta_r = scale * ((r - r0) * (g + g0) * 0.5).sum()
    nt = alt[1][j]
    diff = nt - ref[1][j]
    assert np.isfinite(nt) and abs(scale * (g * r).sum() - nt) < 0.001
    assert abs(delta_g + delta_r - diff) < 0.002
    result = dict(
        read_id=uid,
        arm=arm,
        offset_sample=step * TOKEN,
        n_frames=n,
        predicted_length_nt=nt,
        shared_status=alt[2][j],
        delta_nt=diff,
        gate=g.mean(),
        rate=r.mean(),
        dg=(g - g0).mean(),
        dr=(r - r0).mean(),
        abs_dg=abs(g - g0).mean(),
        abs_dr=abs(r - r0).mean(),
        max_dg=abs(g - g0).max(),
        max_dr=abs(r - r0).max(),
        gate_nt=delta_g,
        rate_nt=delta_r,
    )
    for i, region in enumerate(np.array_split(np.arange(n), 3)):
        result["dg" + str(i)] = (g - g0)[region].mean()
        result["dr" + str(i)] = (r - r0)[region].mean()
    return result


def inputs(src, dest, mode):
    """Lock the earlier 2p5per ID set without reading the labels or choosing by bias."""
    start = now()
    src, dest = check_output(src), check_output(dest)
    assert not dest.exists() and torch.cuda.device_count() == 1
    meta, history = read(src / "holdout.json"), read(src / "02.json")
    assert meta["config"] == LOCK and meta["evidence"] == digest(src / "evidence.tsv")
    assert LOCK["files"] == [7, 9, 11] and history["epoch"] == 15
    props = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(
        LOCK["gpu_cap_gib"] * 1024**3 / props.total_memory, 0
    )
    model, ck, prov = load_model(ARCHIVE)
    del ck
    model.requires_grad_(False).eval()
    assert prov["sha256"]["checkpoint"] == history["checkpoint"]
    assert model.parameter_counts()["trainable"] == 0 and prov["scalars"]["b_exit"] == 0
    cfg = tomllib.loads(Path(prov["files"]["model_config"]).read_text())["model"][
        "encoder"
    ]
    width = prov["joint_config"]["chunk_size_samples"]
    enc = model.basecaller.encoder
    layers = list(enc.transformer_encoder.children())
    stride = np.prod([c.get("stride", 1) for c in cfg["conv"]["sublayers"]])
    assert stride == TOKEN and enc.upsample.scale_factor == UP and width == 12000
    assert len(layers) == 18 and all(
        x.self_attn.attn_window == (127, 128) for x in layers
    )
    d = pd.read_csv(src / "evidence.tsv", sep="\t", float_precision="round_trip")
    assert len(d) == 2100 and d.read_id.is_unique and set(d.file) == {7, 9, 11}
    assert "nominal_length_nt" not in d and d.fs.eq(5000).all()
    assert (d.end - d.start).equals(d.raw_samples) and d.raw_samples.between(
        1, width
    ).all()
    assert d.timing.eq("ok").sum() == 2096
    _, _, pod, _ = source_dirs()
    info = dict(
        start=start,
        mode=mode,
        command=sys.argv,
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        bonito=subprocess.check_output(
            ["git", "-C", "src/bonito", "rev-parse", "HEAD"], text=True
        ).strip(),
        python=sys.version,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        gpu=props.name,
        device=os.environ["CUDA_VISIBLE_DEVICES"],
        seed=history["seed"],
        stride=STRIDE,
        token=TOKEN,
        up=UP,
        depth=len(layers),
        window=layers[0].self_attn.attn_window,
        width=width,
        epoch=15,
        source=digest(src / "holdout.json"),
        prior=digest(src / "02.json"),
        archive=digest(ARCHIVE / "provenance.json"),
        hashes=prov["sha256"],
        schema=prov["manifest_schema"],
        loss=prov["loss"],
        lambda_basecall=prov["joint_config"]["lambda_basecall"],
        protocol=digest(HERE / "PROTOCOL.md"),
        code=digest(__file__),
        dependencies={
            p: digest(Path(sys.modules[p].__file__))
            for p in ("run_frozen", "replay", "locked", "collect", "holdout")
        },
    )
    return model, d, pod, prov, meta, info


def save(dest, info, tables):
    """Seal read-level tables in a new directory under the verified external root."""
    dest.mkdir()
    info["tables"] = {}
    for name, data in tables.items():
        path = dest / (name + ".tsv")
        write(path, data)
        info["tables"][name] = digest(path)
    info.update(peak=torch.cuda.max_memory_allocated(), end=now())
    with (dest / "run.json").open("x") as f:
        json.dump(info, f, indent=2)
    print(now(), info["mode"], info["peak"], "complete", flush=True)


def capture(model, batch, lengths, speed):
    """Use unmodified production entry point, observing outputs with temporary hooks."""
    enc = model.basecaller.encoder
    features = []
    pad = torch.arange(batch.size(2), device=batch.device)[None] >= lengths[:, None]
    with ExitStack() as stack:
        for part in [enc.conv, *enc.transformer_encoder.children(), enc.upsample]:
            stack.enter_context(
                part.register_forward_hook(lambda _m, _x, y: features.append(y))
            )
        pred = model.forward_poly(batch, pad, s_local=speed)
    assert len(features) == 20 and features[0].shape[1:] == (1000, 512)
    assert features[-1].shape[1:] == (2000, 512)
    return pred, features


@torch.no_grad()
def main():
    """Run paired translations, convolution replacement and head-only control."""
    src, dest = [check_output(Path(p)) for p in sys.argv[1:3]]
    model, d, pod, prov, meta, info = inputs(src, dest, "positions")
    valid = d[d.timing.eq("ok")]
    signals = read_signal(valid, pod, prov, meta)
    enc = model.basecaller.encoder
    results, distances = [], []
    width, bs = info["width"], LOCK["gate_batch"]
    for start in range(0, len(valid), bs):
        rows = list(valid.iloc[start : start + bs].itertuples())
        x = [signals[r.read_id] for r in rows]
        sizes = [len(signal) for signal in x]
        lengths = torch.tensor(sizes, device=DEVICE)
        count = (lengths + TOKEN - 1) // TOKEN
        speed = torch.tensor(
            [r.s_local for r in rows], device=DEVICE, dtype=torch.float32
        )
        plan = offsets(sizes, width)
        max_frames = (max(sizes) + STRIDE - 1) // STRIDE
        middle = None
        for arm in (*GRID, *MORE):
            shift = plan.get(arm, plan["center"])
            steps = torch.as_tensor(shift, device=DEVICE)
            if arm == "left":
                batch = placed(x, shift, width, DEVICE)
                pred, base = capture(model, batch, lengths, speed)
                replay = heads(model, base[-1], steps, lengths, speed)
                assert torch.equal(replay.length.length_nt, pred.length.length_nt)
                assert torch.equal(
                    replay.length.frame_poly_prob, pred.length.frame_poly_prob
                )
                assert torch.equal(replay.length.frame_rate, pred.length.frame_rate)
            elif arm == "head_only":
                changed = transplant(
                    base[-1],
                    torch.zeros_like(base[-1]),
                    steps * UP,
                    (lengths + STRIDE - 1) // STRIDE,
                )
                pred = heads(model, changed, steps, lengths, speed)
            else:
                if arm == "conv_fixed":
                    assert middle is not None
                    feat = transplant(base[0], middle, steps, count)
                else:
                    feat = enc.conv(placed(x, shift, width, DEVICE))
                    if arm == "center":
                        middle = feat
                compare = arm in ("center", "right")
                if compare:
                    distances_batch = [
                        compare_features(
                            base[0], feat, steps, count, (max_frames + 1) // 2
                        )
                    ]
                for k, layer in enumerate(enc.transformer_encoder.children(), 1):
                    feat = layer(feat)
                    if compare:
                        distances_batch.append(
                            compare_features(
                                base[k], feat, steps, count, (max_frames + 1) // 2
                            )
                        )
                up = enc.upsample(feat)
                if compare:
                    distances_batch.append(
                        compare_features(
                            base[-1],
                            up,
                            steps * UP,
                            (lengths + STRIDE - 1) // STRIDE,
                            max_frames,
                        )
                    )
                    values = torch.stack(distances_batch).cpu().numpy()
                    for k, matrix in enumerate(values):
                        for j, r in enumerate(rows):
                            distances.append(
                                dict(
                                    read_id=r.read_id,
                                    arm=arm,
                                    layer=k,
                                    cosine=matrix[j, 0],
                                    front=matrix[j, 1],
                                    back=matrix[j, 2],
                                    inner=matrix[j, 3],
                                )
                            )
                pred = heads(model, up, steps, lengths, speed)
            assert torch.equal(
                pred.length.valid_mask.sum(1), (lengths + STRIDE - 1) // STRIDE
            )
            output = frames(pred, steps, max_frames)
            if arm == "left":
                ref = output
            for j, r in enumerate(rows):
                results.append(
                    record(
                        r.read_id, arm, shift[j], sizes[j], r.s_local, ref, output, j
                    )
                )
        if start % 100 == 0:
            print(now(), start + len(rows), "of", len(valid), flush=True)
    cohort = d[
        ["read_id", "file", "start", "end", "raw_samples", "timing", "s_local"]
    ].copy()
    cohort["status"] = np.where(d.timing.eq("ok"), "ok", "failure")
    cohort["failure_reason"] = d.timing.where(d.timing.ne("ok"), "")
    info.update(n=len(d), n_valid=len(valid), arms=[*GRID, *MORE], batch=bs)
    save(dest, info, dict(cohort=cohort, paired=results, layers=distances))


if __name__ == "__main__":
    main()

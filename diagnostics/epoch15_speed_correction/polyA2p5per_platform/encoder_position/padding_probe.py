"""Isolate rotary origin, padding keys and layerwise context in a locked subset."""

import hashlib
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import torch
from collect import check_output, now
from holdout import LOCK
from locked import digest
from position_probe import (
    DEVICE,
    HERE,
    STRIDE,
    TOKEN,
    capture,
    frames,
    heads,
    inputs,
    offsets,
    placed,
    record,
    save,
    transplant,
)
from run_frozen import read_signal


def choose(d):
    """Preselect a file-balanced random panel and all legacy long reads."""
    ok = d.loc[d.timing.eq("ok")].copy()
    order = ok.read_id.map(
        lambda uid: hashlib.sha256(f"{LOCK['seed']}/{uid}".encode()).hexdigest()
    )
    drawn = ok.assign(rank=order).sort_values("rank").groupby("file").head(72)
    ok["random_panel"] = ok.read_id.isin(drawn.read_id)
    return ok.loc[ok.random_panel | ok.is_long.eq(True)]


def key_rule(start, count, window):
    """Keep all valid-local interactions, isolate every invalid query at itself."""

    def rule(b, h, q, kv):
        good_q = (q >= start[b]) & (q < start[b] + count[b])
        good_k = (kv >= start[b]) & (kv < start[b] + count[b])
        local = (kv >= q - window[0]) & (kv <= q + window[1])
        return (good_q & good_k & local) | (~good_q & (q == kv))

    return rule


@contextmanager
def pad_control(layers, steps, counts):
    """Temporarily constrain self-attention keys without changing any weights."""
    with ExitStack() as stack:
        for layer in layers:
            attn = layer.self_attn
            rule = key_rule(steps, counts, attn.attn_window)
            stack.enter_context(patch.object(attn, "mask_mod", rule))
        yield


@contextmanager
def rope_control(layers, delta):
    """Offset rotary coordinates only, dropping dummy QKV rows before attention."""

    def extend(module, args):
        (x,) = args
        zeros = x.new_zeros((x.shape[0], delta, *x.shape[2:]))
        return (torch.cat((zeros, x), 1),)

    def trim(module, args, out):
        return out[:, delta:].contiguous()

    with ExitStack() as stack:
        for layer in layers:
            rotary = layer.self_attn.rotary_emb
            stack.enter_context(rotary.register_forward_pre_hook(extend))
            stack.enter_context(rotary.register_forward_hook(trim))
        yield


def finish(enc, feature, layers):
    """Apply the original remaining blocks, preserving every token and padding."""
    for layer in layers:
        feature = layer(feature)
    return enc.upsample(feature)


def block(model, enc, layers, rows, signals, width):
    """Run the full set of paired interventions for one fixed batch."""
    results = []
    x = [signals[r.read_id] for r in rows]
    sizes = [len(v) for v in x]
    lengths = torch.tensor(sizes, device=DEVICE)
    counts = (lengths + TOKEN - 1) // TOKEN
    speed = torch.tensor([r.s_local for r in rows], device=DEVICE, dtype=torch.float32)
    plan = offsets(sizes, width)
    n = (max(sizes) + STRIDE - 1) // STRIDE
    left = torch.tensor(plan["left"], device=DEVICE)
    steps = torch.tensor(plan["center"], device=DEVICE)
    original = placed(x, plan["left"], width, DEVICE)
    pred, base = capture(model, original, lengths, speed)
    ref = frames(pred, left, n)
    middle = [enc.conv(placed(x, plan["center"], width, DEVICE))]
    for block in layers:
        middle.append(block(middle[-1]))

    def export(name, feat, at_center):
        """Compare all arms to the unperturbed left placement."""
        offset = steps if at_center else left
        p = heads(model, feat, offset, lengths, speed)
        assert torch.equal(p.length.valid_mask.sum(1), (lengths + STRIDE - 1) // STRIDE)
        vals = frames(p, offset, n)
        raw_steps = plan["center" if at_center else "left"]
        for j, r in enumerate(rows):
            results.append(
                record(r.read_id, name, raw_steps[j], sizes[j], r.s_local, ref, vals, j)
            )

    export("left", base[-1], False)
    export("center", enc.upsample(middle[-1]), True)
    with rope_control(layers, 128):
        export("rope128", finish(enc, base[0], layers), False)
    with pad_control(layers, left, counts):
        export("left_masked", finish(enc, base[0], layers), False)
    with pad_control(layers, steps, counts):
        export("center_masked", finish(enc, middle[0], layers), True)
        fixed = transplant(base[0], middle[0], steps, counts)
        export("fixed_masked", finish(enc, fixed, layers), True)
    for k, bg in enumerate(middle):
        tokens = transplant(base[k], bg, steps, counts)
        export(f"restore{k}", finish(enc, tokens, layers[k:]), True)
    control = finish(enc, base[0], layers)
    assert torch.equal(control, base[-1])
    return results


@torch.no_grad()
def main():
    """Compare matched controls and activation replacements for intact signals."""
    src, dest = [check_output(Path(x)) for x in sys.argv[1:3]]
    model, d, pod, prov, meta, info = inputs(src, dest, "padding")
    panel = choose(d)
    assert len(panel) == 306 and panel.random_panel.sum() == 216
    signals = read_signal(panel, pod, prov, meta)
    enc = model.basecaller.encoder
    layers = list(enc.transformer_encoder.children())
    bs, width = LOCK["gate_batch"], info["width"]
    results = []
    for start in range(0, len(panel), bs):
        rows = list(panel.iloc[start : start + bs].itertuples())
        results.extend(block(model, enc, layers, rows, signals, width))
        if start % 40 == 0:
            print(now(), start + len(rows), "of", len(panel), flush=True)
    info.update(
        n=len(panel),
        random=216,
        seed_panel=LOCK["seed"],
        batch=bs,
        controls=digest(HERE / "CONTROLS.md"),
        driver=digest(__file__),
    )
    save(
        dest,
        info,
        dict(controls=results, panel=panel[["read_id", "random_panel", "is_long"]]),
    )


if __name__ == "__main__":
    main()

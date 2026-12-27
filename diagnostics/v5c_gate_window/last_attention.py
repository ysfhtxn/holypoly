"""Check reconstructed attention against native V mixing."""

from contextlib import ExitStack
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from cohort import NT, check
from insertions import GRID, observe
from repeat_probe import DONOR_FRAMES

PROBS = ["prefix_mass", "inserted_mass", "suffix_mass", "padding_mass"]
ATTN_FIELDS = [
    *PROBS,
    "future_mass",
    "abs_distance_tokens",
    "entropy",
    "reach_last_token",
    "max_mix_error",
    "gate_drop",
    "input_relative_change",
    "attention_relative_change",
]


def last_layer(model):
    """Get the actual last Bonito v5 Transformer block before upsampling."""
    return list(model.basecaller.encoder.transformer_encoder.children())[-1]


def captured(model, x, lengths, speed, need_qkv):
    """Capture [B,T,C] branches and rotated [B,T,3,H,D] only during this call."""
    layer = last_layer(model)
    memo = {}

    def grab(module, args, result):
        """Record both ends of the residual path."""
        memo.update(x=args[0], last=result)

    def attn(module, args, result):
        """Observe the attention contribution before the first RMSNorm."""
        memo["attn"] = result

    def ff(module, args, result):
        """Observe the positionwise contribution before the second RMSNorm."""
        memo["ff"] = result

    def rotate(module, args, result):
        """Use the same rotary embeddings as the native forward."""
        memo["qkv"] = result

    def mixed(module, args):
        """Record native attention before the output projection."""
        memo["mixed"] = args[0]

    with ExitStack() as stack:
        stack.enter_context(layer.register_forward_hook(grab))
        stack.enter_context(layer.self_attn.register_forward_hook(attn))
        stack.enter_context(layer.ff.register_forward_hook(ff))
        if need_qkv:
            stack.enter_context(
                layer.self_attn.rotary_emb.register_forward_hook(rotate)
            )
            stack.enter_context(
                layer.self_attn.out_proj.register_forward_pre_hook(mixed)
            )
        result = observe(model, x, lengths, speed)
    check(
        result.out.encoder_features.shape[1] == 2 * memo["x"].shape[1],
        "unexpected upsampling ratio",
    )
    return result, SimpleNamespace(**memo)


def attention_map(module, snap, cut, valid, added):
    """Use blocks of prefix queries to avoid retaining a full [B,H,T,T] map."""
    q, k, v = snap.qkv.permute(0, 2, 3, 1, 4).unbind(dim=1)
    batch, heads, width, channels = q.shape
    left, right = module.attn_window
    check(
        min(left, right) >= 0
        and heads == module.nhead
        and channels == module.head_dim
        and q.dtype == torch.float32
        and (cut > 0).all()
        and (cut + added <= valid).all()
        and (valid <= width).all(),
        "unexpected attention layout",
    )
    device = q.device
    actual = snap.mixed.reshape(batch, width, heads, channels).transpose(1, 2)
    mass = {k: torch.zeros((batch, heads), device=device) for k in ATTN_FIELDS[:7]}
    err = torch.zeros_like(mass["prefix_mass"])
    keys = torch.arange(width, device=device)[None, None, None, :]
    cut_t = torch.as_tensor(cut, device=device)[:, None, None, None]
    stop = torch.as_tensor(valid, device=device)[:, None, None, None]
    # Encoder self-attention uses the local window only. Do not mask padded keys.
    regions = (
        keys < cut_t,
        (keys >= cut_t) & (keys < cut_t + added),
        (keys >= cut_t + added) & (keys < stop),
        keys >= stop,
    )
    for start in range(0, int(cut.max()), 32):
        end = min(start + 32, int(cut.max()))
        query = torch.arange(start, end, device=device)[None, None, :, None]
        live = query < cut_t
        dist = keys - query
        logits = (q[:, :, start:end] @ k.transpose(-1, -2)) * (channels**-0.5)
        p = logits.masked_fill((dist < -left) | (dist > right), -torch.inf).softmax(-1)
        abs_err = ((p @ v) - actual[:, :, start:end]).abs() * live
        err = torch.maximum(err, abs_err.amax((2, 3)))
        p = p * live
        for name, mask in zip(PROBS, regions, strict=True):
            mass[name] += (p * mask).sum((2, 3))
        mass["future_mass"] += (p * (dist > 0)).sum((2, 3))
        mass["abs_distance_tokens"] += (p * dist.abs()).sum((2, 3))
        mass["entropy"] -= (p * torch.log(p.clamp_min(1e-30))).sum((2, 3))
    result = {k: (x / cut_t[:, :, 0, 0]).cpu().numpy() for k, x in mass.items()}
    result["max_mix_error"] = err.cpu().numpy()
    # Fraction of prefix queries whose allowed band includes the last valid key.
    reach = np.maximum(0, cut - np.maximum(0, valid - 1 - right)) / cut
    result["reach_last_token"] = np.repeat(reach[:, None], heads, axis=1)
    check(
        np.allclose(sum(result[k] for k in PROBS), 1, atol=1e-5, rtol=0)
        and np.isfinite(result["max_mix_error"]).all()
        and np.max(result["max_mix_error"]) < 0.002,
        f"attention reconstruction error {err.max().item():.6g}",
    )
    return result


def prefix_change(native, changed, counts):
    """Dimensionless relative L2 per read for the untouched input prefix."""
    mask = (
        torch.arange(native.shape[1], device=native.device)[None, :]
        < torch.as_tensor(counts, device=native.device)[:, None]
    )

    def norm(x):
        """Compute a flattened L2 norm restricted to this prefix."""
        return (x * mask[..., None]).flatten(1).norm(dim=1)

    return (norm(changed - native) / norm(native).clamp_min(1e-8)).cpu().numpy()


def attention_rows(model, rows, before, now, dose, observed, base):
    """Report attention by head and read for identical pre-insertion queries."""
    module = last_layer(model).self_attn
    cut = rows.center.to_numpy() // (2 * GRID)
    added = dose * DONOR_FRAMES // 2
    valid = (rows.valid_frames.to_numpy() + 1) // 2 + added
    result = attention_map(module, now, cut, valid, added)
    heads = module.nhead
    frame = pd.DataFrame({k: v.reshape(-1) for k, v in result.items()})
    delta = np.array(
        [
            (a[0][: 2 * c] - b[0][: 2 * c]).mean()
            for a, b, c in zip(base.frames, observed.frames, cut, strict=True)
        ]
    )
    return frame.assign(
        read_id=np.repeat(rows.index.to_numpy(), heads),
        nominal_length_nt=np.repeat(rows[NT].to_numpy(), heads),
        copies=dose,
        head=np.tile(np.arange(heads), len(rows)),
        gate_drop=np.repeat(delta, heads),
        input_relative_change=np.repeat(prefix_change(before.x, now.x, cut), heads),
        attention_relative_change=np.repeat(
            prefix_change(before.attn, now.attn, cut), heads
        ),
    )

"""Separate final Transformer branches and the internal Block 1 activation path."""

from types import SimpleNamespace

import numpy as np
import torch
from cohort import check
from insertions import GRID, comparison, unpack
from last_attention import last_layer, prefix_change

TRANSFORMER = ("attention", "ff", "attention_ff", "residual", "all")
BLOCK = ("norm1", "conv1", "gelu", "norm2", "conv2", "update", "state")
PATCH_FIELDS = [
    "predicted_nt",
    "unpatched_nt",
    "change_nt",
    "delta_marginal_response",
    "prefix_delta_nt",
    "recovered_prefix_nt",
    "inserted_nt",
    "response",
    "status_changed",
    "new_zero",
    "new_failure",
    "relative_change",
]


def heads(model, source, speed, features=None):
    """Read a supplied encoder output with both trained heads and the original mask."""
    mask = source.out.feature_padding_mask
    if features is None:
        features = source.out.encoder_features
    location = model.location_head(features, mask)
    length = model.length_head(
        features, mask, s_local=speed, location_status_logits=location.status_logits
    )
    return unpack(
        SimpleNamespace(location=location, length=length), (~mask).sum(1).cpu().numpy()
    )


def matches(result, reference):
    """Require exact status and a numerically close no-op readout."""
    check(
        np.allclose(result.values, reference.values, rtol=0, atol=0.001)
        and np.array_equal(result.calls, reference.calls),
        "no-op drift",
    )


def make_patch(before, after, sizes):
    """Replace [B,T,C] prefix values and retain every other extended activation."""
    check(
        before.shape == after.shape and max(sizes) <= before.shape[1],
        "patch shape mismatch",
    )
    take = (
        torch.arange(after.shape[1], device=after.device)[None, :]
        < torch.as_tensor(sizes, device=after.device)[:, None]
    )
    return torch.where(take[..., None], before, after)


def transformer(model, old, new, speed, changed, cuts):
    """Use the actual DeepNorm order. A changed attention branch flows into the FFN."""
    enc = model.basecaller.encoder
    layer = last_layer(model)
    n = cuts // (2 * GRID)
    check(
        (cuts % (2 * GRID) == 0).all() and enc.upsample.scale_factor == 2,
        "unpaired Transformer patch",
    )
    alpha = layer.deepnorm_alpha
    for name in ("none", *TRANSFORMER):

        def replace(original, current):
            """Patch just this residual addition."""
            return make_patch(original, current, n)

        attention = (
            replace(old.attn, new.attn)
            if name in ("attention", "attention_ff", "all")
            else new.attn
        )
        x = replace(old.x, new.x) if name in ("residual", "all") else new.x
        norm = layer.norm1(attention + x * alpha)
        ff = layer.ff(norm)
        if name in ("ff", "attention_ff", "all"):
            ff = replace(old.ff, ff)
        result = layer.norm2(ff + norm * alpha)
        features = enc.upsample(result)
        out = heads(model, changed, speed, features)
        if name == "none":
            check(
                torch.allclose(result, new.last, atol=1e-5, rtol=1e-5),
                "Transformer formula mismatch",
            )
            matches(out, changed)
        else:
            if name == "all":
                check(
                    torch.allclose(
                        result, replace(old.last, new.last), atol=1e-5, rtol=1e-5
                    ),
                    "final Transformer restoration failed",
                )
            yield name, out, prefix_change(new.last, result, n)


def block_modules(model):
    """Expose tensors on each side of the deterministic GELU and two convolutions."""
    block = model.length_head.blocks[0]
    check(
        not block.training and block.conv1.dilation == block.conv2.dilation == (1,),
        "expected first eval TCN block",
    )
    return dict(
        zip(
            BLOCK,
            (
                block.norm1,
                block.conv1,
                block.dropout1,
                block.norm2,
                block.conv2,
                block.dropout2,
                block,
            ),
            strict=True,
        )
    )


def block_path(model, base, changed, speed, cuts):
    """Restore one prefix activation at a time, keeping the changed residual input."""
    modules = block_modules(model)
    n = cuts // GRID

    def trace(view):
        """Capture [B,T,C] despite the conv1d [B,C,T] convention."""
        from contextlib import ExitStack

        saved = {}
        with ExitStack() as stack:
            for label, module in modules.items():

                def record(_m, _args, y, key=label):
                    """Keep the output on its native device."""
                    saved[key] = y.transpose(1, 2) if key.startswith("conv") else y

                stack.enter_context(module.register_forward_hook(record))
            matches(heads(model, view, speed), view)
        return saved

    old, new = trace(base), trace(changed)
    for name, module in modules.items():

        def swap(_m, _args, y, key=name):
            """Only the requested prefix is substituted."""
            conv = key.startswith("conv")
            val = make_patch(old[key], y.transpose(1, 2) if conv else y, n)
            return val.transpose(1, 2).contiguous() if conv else val

        with module.register_forward_hook(swap):
            result = heads(model, changed, speed)
        yield name, result, prefix_change(old[name], new[name], n)


def patch_rows(rows, base, changed, cuts, dose, baseline, variants):
    """Decompose the intervention and report status separately from raw length."""
    for name, current, relative in variants:
        result = comparison(rows, base, current, cuts, dose)
        yield result.assign(
            patch=name,
            unpatched_nt=changed.values,
            unpatched_response=baseline.response,
            change_nt=current.values - changed.values,
            recovered_prefix_nt=result.prefix_delta_nt - baseline.prefix_delta_nt,
            relative_change=relative,
            status_changed=current.calls != changed.calls,
        )

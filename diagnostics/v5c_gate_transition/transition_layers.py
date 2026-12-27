"""Patch retained tokens on a nested short/long input pair at one layer at a time."""

from contextlib import ExitStack

import numpy as np
import pandas as pd
import torch
from branch_tests import heads, matches
from cohort import NT, check
from insertions import GRID, observe
from window_metrics import ID

FIELDS = [
    "short_nt",
    "long_nt",
    "patched_nt",
    "retained_delta_nt",
    "restored_nt",
    "residual_abs_nt",
    "inserted_nt",
    "inserted_change_nt",
    "length_change_nt",
    "status_changed",
    "new_zero",
    "new_failure",
]


def stages(model):
    """Use the actual count of Transformer and TCN blocks, in execution order."""
    enc = model.basecaller.encoder
    layers = list(enc.transformer_encoder.children())
    check(len(layers) > 0 and enc.upsample.scale_factor == 2, "unexpected encoder")
    modules = {"conv": (enc.conv, 2)}
    for index in sorted({(len(layers) - 1) // 2, len(layers) - 1}):
        modules[f"transformer_{index + 1}"] = (layers[index], 2)
    modules["upsample"] = (enc.upsample, 1)
    modules["projection"] = (model.length_head.projection, 1)
    for i, block in enumerate(model.length_head.blocks):
        modules[f"block_{i + 1}"] = (block, 1)
    return modules


def splice(short, long, cuts, sizes, added, scale):
    """Copy common [B,T,C] activations, leaving inserted and padded positions alone."""
    check(
        short.shape == long.shape
        and short.ndim == 3
        and added % scale == 0
        and (cuts % scale == 0).all()
        and (cuts <= sizes).all(),
        "layer grid mismatch",
    )
    index = torch.arange(long.shape[1], device=long.device)[None, :]
    cut = torch.as_tensor(cuts // scale, device=long.device)[:, None]
    end = torch.as_tensor((sizes + scale - 1) // scale, device=long.device)[:, None]
    suffix = (index >= cut + added // scale) & (index < end + added // scale)
    source = torch.where(suffix, index - added // scale, index)
    aligned = short.gather(1, source[..., None].expand_as(long))
    return torch.where(((index < cut) | suffix)[..., None], aligned, long)


def components(obs, cuts, added, units):
    """Keep inserted mass and retained mass separate, in nt."""
    inside = []
    common = []
    for (g, r), cut, u in zip(obs.frames, cuts, units, strict=True):
        mass = g * r * u
        inside.append(mass[cut : cut + added].sum())
        common.append(mass[:cut].sum() + mass[cut + added :].sum())
    check(
        np.allclose(np.array(inside) + common, obs.values, atol=0.01, rtol=0),
        "patched mass drift",
    )
    return np.asarray(inside), np.asarray(common)


def patches(model, rows, speed, low, high):
    """Restore prefix and suffix together and rerun the downstream path."""
    x, n, cut = low
    y, m, _ = high
    added = int(m[0] - n[0])
    check(
        added > 0 and added % (2 * GRID) == 0 and np.all(m - n == added),
        "inconsistent expansion",
    )
    for i, k in enumerate(cut):
        check(
            np.array_equal(x[i, :k], y[i, :k])
            and np.array_equal(x[i, k : n[i]], y[i, k + added : m[i]]),
            "misaligned retention",
        )
    modules = stages(model)
    saved = {}
    with ExitStack() as stack:
        for name, (module, _) in modules.items():

            def keep(_module, _args, result, key=name):
                """Retain the inactive short-input activation."""
                saved[key] = result

            stack.enter_context(module.register_forward_hook(keep))
        old = observe(model, x, n, speed)
    new = observe(model, y, m, speed)
    matches(heads(model, new, speed), new)
    sizes = (n + GRID - 1) // GRID
    cuts = cut // GRID
    units = rows.nt_per_unit.to_numpy()
    baseline, retained = components(new, cuts, added // GRID, units)
    results = []
    for name in ("unpatched", *modules):
        if name == "unpatched":
            obs = new
        else:
            module, scale = modules[name]

            def change(_module, _args, result, key=name, stride=scale):
                """Replace the retained states only at the named stage."""
                return splice(saved[key], result, cuts, sizes, added // GRID, stride)

            with module.register_forward_hook(change):
                if name.startswith("block_") or name == "projection":
                    obs = heads(model, new, speed)
                else:
                    obs = observe(model, y, m, speed)
        inserted, current = components(obs, cuts, added // GRID, units)
        if name == next(reversed(modules)):
            check(
                np.allclose(current, old.values, atol=0.01, rtol=0)
                and np.allclose(inserted, baseline, atol=0.01, rtol=0),
                "final block alignment drift",
            )
        results.append(
            pd.DataFrame(
                {
                    ID: rows.index,
                    NT: rows[NT].to_numpy(),
                    "layer": name,
                    "cut_frame": cuts,
                    "short_nt": old.values,
                    "long_nt": new.values,
                    "patched_nt": obs.values,
                    "retained_delta_nt": current - old.values,
                    "restored_nt": current - retained,
                    "residual_abs_nt": abs(current - old.values),
                    "inserted_nt": inserted,
                    "inserted_change_nt": inserted - baseline,
                    "length_change_nt": obs.values - new.values,
                    "status_changed": obs.calls != new.calls,
                    "long_status": new.calls,
                    "new_status": obs.calls,
                    "new_zero": obs.calls == "zero_nt",
                    "new_failure": obs.calls == "failure",
                }
            )
        )
    return pd.concat(results, ignore_index=True)

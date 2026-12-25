"""Frozen interventions on aligned v5 activations, with native and prefix controls."""

import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
from cohort import NT, check, sha
from curves import frame_ms, summarize
from encoder_trace import PREFIX
from measures import save_table
from perturb import crop_heads
from replay import status


def check_encoder(trained, pretrained):
    """Verify identical frozen encoder weights and a changed final Transformer block."""
    import torch

    src = trained.basecaller.encoder
    dest = pretrained.basecaller.encoder
    names = list(dict(src.transformer_encoder.named_children()))
    check(
        names and names == list(dict(dest.transformer_encoder.named_children())),
        "different encoder depths",
    )
    a, b = src.state_dict(), dest.state_dict()
    check(a.keys() == b.keys(), "different encoder architecture")
    changed = [key for key in a if not torch.equal(a[key], b[key])]
    prefix = f"transformer_encoder.{names[-1]}."
    check(
        changed and all(key.startswith(prefix) for key in changed),
        f"expected only final Transformer weights to differ, found {changed[:4]}",
    )
    return changed


def pretrained_model(files, trained, plan, device):
    """Load the exact training initializer and keep both trained Poly heads fixed."""
    from bonito.util import load_model

    from holypoly.models.model import HolypolyModel

    for key, path in files.items():
        check(sha(path) == plan["hashes"][key], f"changed initializer {key}")
    weights = files["bonito_weights"]
    key = re.fullmatch(r"weights_(\d+)\.tar", weights.name)
    check(
        key and files["model_config"] == weights.parent / "config.toml",
        "incompatible Bonito initializer files",
    )
    caller = load_model(
        str(weights.parent),
        device=str(device),
        weights=key[1],
        half=False,
        compile=False,
    )
    other = HolypolyModel(caller, **plan["model_config"]).to(device)
    other.location_head.load_state_dict(trained.location_head.state_dict(), strict=True)
    other.length_head.load_state_dict(trained.length_head.state_dict(), strict=True)
    other.requires_grad_(False).eval()
    changed = check_encoder(trained, other)
    print("P3 verified", len(changed), "changed tensors, final Transformer only")
    return other


def measure(rows, out, plan):
    """Gather original-mask Gate mass and call status, including zeros and failures."""
    length = out.length
    mask = length.valid_mask
    gate = length.frame_poly_prob
    n = mask.sum(1).cpu().numpy()
    check(np.array_equal(n, rows.valid_frames), "candidate mask changed")
    frames = (gate * mask).sum(1).cpu().numpy().astype(float)
    pred = length.length_nt.cpu().numpy().astype(float)
    check(np.isfinite(pred).all() and np.isfinite(frames).all(), "invalid prediction")
    return dict(
        nt=pred,
        effective_ms=frames * frame_ms(plan),
        gate=frames / n,
        status=status(out),
    )


def paired(rows, base, current):
    """Pair two measurements of exactly the same original candidate interval."""
    data = rows[[NT, "label_source", "duration_band", "duration_ms", "s_local"]].copy()
    for key in current:
        data["native_" + key] = base[key]
        data[key] = current[key]
    for key in ("nt", "effective_ms", "gate"):
        data["delta_" + key] = data[key] - data["native_" + key]
    data["abs_delta_nt"] = data.delta_nt.abs()
    data["status_changed"] = data.status != data.native_status
    return data.reset_index()


def splice(shifted, native, offset, counts, previous=None):
    """Patch [B,T,C] candidate activations, preserving prefix and suffix context."""
    import torch

    check(
        shifted.shape == native.shape
        and shifted.ndim == 3
        and offset > 0
        and len(counts) == len(native)
        and min(counts) > 0
        and offset + max(counts) <= shifted.shape[1],
        "unaligned patch",
    )
    width = int(max(counts))
    section = slice(offset, offset + width)
    values = native[:, :width]
    if previous is not None:
        prior_shift, prior_native = previous
        check(
            prior_shift.shape == prior_native.shape == native.shape, "unaligned update"
        )
        values = prior_shift[:, section] + (values - prior_native[:, :width])
    keep = (
        torch.arange(width, device=native.device)[None, :]
        < torch.as_tensor(counts.copy(), device=native.device)[:, None]
    )
    result = shifted.clone()
    result[:, section] = torch.where(keep[..., None], values, shifted[:, section])
    return result


def patch_series(model, rows, plan, speed, native, base, control, before, after):
    """Replay the suffix after each patch. Include no-op and full recovery checks."""
    enc = model.basecaller.encoder
    blocks = list(enc.transformer_encoder.children())
    keys = [
        "conv",
        *[f"transformer_{i + 1:02d}" for i in range(len(blocks))],
        "upsample",
    ]
    check(
        list(before) == list(after) == keys and enc.upsample.scale_factor == 2,
        "unexpected Transformer trace",
    )
    stride = plan["model_config"]["poly_stride"]
    width = plan["settings"]["chunk_size_samples"]
    lengths = (rows.chunk_end_sample - rows.chunk_start_sample).to_numpy()
    gap = np.abs(control["nt"] - base["nt"])

    def finish(x, depth):
        """No CRF is needed for either head in these interventions."""
        if depth <= len(blocks):
            for block in blocks[depth:]:
                x = block(x)
            x = enc.upsample(x)
        result = crop_heads(
            model, SimpleNamespace(encoder_features=x), native, speed, PREFIX // stride
        )
        return measure(rows, result, plan)

    def verify(new, ref):
        """Require both an aligned length and unchanged status at control endpoints."""
        check(
            np.allclose(new["nt"], ref["nt"], rtol=0, atol=0.01)
            and np.allclose(new["gate"], ref["gate"], rtol=0, atol=1.0e-5)
            and np.array_equal(new["status"], ref["status"]),
            "patch control drift",
        )

    verify(finish(after["conv"], 0), control)
    tables = []
    for depth, name in enumerate(keys):
        step = stride if name == "upsample" else 2 * stride
        check(
            step * before[name].shape[1] == width and PREFIX % step == 0,
            "layer stride or phase mismatch",
        )
        counts = (lengths + step - 1) // step
        modes = ["state", "update"] if 0 < depth <= len(blocks) else ["state"]
        for mode in modes:
            previous = None
            if mode == "update":
                prev = keys[depth - 1]
                previous = (after[prev], before[prev])
            x = splice(after[name], before[name], PREFIX // step, counts, previous)
            current = finish(x, depth)
            if name == "upsample":
                verify(current, base)
            df = paired(rows, base, current)
            tables.append(
                df.assign(
                    depth=depth,
                    layer=name,
                    patch=mode,
                    unpatched_nt=control["nt"],
                    unpatched_abs_delta_nt=gap,
                    recovery_nt=gap - df.abs_delta_nt,
                    recovery_ms=np.abs(control["effective_ms"] - base["effective_ms"])
                    - df.delta_effective_ms.abs(),
                )
            )
    return pd.concat(tables, ignore_index=True)


def save_comparison(parts, stage, keys, fields, out):
    """Keep paired results for all lengths, then stratify by original duration."""
    df = pd.concat(parts, ignore_index=True)
    check(not df.duplicated(["read_id", *keys]).any(), f"duplicate {stage} contrasts")
    save_table(df, out / f"{stage}_reads.tsv")
    metrics = [
        "native_nt",
        "nt",
        "delta_nt",
        "abs_delta_nt",
        "native_effective_ms",
        "effective_ms",
        "delta_effective_ms",
        "gate",
        "delta_gate",
        "status_changed",
        *fields,
    ]
    for suffix, groups in [
        ("summary", [NT, *keys]),
        ("duration", [NT, "duration_band", *keys]),
    ]:
        result = summarize(df, groups, metrics)
        save_table(result, out / f"{stage}_{suffix}.tsv")
    print(stage, "paired rows", len(df), "reads", df.read_id.nunique())

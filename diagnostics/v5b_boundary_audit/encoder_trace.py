"""Frozen v5 activation comparisons at phase-aligned raw sample coordinates."""

from contextlib import ExitStack, contextmanager

import numpy as np
import pandas as pd
from cohort import NT, check
from interventions import streams
from matched import spatial, spatial_tables
from measures import save_table
from paired import cached_chunks, restore
from perturb import crop_heads, forward, native_forward, shift
from replay import status

OFFSETS = (96, 192, 384)
PREFIX = OFFSETS[-1]
BLOCK = OFFSETS[0]


@contextmanager
def capture(model, enabled):
    """Observe convolution output, each Transformer block and upsampling in order."""
    layers = {}
    with ExitStack() as stack:
        if enabled:
            enc = model.basecaller.encoder
            blocks = list(enc.transformer_encoder.children())
            check(len(blocks) > 0, "expected Bonito v5 Transformer blocks")
            sources = [
                ("conv", enc.conv),
                *[(f"transformer_{i + 1:02d}", m) for i, m in enumerate(blocks)],
                ("upsample", enc.upsample),
            ]
            for label, module in sources:

                def record(module, inputs, result, name=label):
                    """Hooks store references only for the current paired forward."""
                    check(
                        result.ndim == 3 and name not in layers, "bad activation layout"
                    )
                    layers[name] = result.detach()

                stack.callback(module.register_forward_hook(record).remove)
        yield layers


def layer_change(base, new, rows, offset, spec, width, stride):
    """Compare shared complete frames only, accounting for the pre-upsampling stride."""
    import torch

    check(list(base) == list(new) and len(base) > 2, "different encoder trace")
    sizes = (rows.chunk_end_sample - rows.chunk_start_sample).to_numpy()
    results = []
    for depth, (name, left) in enumerate(base.items()):
        right = new[name]
        step = width // left.shape[1]
        check(
            step > 0
            and step * left.shape[1] == width
            and step in (stride, 2 * stride)
            and step == (stride if name == "upsample" else stride * 2)
            and offset % step == 0
            and left.shape == right.shape
            and len(rows) == left.shape[0],
            "unverified encoder stride or frame phase",
        )
        start = max(offset, 0) // step
        other = max(-offset, 0) // step
        count = (sizes - max(offset, 0)) // step
        check(np.all(count > 0), "no common frames")
        n = int(count.max())
        x = left[:, start : start + n].float()
        y = right[:, other : other + n].float()
        check(x.shape == y.shape and x.shape[1] == n, "overlap exceeds window")
        valid = (
            torch.arange(n, device=x.device)[None, :]
            < torch.tensor(count, device=x.device)[:, None]
        )
        diff = ((x - y) ** 2).sum(-1)
        power = (x**2).sum(-1)
        cosine = 1 - torch.nn.functional.cosine_similarity(x, y, dim=-1)
        mats = [
            (cosine * valid).sum(1) / valid.sum(1),
            ((diff * valid).sum(1) / (power * valid).sum(1).clamp_min(1e-12)).sqrt(),
        ]
        for k in range(3):
            pos = torch.arange(n, device=x.device)[None, :]
            length = valid.sum(1)[:, None]
            region = valid & (pos * 3 >= k * length) & (pos * 3 < (k + 1) * length)
            mats.append((cosine * region).sum(1) / region.sum(1).clamp_min(1))
        arr = torch.stack(mats, dim=1).cpu().numpy()
        check(np.isfinite(arr).all(), "nonfinite feature distance")
        for i, row in enumerate(rows.itertuples()):
            results.append(
                dict(
                    read_id=row.Index,
                    nominal_length_nt=row.nominal_length_nt,
                    condition=spec,
                    shift_samples=offset,
                    layer=name,
                    depth=depth,
                    stride_samples=step,
                    common_frames=count[i],
                    cosine_distance=arr[i, 0],
                    relative_l2=arr[i, 1],
                    early_cosine=arr[i, 2],
                    middle_cosine=arr[i, 3],
                    late_cosine=arr[i, 4],
                )
            )
    return results


def variants(stages):
    """Share the full and zero-prefix controls across P2 and P3."""
    specs = {}
    if "p2" in stages:
        for k in OFFSETS:
            specs[f"earlier_{k}"] = -k
            specs[f"later_{k}"] = k
        specs["zero"] = -PREFIX
    if "p3" in stages:
        specs.update(
            {
                name: -PREFIX
                for name in ("zero", "near", "far", "both", f"earlier_{PREFIX}")
            }
        )
    return specs


def change(rows, x, history, offset, name):
    """Hold candidate samples fixed while manipulating only the pre-head prefix."""
    if name in ("zero", "near", "far", "both"):
        check(
            history.shape == (len(x), PREFIX) and offset == -PREFIX, "unexpected prefix"
        )
        prefix = np.zeros_like(history)
        if name in ("near", "both"):
            prefix[:, -BLOCK:] = history[:, -BLOCK:]
        if name in ("far", "both"):
            prefix[:, :BLOCK] = history[:, :BLOCK]
    else:
        prefix = history
    y, lengths, reasons = shift(rows, x, prefix, offset)
    check(not any(reasons), "no complete matched boundary contrast")
    return y, lengths


def panel_batch(model, rows, x, history, plan, stages, native, base, speed, reference):
    """Trace the encoder and compare Gate on exactly the same retained read frames."""
    stride = plan["model_config"]["poly_stride"]
    check(
        model.basecaller.encoder.upsample.scale_factor == 2
        and PREFIX % (2 * stride) == 0,
        "unexpected upsampling phase",
    )
    records, contexts = [], {}
    native_calls = status(native)
    native_nt = native.length.length_nt.cpu().numpy().astype(float)
    for name, offset in variants(stages).items():
        y, valid = change(rows, x, history, offset, name)
        trace = "p2" in stages and name in variants(("p2",))
        with capture(model, trace) as layers:
            out = forward(model, y, valid, speed)
        if trace:
            records.extend(
                layer_change(reference, layers, rows, offset, name, x.shape[1], stride)
            )
        layers.clear()
        if "p3" not in stages or offset != -PREFIX:
            continue
        cropped = crop_heads(model, out, native, speed, PREFIX // stride)
        frames = streams(cropped.length, rows.valid_frames.to_numpy())
        calls = status(cropped)
        full_calls = status(out)
        full = out.length.length_nt.cpu().numpy().astype(float)
        pred = cropped.length.length_nt.cpu().numpy().astype(float)
        contexts[name] = []
        for k, row in enumerate(rows.itertuples()):
            g, r = frames[k]
            check(
                np.isclose(
                    row.nt_per_unit * np.dot(g, r), pred[k], atol=0.001, rtol=1e-5
                ),
                "cropped integral changed",
            )
            contexts[name].append(
                dict(
                    g=g,
                    rate=r,
                    call=calls[k],
                    full_call=full_calls[k],
                    full=full[k],
                    pred=pred[k],
                )
            )
    details = []
    if contexts:
        for k, row in enumerate(rows.itertuples()):
            zero = contexts["zero"][k]
            for name, group in contexts.items():
                part = group[k]
                diff = part["g"] - zero["g"]
                thirds = np.array_split(diff, 3)
                details.append(
                    dict(
                        read_id=row.Index,
                        nominal_length_nt=row.nominal_length_nt,
                        condition=name,
                        original_nt=native_nt[k],
                        original_status=native_calls[k],
                        original_gate=base[k][0].mean(),
                        cropped_status=part["call"],
                        full_status=part["full_call"],
                        cropped_nt=part["pred"],
                        full_nt=part["full"],
                        gate=part["g"].mean(),
                        gate_delta=diff.mean(),
                        abs_gate_delta=np.abs(diff).mean(),
                        early_gate_delta=thirds[0].mean(),
                        middle_gate_delta=thirds[1].mean(),
                        late_gate_delta=thirds[2].mean(),
                        delta_vs_zero_nt=part["pred"] - zero["pred"],
                        abs_delta_vs_zero_nt=abs(part["pred"] - zero["pred"]),
                        gate_effect_nt=row.nt_per_unit * np.dot(diff, zero["rate"]),
                        rate_residual_nt=row.nt_per_unit
                        * np.dot(part["g"], part["rate"] - zero["rate"]),
                        cropped_status_changed=int(part["call"] != zero["call"]),
                        full_status_changed=int(part["full_call"] != part["call"]),
                    )
                )
    return records, details


def save_panel(traces, contexts, out):
    """Keep actual depth and split paired Gate effects from the interaction."""
    if traces:
        df = pd.DataFrame(traces)
        keys = [NT, "condition", "shift_samples", "depth", "layer", "stride_samples"]
        metrics = [
            "cosine_distance",
            "relative_l2",
            "early_cosine",
            "middle_cosine",
            "late_cosine",
        ]
        group = df.groupby(keys)
        save_table(df, out / "p2_reads.tsv")
        save_table(
            group[metrics].mean().join(group.size().rename("n")).reset_index(),
            out / "p2_summary.tsv",
        )
    if contexts:
        df = pd.DataFrame(contexts)
        check(
            np.allclose(
                df.delta_vs_zero_nt,
                df.gate_effect_nt + df.rate_residual_nt,
                atol=0.005,
                rtol=1e-5,
            ),
            "unbalanced context decomposition",
        )
        save_table(df, out / "p3_reads.tsv")
        keys = [NT, "condition"]
        group = df.groupby(keys)
        metrics = [
            "gate",
            "gate_delta",
            "abs_gate_delta",
            "early_gate_delta",
            "middle_gate_delta",
            "late_gate_delta",
            "delta_vs_zero_nt",
            "abs_delta_vs_zero_nt",
            "gate_effect_nt",
            "rate_residual_nt",
            "cropped_status_changed",
            "full_status_changed",
        ]
        save_table(
            group[metrics].mean().join(group.size().rename("n")).reset_index(),
            out / "p3_summary.tsv",
        )
        pivot = df.pivot(
            index=["read_id", NT], columns="condition", values=["gate", "cropped_nt"]
        )
        interactions = pd.DataFrame(
            {
                key + "_interaction": frame.both - frame.near - frame.far + frame.zero
                for key, frame in [
                    (name, pivot[name]) for name in ("gate", "cropped_nt")
                ]
            }
        )
        save_table(interactions.reset_index(), out / "p3_interactions.tsv")


def replay(inputs, group, panel, plan, stages, out, device):
    """Gather only selected intact validation batches from verified caches once."""
    import torch

    src, receipt, entries, ref, rows = inputs
    width = plan["settings"]["chunk_size_samples"]
    starts = rows.copy()
    selected = panel.index if {"p2", "p3"}.intersection(stages) else []
    starts.loc[selected, "chunk_start_sample"] = (
        starts.loc[selected, "chunk_start_sample"] - PREFIX
    )
    raw = cached_chunks(src, entries, starts, width + PREFIX)
    model = restore(src, "original", receipt, plan, device)
    step = plan["batch"]
    reads, bins, traces, contexts = [], [], [], []
    with torch.no_grad():
        for start in range(0, len(rows), step):
            batch = rows.iloc[start : start + step]
            data = raw[start : start + step]
            active = batch.index[0] in selected
            extra = PREFIX if active else 0
            check(
                batch.index.isin(selected).all()
                if active
                else not batch.index.isin(selected).any(),
                "mixed panel batch",
            )
            x = data[:, extra : extra + width].copy()
            with capture(model, active and "p2" in stages) as reference:
                native, base, speed = native_forward(model, batch, x, ref, device)
            if "p1" in stages:
                for row, frames in zip(batch.itertuples(), base, strict=True):
                    if row.Index in group.index:
                        obs, detail = spatial(row, frames, plan)
                        reads.append(obs)
                        bins.extend(detail)
            if active:
                observed, results = panel_batch(
                    model,
                    batch,
                    x,
                    data[:, :PREFIX],
                    plan,
                    stages,
                    native,
                    base,
                    speed,
                    reference,
                )
                traces.extend(observed)
                contexts.extend(results)
            reference.clear()
            if start % (step * 10) == 0 or start + step >= len(rows):
                print("Replay", min(start + step, len(rows)), "/", len(rows))
    if "p1" in stages:
        spatial_tables(reads, bins, group, out)
    save_panel(traces, contexts, out)

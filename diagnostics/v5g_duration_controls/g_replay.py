"""Frozen D4 tests. Keep native batches, archived speeds and masks throughout."""

import numpy as np
import pandas as pd
import torch
from cohort import CLASSES, NT, check
from e_replay import restore, verify
from encoder_trace import capture
from g_metrics import ID, LAYOUTS, MODES, ORDER, SIZE, edits, flank, load_inputs, mass
from insertions import GRID, HIGH, edit, unpack
from measures import check_prediction
from perturb import forward, native_forward
from repeat_probe import DONOR_FRAMES

EXTRA = HIGH * DONOR_FRAMES


def observe(model, x, n, ref, speed):
    """Recompute valid [B,T] Gate and Rate after a change to [B,W] raw samples."""
    out = forward(model, x, n, speed)
    count = (n + GRID - 1) // GRID
    verify(out, count, ref.alpha.iloc[0])
    return unpack(out, count)


def outcome(row, base, after, i, mode, reason=""):
    """Retain baseline data and reasons even for unchanged batch fillers."""
    rec = dict(
        read_id=row.Index,
        nominal_length_nt=row.nominal_length_nt,
        focus=row.focus,
        arm=mode,
        supported=not reason,
        reason=reason,
        native_nt=base.values[i],
        native_status=base.calls[i],
    )
    if not reason:
        delta = after.values[i] - base.values[i]
        rec.update(
            predicted_nt=after.values[i],
            delta_nt=delta,
            abs_delta_nt=abs(delta),
            within1=abs(delta) <= 1,
            within5=abs(delta) <= 5,
            new_status=after.calls[i],
            status_changed=base.calls[i] != after.calls[i],
            new_zero=after.calls[i] == "zero_nt",
            new_failure=after.calls[i] == "failure",
        )
    return rec


def content(model, rows, x, heads, history, base, speed, mode, seed):
    """Keep exact duration and partition prediction changes inside and outside edits."""
    y, bounds = edits(rows, x, heads, history, mode, seed)
    after = observe(model, y, rows.samples.to_numpy(), rows, speed)
    for i, row in enumerate(rows.itertuples()):
        a, b, reason = bounds[i]
        rec = outcome(row, base, after, i, mode, reason)
        if not reason:
            n = row.samples
            old = mass(base.frames[i], row.nt_per_unit, n, a, b)
            new = mass(after.frames[i], row.nt_per_unit, n, a, b)
            rec.update(
                start_sample=row.chunk_start_sample + a,
                end_sample=row.chunk_start_sample + b,
                edited_fraction=(b - a) / n,
                before_inside_nt=old,
                after_inside_nt=new,
                inside_delta_nt=new - old,
                outside_delta_nt=rec["delta_nt"] - (new - old),
                gate_change=np.mean(after.frames[i][0] - base.frames[i][0]),
                gate_mae=np.mean(abs(after.frames[i][0] - base.frames[i][0])),
            )
        yield rec


def background(model, rows, x, heads, base, speed, size, layout):
    """Measure added and retained signal contributions separately."""
    y, n, left = flank(rows, x, heads, size, layout)
    after = observe(model, y, n, rows, speed)
    for i, row in enumerate(rows.itertuples()):
        rec = outcome(row, base, after, i, layout, row.reason)
        rec.update(added_samples=size)
        if row.supported:
            end = left + row.samples
            fixed = mass(after.frames[i], row.nt_per_unit, n[i], left, end)
            outside = mass(after.frames[i], row.nt_per_unit, n[i], 0, left) + mass(
                after.frames[i], row.nt_per_unit, n[i], end, n[i]
            )
            check(
                abs(fixed + outside - after.values[i]) < 0.01,
                "background integral drift",
            )
            platform = mass(
                after.frames[i],
                row.nt_per_unit,
                n[i],
                left + row.left,
                left + row.right,
            )
            original = mass(
                base.frames[i], row.nt_per_unit, row.samples, row.left, row.right
            )
            # size counts raw samples, whereas nt_per_unit is per encoder frame.
            added_nt = (size / GRID) * row.nt_per_unit
            rec.update(
                added_nt=added_nt,
                background_nt=outside,
                retained_delta_nt=fixed - base.values[i],
                platform_delta_nt=platform - original,
                response=rec["delta_nt"] / added_nt,
            )
        yield rec


def channel_probe(model, rows, base, changed, cuts, speed, *, groups=None):
    """Intervene on single channels or restore specified groups on the prefix."""
    head = model.length_head

    def projected(obs):
        """Read [B,T,C] input projection with the same masking as TCN._encode."""
        mask = obs.out.feature_padding_mask.unsqueeze(-1)
        return head.projection(
            obs.out.encoder_features.masked_fill(mask, 0.0)
        ).masked_fill(mask, 0.0)

    old = projected(base)
    new = projected(changed)
    valid = changed.out.length.valid_mask
    before = (
        torch.arange(valid.size(1), device=new.device)[None, :]
        < torch.as_tensor(cuts // GRID, device=new.device)[:, None]
    )
    check(
        (before <= base.out.length.valid_mask).all()
        and torch.equal(valid, ~changed.out.feature_padding_mask),
        "prefix touches padding",
    )

    def measure(hidden):
        """Run the unchanged TCN tail and retain only per-read scalar values."""
        for block in head.blocks:
            hidden = block(hidden, ~valid)
        logits = (
            head.status_classifier(hidden.sum(1)) + changed.out.location.status_logits
        )
        y = head.integrate_frames(hidden, valid, speed, logits / 2)
        prefix = (y["frame_poly_prob"] * y["frame_rate"] * before).sum(1)
        return torch.stack([y["length_nt"], prefix, logits.argmax(1).float()], 1)

    results = [measure(new), measure(torch.where(before[..., None], old, new))]
    keys = [("unchanged", -1), ("restore_all", -1)]
    if groups is None:
        for arm in ("zero_one", "restore_one"):
            for c in range(new.size(2)):
                h = new.clone()
                target = old[:, :, c] if arm == "restore_one" else 0.0
                h[:, :, c] = torch.where(before, target, new[:, :, c])
                results.append(measure(h))
                keys.append((arm, c))
    else:
        for key, indices in groups.items():
            mask = torch.zeros(new.size(2), dtype=torch.bool, device=new.device)
            mask[indices] = True
            results.append(measure(torch.where(before[..., None] & mask, old, new)))
            keys.append(("restore_group", key))
    values = torch.stack(results).cpu().numpy().astype(float)
    check(
        np.isfinite(values).all()
        and np.allclose(values[0, :, 0], changed.values, rtol=0, atol=0.01)
        and np.array_equal(
            np.asarray(CLASSES)[values[0, :, 2].astype(int)], changed.calls
        ),
        "projection no-op mismatch",
    )
    unit = rows.nt_per_unit.to_numpy()
    for (arm, channel), v in zip(keys, values, strict=True):
        delta = v[:, 0] - values[0, :, 0]
        prefix = (v[:, 1] - values[0, :, 1]) * unit
        calls = np.asarray(CLASSES)[v[:, 2].astype(int)]
        yield pd.DataFrame(
            dict(
                read_id=rows.index,
                arm=arm,
                channel=channel,
                native_nt=base.values,
                extended_nt=changed.values,
                extended_status=changed.calls,
                predicted_nt=v[:, 0],
                delta_nt=delta,
                abs_delta_nt=abs(delta),
                prefix_restored_nt=prefix,
                other_delta_nt=delta - prefix,
                new_status=calls,
                status_changed=calls != changed.calls,
                new_failure=calls == "failure",
                new_zero=calls == "zero_nt",
                focus=rows.focus.to_numpy(),
            )
        )


def patch_tensor(prior, current, cuts, counts, side):
    """Restore only original prefix or aligned suffix tokens at 12 samples/token."""
    check(
        prior.shape == current.shape
        and prior.ndim == 3
        and (cuts % (2 * GRID) == 0).all(),
        "unaligned Transformer tokens",
    )
    device = prior.device
    pos = torch.arange(prior.size(1), device=device)[None, :]
    cut = torch.as_tensor(cuts // (2 * GRID), device=device)[:, None]
    if side == "prefix":
        return torch.where((pos < cut)[..., None], prior, current)
    check(side == "suffix", "unsupported patch side")
    end = torch.as_tensor((counts + 1) // 2, device=device)[:, None]
    offset = EXTRA // 2
    check((end + offset <= prior.size(1)).all(), "invalid shifted suffix")
    take = (pos >= cut + offset) & (pos < end + offset)
    return torch.where(take[..., None], prior.roll(offset, dims=1), current)


def transformer_probe(
    model, rows, y, n, speed, base, changed, old, cuts, *, layers=None
):
    """Restore activations at one layer and measure prefix recovery."""
    enc = model.basecaller.encoder
    stack = list(enc.transformer_encoder.children())
    check(len(stack) >= 4, "need at least four Transformer layers")
    modules = {"conv": enc.conv} if layers is None else {}
    for k in sorted({1, 2, 3, 4, len(stack)} if layers is None else layers):
        check(1 <= k <= len(stack), "missing Transformer layer")
        modules[f"transformer_{k:02d}"] = stack[k - 1]
    counts = rows.valid_frames.to_numpy()
    for name, module in modules.items():
        for side in ("prefix", "suffix"):

            def patch(_module, _input, output, key=name, region=side):
                """A forward hook on this layer only. Never mutate the native tensor."""
                return patch_tensor(old[key], output, cuts, counts, region)

            with module.register_forward_hook(patch):
                current = observe(model, y, n, rows, speed)
            for i, row in enumerate(rows.itertuples()):
                rec = outcome(row, changed, current, i, side)
                cut = cuts[i] // GRID
                g, r = base.frames[i]
                a, b = changed.frames[i]
                u, v = current.frames[i]
                unit = row.nt_per_unit
                diff = (u * v - a * b) * unit
                prefix = diff[:cut].sum()
                added = diff[cut : cut + EXTRA].sum()
                suffix = diff[cut + EXTRA :].sum()
                check(
                    abs(prefix + added + suffix - rec["delta_nt"]) < 0.01,
                    "layer integral drift",
                )
                lost = (g[:cut] * r[:cut] - a[:cut] * b[:cut]).sum() * unit
                rec.update(
                    layer=name,
                    extended_nt=rec.pop("native_nt"),
                    native_nt=base.values[i],
                    extended_status=rec.pop("native_status"),
                    native_status=base.calls[i],
                    prefix_lost_nt=lost,
                    prefix_restored_nt=prefix,
                    residual_loss_nt=lost - prefix,
                    inserted_delta_nt=added,
                    suffix_delta_nt=suffix,
                )
                yield rec


def batch(job, model, rows, x, heads, history, device, parts):
    """Replay one original batch, sharing native and elongated signals."""
    interventions = bool(set(parts) & {"p3", "p4"}) and rows[NT].eq(150).all()
    with capture(model, interventions and "p4" in parts) as old:
        output, _, speed = native_forward(model, rows, x, rows, device)
    counts = rows.valid_frames.to_numpy()
    verify(output, counts, rows.alpha.iloc[0])
    base = unpack(output, counts)
    for stage, modes in [("p0", MODES), ("p1", ORDER)]:
        if stage in parts:
            for mode in modes:
                parts[stage].extend(
                    content(
                        model,
                        rows,
                        x,
                        heads,
                        history,
                        base,
                        speed,
                        mode,
                        job.meta["seed"],
                    )
                )
    if "p2" in parts:
        for size in (SIZE // 2, SIZE):
            for layout in LAYOUTS:
                parts["p2"].extend(
                    background(model, rows, x, heads, base, speed, size, layout)
                )
    if not interventions:
        return
    y, n, cuts = edit(x, job.cuts.loc[rows.index], HIGH)
    changed = observe(model, y, n, rows, speed)
    ref = job.center.loc[rows.index]
    check_prediction(
        ref.predicted_nt.to_numpy(), changed.values, rows[NT].to_numpy(), 10
    )
    check(
        np.array_equal(changed.calls, ref.new_status)
        and np.array_equal(rows.chunk_start_sample + cuts, ref.cut_sample),
        "V5-F center intervention drift",
    )
    if "p3" in parts:
        parts["p3"].extend(channel_probe(model, rows, base, changed, cuts, speed))
    if "p4" in parts:
        parts["p4"].extend(
            transformer_probe(model, rows, y, n, speed, base, changed, old, cuts)
        )


def summarize(parts, job):
    """Publish supported means by condition with denominators and exclusion reasons."""
    out = {}
    common = ["delta_nt", "abs_delta_nt", "status_changed", "new_zero", "new_failure"]
    for stage, records in parts.items():
        df = (
            pd.concat(records, ignore_index=True)
            if stage == "p3"
            else pd.DataFrame(records)
        )
        keys = [NT, "arm"]
        fields = [*common, "native_nt", "predicted_nt"]
        count = len(job.panel)
        if stage in ("p0", "p1"):
            fields += [
                "within1",
                "within5",
                "edited_fraction",
                "before_inside_nt",
                "after_inside_nt",
                "inside_delta_nt",
                "outside_delta_nt",
                "gate_change",
                "gate_mae",
            ]
            expected = len(MODES if stage == "p0" else ORDER)
        elif stage == "p2":
            keys.append("added_samples")
            fields += [
                "added_nt",
                "background_nt",
                "retained_delta_nt",
                "platform_delta_nt",
                "response",
            ]
            expected = 2 * len(LAYOUTS)
        elif stage == "p3":
            keys = ["arm", "channel"]
            fields += ["extended_nt", "prefix_restored_nt", "other_delta_nt"]
            expected = 2 + 2 * df.loc[df.channel.ge(0), "channel"].nunique()
            count = len(job.cuts)
        else:
            keys = ["layer", "arm"]
            fields += [
                "extended_nt",
                "prefix_lost_nt",
                "prefix_restored_nt",
                "residual_loss_nt",
                "inserted_delta_nt",
                "suffix_delta_nt",
            ]
            expected = 2 * df.layer.nunique()
            count = len(job.cuts)
        check(
            len(df) == count * expected
            and not df.duplicated([ID, *keys]).any()
            and df.groupby(ID).size().eq(expected).all(),
            "incomplete grid " + stage,
        )
        if "supported" not in df:
            df["supported"] = True
        else:
            out[stage + "_support"] = (
                df.groupby([*keys, "reason"]).size().rename("n").reset_index()
            )
        valid = df[df.supported].copy()
        valid[fields] = valid[fields].astype(float)
        check(np.isfinite(valid[fields].to_numpy()).all(), "nonfinite " + stage)
        totals = df.groupby(keys).size().rename("n")
        grouped = valid.groupby(keys)
        summary = (
            totals.to_frame()
            .join(grouped.size().rename("used"))
            .join(grouped[fields].mean())
        )
        summary["used"] = summary.used.fillna(0).astype(int)
        summary = summary.join(grouped.delta_nt.median().rename("median_delta_nt"))
        out[stage + "_reads"] = df
        out[stage + "_summary"] = summary.reset_index()
        if stage == "p3":
            out["p3_ranked"] = (
                summary.reset_index()
                .query("channel>=0")
                .sort_values(["arm", "prefix_restored_nt"], ascending=[True, False])
            )
    return out


def replay(job, device):
    """Read selected cached data and restore D4 just once."""
    x, heads, history = load_inputs(job)
    print("Restoring D4", flush=True)
    model = restore(job, "d4", device)
    size = job.plan["batch"]
    parts = {k: [] for k in job.stages if k != "p5"}
    with torch.no_grad():
        for start in range(0, len(x), size):
            s = slice(start, start + size)
            batch(
                job, model, job.panel.iloc[s], x[s], heads[s], history[s], device, parts
            )
            print("Replayed", start + size, "/", len(x), flush=True)
    return summarize(parts, job)

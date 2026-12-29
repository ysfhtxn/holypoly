"""Replay V5-E endpoints without optimizer steps or changes to Bonito."""

import numpy as np
import pandas as pd
import torch
from cohort import NT, check
from e_replay import PAIR, restore, verify
from encoder_trace import capture
from insertions import (
    DOSES,
    GRID,
    HIGH,
    METRICS,
    PREFIX,
    comparison,
    edit,
    unpack,
    with_margins,
)
from layers import SWAPS, states
from paired import cached_chunks
from perturb import crop_heads, forward, native_forward
from phase_metrics import means
from phase_replay import comparison as phase_comparison
from phase_replay import encoder_controls
from repeat_probe import DONOR_FRAMES

ID = "read_id"


def layer_distances(old, new, rows, cuts, copies, comparison, width):
    """Compare original [B,T,C] features on aligned, complete stride bins only."""
    check(list(old) == list(new) and len(old) > 2, "incomplete encoder trace")
    tables = []
    device = next(iter(old.values())).device
    lengths = (rows.chunk_end_sample - rows.chunk_start_sample).to_numpy()
    added = copies * DONOR_FRAMES * GRID
    # Map the unchanged suffix back across the splice on both 12- and 6-sample grids.
    for depth, (name, base) in enumerate(old.items()):
        stride = GRID if name == "upsample" else 2 * GRID
        edited = new[name]
        check(
            base.shape == edited.shape
            and base.shape[1] * stride == width
            and len(base) == len(rows)
            and (cuts % stride == 0).all()
            and added % stride == 0,
            f"unaligned encoder layer {name}",
        )
        n = lengths // stride
        pos = torch.arange(int(n.max()), device=device)[None, :]
        cut = torch.as_tensor(cuts // stride, device=device)[:, None]
        end = torch.as_tensor(n, device=device)[:, None]
        valid = pos < end
        index = torch.where(valid, pos + (pos >= cut) * (added // stride), 0)
        x = base[:, : pos.shape[1]].float()
        y = edited.gather(1, index[..., None].expand_as(x)).float()
        diff = (x - y).square().sum(-1)
        power = x.square().sum(-1)
        cosine = 1 - torch.nn.functional.cosine_similarity(x, y, dim=-1)
        span = PREFIX * GRID // stride
        masks = {
            "first24": pos < span,
            "prefix": pos < cut,
            "before_cut": (pos >= cut - span) & (pos < cut),
            "after_cut": (pos >= cut) & (pos < cut + span),
            "suffix": pos >= cut,
            "last24": pos >= end - span,
        }
        values = []
        for region_mask in masks.values():
            keep = valid & region_mask
            count = keep.sum(1)
            values.extend(
                (
                    count,
                    (cosine * keep).sum(1) / count,
                    (
                        (diff * keep).sum(1) / (power * keep).sum(1).clamp_min(1e-12)
                    ).sqrt(),
                )
            )
        result = torch.stack(values, dim=1).cpu().numpy()
        check(np.isfinite(result).all(), "nonfinite encoder distance or empty region")
        for i, region in enumerate(masks):
            count, cos, rel = result[:, 3 * i : 3 * i + 3].T
            tables.append(
                comparison[
                    [ID, NT, "copies", "prefix_delta_nt", "fixed_prefix_gate_drop"]
                ].assign(
                    layer=name,
                    depth=depth,
                    region=region,
                    stride_samples=stride,
                    tokens=count.astype(int),
                    cosine_distance=cos,
                    relative_l2=rel,
                )
            )
    return pd.concat(tables, ignore_index=True)


def positions_table(rows, base, changed, cuts, copies, mode):
    """Separate the original flanks from newly inserted frames for each edit."""
    frame = comparison(rows, base, changed, cuts, copies)
    extra = copies * DONOR_FRAMES
    parts = []
    for i, row in enumerate(rows.itertuples()):
        g, r = base.frames[i]
        a, b = changed.frames[i]
        before = g * r * row.nt_per_unit
        after = a * b * row.nt_per_unit
        cut = cuts[i] // GRID
        check(
            PREFIX <= cut <= len(g) - PREFIX and len(after) == len(before) + extra,
            "bad insertion grid",
        )
        parts.append(
            dict(
                position=mode,
                focus=row.focus,
                cut_sample=row.chunk_start_sample + cuts[i],
                added_duration_nt=extra * row.nt_per_unit,
                native_prefix_nt=before[:cut].sum(),
                retained_prefix_nt=after[:cut].sum(),
                native_suffix_nt=before[cut:].sum(),
                retained_suffix_nt=after[cut + extra :].sum(),
                fixed_suffix_delta_nt=after[-PREFIX:].sum() - before[-PREFIX:].sum(),
                prefix_below1=after[:cut].sum() < 1,
                suffix_within1=abs(after[cut + extra :].sum() - before[cut:].sum())
                <= 1,
            )
        )
    return frame.join(pd.DataFrame(parts))


def check_center(job, tag, change, rows, cuts, copies):
    """Require the matched center insertion to reproduce V5-E, status included."""
    prior = job.center.xs((tag, copies), level=("model", "copies")).loc[rows.index]
    check(
        np.array_equal(prior.donor_end_sample, rows.chunk_start_sample + cuts)
        and np.array_equal(prior.new_status, change.calls)
        and np.allclose(prior.predicted_nt, change.values, atol=0.01, rtol=0)
        and np.allclose(
            prior.gate_sum, [g.sum() for g, _ in change.frames], atol=0.01, rtol=0
        ),
        f"{tag} center edit drift vs V5-E",
    )


def block_swaps(job, models, tag, rows, obs, speed, condition):
    """Change one TCN module at a time. Hold encoder, readout, alpha and speed fixed."""
    i = PAIR.index(tag)
    head = models[tag].length_head
    donor = models[PAIR[1 - i]].length_head
    out = obs.out
    valid = out.length.valid_mask
    frames = valid.sum(1)
    for swap in SWAPS:
        hidden = states(head, donor, out.encoder_features, valid, swap)[-1]
        # Beta and the exit bias are zero. Only the regression is intervened on.
        length = head.integrate_frames(hidden, valid, speed, out.length.status_logits)
        g = length["frame_poly_prob"]
        mean = ((g.double() * valid).sum(1) / frames).cpu().numpy()
        nt = length["length_nt"].cpu().numpy().astype(float)
        check(np.isfinite(nt).all() and np.isfinite(mean).all(), "nonfinite TCN swap")
        if swap == "native":
            check(
                np.allclose(nt, obs.values, atol=0.01, rtol=0),
                "TCN reconstruction drift",
            )
        if condition == "native" and swap in ("native", "all_tcn"):
            j = i if swap == "native" else 1 - i
            expected = job.cross.loc[rows.index, f"gate_{i}{j}{i}"]
            check(
                np.allclose(mean, expected, atol=1e-4, rtol=0),
                "V5-E TCN endpoint mismatch",
            )
        yield pd.DataFrame(
            dict(
                read_id=rows.index,
                model=tag,
                donor=PAIR[1 - i],
                nominal_length_nt=rows[NT].to_numpy(),
                focus=rows.focus.to_numpy(),
                condition=condition,
                swap=swap,
                base_status=obs.calls,
                base_nt=obs.values,
                gate_fraction=mean,
                predicted_nt=nt,
                delta_nt=nt - obs.values,
                abs_delta_nt=abs(nt - obs.values),
            )
        )


def phase_tests(tag, model, rows, raw, base, speed):
    """Pair swaps/means and a one-frame phase change versus a two-frame control."""
    counts = rows.valid_frames.to_numpy()
    variants = list(encoder_controls(model, base.out, base.frames, speed, counts))
    sizes = (rows.chunk_end_sample - rows.chunk_start_sample).to_numpy()
    for frames in (1, 2):
        k = frames * GRID
        check((sizes + k <= raw.shape[1]).all(), "phase edit exceeds padding")
        data = np.zeros_like(raw)
        data[:, k:] = raw[:, :-k]
        shifted = forward(model, data, sizes + k, speed)
        verify(shifted, counts + frames, rows.alpha.iloc[0])
        result = crop_heads(model, shifted, base.out, speed, frames)
        stats = phase_comparison(base.out, base.frames, result, counts)
        variants.append(stats.assign(arm=f"zero_prefix_{k}"))
    for part in variants:
        yield part.assign(
            read_id=rows.index,
            model=tag,
            nominal_length_nt=rows[NT].to_numpy(),
            focus=rows.focus.to_numpy(),
            native_status=base.calls,
            native_nt=base.values,
            predicted_nt=base.values + part.delta_nt,
        )


def batch(job, models, rows, raw, device, parts):
    """Share the native replay and the original center treatment across priorities."""
    stages = job.stages
    long = rows[NT].eq(150).all()
    check(rows[NT].nunique() == 1, "mixed nominal batch")
    for tag, model in models.items():
        ref = job.refs[tag].loc[rows.index]
        trace = "p1" in stages and tag == "d4" and long
        with capture(model, trace) as original:
            output, _, speed = native_forward(model, ref, raw, ref, device)
        counts = ref.valid_frames.to_numpy()
        verify(output, counts, ref.alpha.iloc[0])
        base = unpack(output, counts)
        if "p3" in stages:
            parts["p3"].extend(phase_tests(tag, model, ref, raw, base, speed))
        if "p2" in stages and tag in PAIR:
            parts["p2"].extend(
                block_swaps(job, models, tag, ref, base, speed, "native")
            )
        if (
            not long
            or tag not in PAIR
            or not set(stages).intersection(("p0", "p1", "p2"))
        ):
            continue
        spec = job.cuts.loc[rows.index]
        grid = set()
        if "p0" in stages and tag == "d4":
            grid.update((c, m) for c in DOSES for m in ("early", "center", "late"))
        if trace:
            grid.update((c, "center") for c in DOSES)
        if "p2" in stages:
            grid.add((HIGH, "center"))
        for copies, mode in sorted(grid):
            data, sizes, cuts = edit(raw, spec, copies, mode)
            track = trace and mode == "center"
            with capture(model, track) as layers:
                changed = forward(model, data, sizes, speed)
            after_counts = counts + copies * DONOR_FRAMES
            verify(changed, after_counts, ref.alpha.iloc[0])
            obs = unpack(changed, after_counts)
            if mode == "center":
                check_center(job, tag, obs, ref, cuts, copies)
                if "p2" in stages and copies == HIGH:
                    parts["p2"].extend(
                        block_swaps(job, models, tag, ref, obs, speed, "center8")
                    )
            if tag == "d4" and ("p0" in stages or track):
                effects = positions_table(ref, base, obs, cuts, copies, mode)
                if "p0" in stages:
                    parts["p0"].append(effects)
                if track:
                    parts["p1"].append(
                        layer_distances(
                            original, layers, ref, cuts, copies, effects, raw.shape[1]
                        )
                    )
            del obs, changed, layers
        del original


def summarize(parts, job):
    """Reduce only complete paired grids, weighting each read once per condition."""
    out = {}
    long = int(job.panel[NT].eq(150).sum())
    total = len(job.panel)
    for stage, tables in parts.items():
        frame = pd.concat(tables, ignore_index=True)
        if stage == "p0":
            frame = with_margins(frame, [ID, "position"])
            keys = ["copies", "position"]
            fields = [
                *METRICS,
                "native_prefix_nt",
                "retained_prefix_nt",
                "native_suffix_nt",
                "retained_suffix_nt",
                "fixed_suffix_delta_nt",
                "prefix_below1",
                "suffix_within1",
                "marginal_response",
                "decreased",
                "lost_gt10",
            ]
            expected = long * len(DOSES) * 3
            wide = frame.pivot(
                index=[ID, "copies"], columns="position", values="predicted_nt"
            )
            check(not wide.isna().any().any(), "unpaired insertion positions")
            out["p0_paired"] = wide.assign(
                late_minus_early_nt=wide.late - wide.early,
                span_nt=wide.max(axis=1) - wide.min(axis=1),
            ).reset_index()
        elif stage == "p1":
            keys = ["copies", "depth", "layer", "region"]
            fields = [
                "cosine_distance",
                "relative_l2",
                "fixed_prefix_gate_drop",
                "prefix_delta_nt",
            ]
            expected = long * len(DOSES) * 6 * frame.layer.nunique()
        elif stage == "p2":
            keys = ["model", NT, "condition", "swap"]
            fields = [
                "base_nt",
                "gate_fraction",
                "predicted_nt",
                "delta_nt",
                "abs_delta_nt",
            ]
            expected = (total + long) * len(PAIR) * len(SWAPS)
            group = ["model", ID, "swap"]
            wide = frame[frame[NT].eq(150)].pivot(
                index=group, columns="condition", values=["predicted_nt", "delta_nt"]
            )
            check(not wide.isna().any().any(), "unpaired TCN edits")
            diff = wide.predicted_nt.center8 - wide.predicted_nt.native
            impact = wide.delta_nt.center8 - wide.delta_nt.native
            paired = pd.DataFrame(
                dict(response_nt=diff, change_in_response_nt=impact)
            ).reset_index()
            out["p2_response"] = paired
            out["p2_response_summary"] = means(
                paired, ["model", "swap"], ["response_nt", "change_in_response_nt"]
            )
        else:
            keys = ["model", NT, "arm"]
            fields = [
                "native_gap",
                "new_gap",
                "strong_reversal",
                "gate_mae",
                "complement_mae",
                "delta_gate_sum",
                "delta_nt",
                "abs_delta_nt",
                "status_changed",
                "new_zero",
                "new_failure",
            ]
            expected = total * len(job.models) * 4
        check(
            len(frame) == expected and not frame.duplicated([ID, *keys]).any(),
            f"incomplete {stage} grid",
        )
        out[stage + "_reads"] = frame
        out[stage + "_summary"] = means(frame, keys, fields)
    return out


def replay(job, device):
    """Read each selected archive once per run and reuse all frozen endpoints."""
    raw = cached_chunks(
        job.cache, job.entries, job.panel, job.plan["settings"]["chunk_size_samples"]
    )
    models = {}
    for tag in job.models:
        print("Restoring", tag, flush=True)
        models[tag] = restore(job, tag, device)
    parts = {k: [] for k in job.stages if k in ("p0", "p1", "p2", "p3")}
    size = job.plan["batch"]
    with torch.no_grad():
        for start in range(0, len(raw), size):
            sl = slice(start, start + size)
            batch(job, models, job.panel.iloc[sl], raw[sl], device, parts)
            print("Replayed", start + size, "/", len(raw), flush=True)
    return summarize(parts, job)

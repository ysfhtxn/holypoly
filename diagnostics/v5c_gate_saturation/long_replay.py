"""Paired saturation replay and context interventions at fixed input width."""

from contextlib import ExitStack

import numpy as np
import pandas as pd
import torch
from cohort import NT, check
from duration_replay import COMMON, outcome
from insertions import GRID, observe
from measures import save_table
from paired import cached_chunks
from repeat_probe import decompose
from transition_replay import resize
from window_metrics import ID, publish
from window_replay import restore

TARGETS = (400, 450, 500)
EXTRA = (0, 768, 1536, 3072, 6144, 7680)

BASE = [
    "short_nt",
    "long_nt",
    "delta_nt",
    "inserted_nt",
    "prefix_delta_nt",
    "suffix_delta_nt",
    "retained_delta_nt",
    "residual_abs_nt",
    "response",
    "status_changed",
    "new_zero",
    "new_failure",
]
PATCH = [*BASE, "restored_nt", "inserted_change_nt", "length_change_nt", "patched_nt"]
REGIONS = ("prefix", "suffix", "padding", "insert_zero")


def anchored(obs, ref, lengths):
    """Compare every edited read to its archived fixed-width sweep prediction."""
    check(
        np.array_equal(lengths, ref.samples)
        and np.allclose(obs.values, ref.prediction_nt, atol=0.01, rtol=0)
        and np.array_equal(obs.calls, ref.status)
        and np.allclose(
            [g.mean() for g, _ in obs.frames], ref.gate_mean, atol=1e-5, rtol=0
        ),
        "stage V duration anchor drift",
    )


def aligned(low, high):
    """Check both retained spans sample by sample before component attribution."""
    x, n, cut = low
    y, m, _ = high
    extra = (TARGETS[-1] - TARGETS[0]) * GRID
    check(
        (m - n == extra).all()
        and extra % (2 * GRID) == 0
        and (cut % (2 * GRID) == 0).all()
        and ((cut > 0) & (cut < n)).all(),
        "bad cut or phase",
    )
    for i, k in enumerate(cut):
        check(
            np.array_equal(x[i, :k], y[i, :k])
            and np.array_equal(x[i, k : n[i]], y[i, k + extra : m[i]]),
            "changed retained signal",
        )
    return cut // GRID, extra // GRID


def region_patch(short, long, cuts, sizes, added, region):
    """Patch [B,T,C] Transformer tokens, with right context aligned to valid end."""
    check(
        short.ndim == 3
        and short.shape == long.shape
        and added % 2 == 0
        and (cuts % 2 == 0).all()
        and ((cuts > 0) & (cuts < sizes)).all()
        and ((sizes + added + 1) // 2 <= long.shape[1]).all()
        and region in (*REGIONS, "retained"),
        "invalid patch grid",
    )
    index = torch.arange(long.shape[1], device=long.device)[None, :]
    cut = torch.as_tensor(cuts // 2, device=long.device)[:, None]
    end = torch.as_tensor((sizes + added + 1) // 2, device=long.device)[:, None]
    left = index < cut
    after = index >= cut + added // 2
    right = after & (index < end)
    if region == "insert_zero":
        return long.masked_fill((~left & ~after)[..., None], 0.0)
    mask = {
        "retained": left | right,
        "prefix": left,
        "suffix": right,
        "padding": index >= end,
    }[region]
    source = torch.where(after, index - added // 2, index)
    return torch.where(
        mask[..., None], short.gather(1, source[..., None].expand_as(long)), long
    )


def contributions(rows, low, high, obs, cuts, added):
    """Decompose edited and patched predictions relative to the same short state."""
    records = []
    for i, row in enumerate(rows.itertuples()):
        parts = decompose(
            low.frames[i], obs.frames[i], int(cuts[i]), added, row.nt_per_unit
        )
        delta = obs.values[i] - low.values[i]
        check(
            abs(delta - parts["inserted_nt"] - parts["retained_delta_nt"]) < 0.01,
            "length components do not sum",
        )
        records.append(
            dict(
                read_id=row.Index,
                nominal_length_nt=getattr(row, NT),
                cut_frame=cuts[i],
                short_frames=len(low.frames[i][0]),
                long_frames=len(high.frames[i][0]),
                short_nt=low.values[i],
                long_nt=high.values[i],
                patched_nt=obs.values[i],
                delta_nt=delta,
                length_change_nt=obs.values[i] - high.values[i],
                **parts,
                residual_abs_nt=abs(parts["retained_delta_nt"]),
                response=delta / (added * row.nt_per_unit),
                short_status=low.calls[i],
                long_status=high.calls[i],
                new_status=obs.calls[i],
                status_changed=obs.calls[i] != high.calls[i],
                new_zero=obs.calls[i] == "zero_nt",
                new_failure=obs.calls[i] == "failure",
            )
        )
    return pd.DataFrame(records)


def patch_sweep(
    model, rows, speed, low, high, baseline, cuts, added, raw, states, parts
):
    """Restore retained tokens per layer, then isolate regions at three depths."""
    layers = list(model.basecaller.encoder.transformer_encoder.children())
    selected = {1, (len(layers) + 1) // 2, len(layers)}
    sizes = np.array([len(g) for g, _ in low.frames])
    for depth, layer in enumerate(layers, 1):
        if "p1" not in parts and depth not in selected:
            continue
        regions = ("retained",)
        if "p2" in parts and depth in selected:
            regions += REGIONS
        for region in regions:

            def change(_module, _inputs, current, key=depth, side=region):
                """Intervene once at the post-Transformer output."""
                return region_patch(states[key], current, cuts, sizes, added, side)

            with layer.register_forward_hook(change):
                obs = observe(model, raw[0], raw[1], speed)
            df = contributions(rows, low, high, obs, cuts, added)
            df["layer"] = depth
            df["region"] = region
            df["restored_nt"] = df.retained_delta_nt - baseline.retained_delta_nt
            df["inserted_change_nt"] = df.inserted_nt - baseline.inserted_nt
            check(
                np.allclose(
                    df.restored_nt + df.inserted_change_nt,
                    df.length_change_nt,
                    rtol=0,
                    atol=0.01,
                ),
                "patch mass drift",
            )
            if depth == len(layers) and region == "padding":
                check(
                    np.allclose(obs.values, high.values, atol=0.001, rtol=0)
                    and np.array_equal(obs.calls, high.calls),
                    "masked padding affected heads",
                )
            if region == "retained" and "p1" in parts:
                parts["p1"].append(df)
            if depth in selected and "p2" in parts:
                parts["p2"].append(df)


def padding_sweep(model, rows, speed, raw, target, ref, parts):
    """Vary trailing zeros alone and keep partial valid frames intact."""
    x, n, _ = raw
    for extra in EXTRA:
        width = target * GRID + extra
        check(width <= x.shape[1] and (n <= width).all(), "not enough padded width")
        obs = observe(model, x[:, :width].copy(), n, speed)
        records = [
            outcome(row, ref.values[i], obs.values[i], ref.calls[i], obs.calls[i])
            for i, row in enumerate(rows.itertuples())
        ]
        parts["p3"].append(
            pd.DataFrame(records).assign(
                target=target,
                extra_samples=extra,
                width=width,
                padding_samples=width - n,
                valid_frames=(n + GRID - 1) // GRID,
                equivalent_nt=n * rows.nt_per_unit.to_numpy() / GRID,
            )
        )


def long_batch(model, rows, x, speed, ref, parts):
    """Share 400/500 forward passes and the short states across all requested tests."""
    low, high = TARGETS[0], TARGETS[-1]
    states = {}
    layers = list(model.basecaller.encoder.transformer_encoder.children())
    targets = TARGETS if "p3" in parts else (low, high)
    data = {}
    for target in targets:
        raw = resize(rows, x, target)
        with ExitStack() as stack:
            if target == low and ("p1" in parts or "p2" in parts):
                for depth, layer in enumerate(layers, 1):

                    def keep(_module, _inputs, result, key=depth):
                        """Keep the short state only until this batch finishes."""
                        states[key] = result

                    stack.enter_context(layer.register_forward_hook(keep))
            obs = observe(model, raw[0], raw[1], speed)
        anchored(obs, ref.loc[target].loc[rows.index], raw[1])
        if "p3" in parts:
            padding_sweep(model, rows, speed, raw, target, obs, parts)
        if target in (low, high):
            data[target] = (raw, obs)
    if not {"p0", "p1", "p2"}.intersection(parts):
        return
    small, old = data[low]
    large, new = data[high]
    cuts, added = aligned(small, large)
    base = contributions(rows, old, new, new, cuts, added)
    if "p0" in parts:
        parts["p0"].append(
            base.assign(status_changed=base.short_status != base.long_status)
        )
    if states:
        patch_sweep(
            model, rows, speed, old, new, base, cuts, added, large, states, parts
        )


def publish_long(job, parts):
    """Check expected per-model grids and publish read-level and grouped outputs."""
    for stage, tables in parts.items():
        df = pd.concat(tables, ignore_index=True)
        keys = ["model"]
        metrics = BASE
        expected = 1
        if stage in ("p1", "p2"):
            keys += ["layer"] if stage == "p1" else ["layer", "region"]
            metrics = PATCH
            expected = 18 if stage == "p1" else 3 * (1 + len(REGIONS))
        elif stage == "p3":
            keys += ["target", "extra_samples"]
            expected = len(TARGETS) * len(EXTRA)
            df = df.sort_values(["model", ID, "extra_samples", "target"])
            grouped = df.groupby(["model", ID, "extra_samples"])
            df["step_response"] = (
                grouped.predicted_nt.diff() / grouped.equivalent_nt.diff()
            )
            df["interaction_nt"] = grouped.delta_nt.diff()
            df["shift_gt1"] = df.abs_delta_nt > 1
            metrics = [
                *COMMON,
                "shift_gt1",
                "native_nt",
                "predicted_nt",
                "step_response",
                "interaction_nt",
            ]
            check(
                df.step_response.isna().equals(df.target.eq(TARGETS[0])),
                "broken padding grid",
            )
        check(
            len(df) == len(job.panel) * len(job.arms) * expected
            and df.groupby(keys).size().eq(len(job.panel)).all()
            and set(df[ID]) == set(job.panel.index),
            "incomplete stage " + stage,
        )
        publish(job.out, stage, df, keys, metrics)


@torch.no_grad()
def replay(job, device):
    """Load each requested validation chunk once and restore C2 and C5 in turn."""
    from matched_features import paired_replay, publish_contrasts

    batch = job.plan["batch"]
    width = job.plan["settings"]["chunk_size_samples"]
    raw = cached_chunks(job.src, job.entries, job.selected, width)
    if hasattr(job, "ref"):
        panel = job.panel.join(job.design)
        save_table(job.panel.reset_index(), job.out / "panel.tsv")
        signals = raw[job.selected.index.get_indexer(panel.index)]
    if job.pairs is not None:
        save_table(job.pairs, job.out / "pairs.tsv")
        controls = raw[job.selected.index.get_indexer(job.pair_ids)]
    all_parts = {s: [] for s in job.stages if s in ("p0", "p1", "p2", "p3")}
    contrasts = {s: [] for s in job.stages if s in ("p4", "p5")}
    for tag, mode in job.arms:
        model = restore(job, tag, mode, device)
        enc = model.basecaller.encoder
        check(
            model.basecaller.stride == GRID
            and enc.upsample.scale_factor == 2
            and len(list(enc.transformer_encoder.children())) == 18,
            "unexpected Bonito encoder",
        )
        if all_parts:
            parts = {s: [] for s in all_parts}
            for start in range(0, len(panel), batch):
                sl = slice(start, start + batch)
                rows = panel.iloc[sl]
                speed = torch.tensor(
                    rows.s_local.to_numpy(), device=device, dtype=torch.float32
                )
                long_batch(model, rows, signals[sl], speed, job.ref.loc[tag], parts)
                print(tag, "long", start + len(rows), "/", len(panel))
            for stage, blocks in parts.items():
                all_parts[stage].append(
                    pd.concat(blocks, ignore_index=True).assign(model=tag)
                )
        if contrasts:
            paired_replay(model, tag, job, controls, device, contrasts)
        del model
    publish_long(job, all_parts)
    publish_contrasts(job, contrasts)

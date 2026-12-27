"""Same-read Gate maps, position controls and local derivatives for stage VII."""

import numpy as np
import pandas as pd
import torch
from cohort import NT, check
from curves import summarize
from insertions import GRID, observe, surrogate
from long_replay import aligned, contributions
from measures import save_table
from paired import cached_chunks
from transition_replay import resize
from window_metrics import ID, publish
from window_replay import restore

CUTS = {"early": 80, "original": None, "late": 360}
DELTA = 100
MASS = [
    "delta_nt",
    "inserted_nt",
    "prefix_delta_nt",
    "suffix_delta_nt",
    "retained_delta_nt",
    "response",
    "status_changed",
    "new_zero",
    "new_failure",
]


def inspect_gate(model, x, n, speed):
    """Capture the exact pre-sigmoid logit [B,T] on the same frozen forward."""
    logits = []

    def grab(_mod, _args, out):
        """Capture before sigmoid without changing the model."""
        logits.append(out.squeeze(-1))

    with model.length_head.gate_proj.register_forward_hook(grab):
        obs = observe(model, x, n, speed)
    check(
        len(logits) == 1
        and torch.allclose(
            logits[0].sigmoid(), obs.out.length.frame_poly_prob, rtol=0, atol=1e-6
        ),
        "invalid Gate logits",
    )
    return obs, logits[0].cpu().numpy()


def sensitivity(rows, obs, logits, condition):
    """Local d(predicted nt)/d(logit) at beta=0 without backpropagating a loss."""
    records = []
    for i, row in enumerate(rows.itertuples()):
        gate, rate = obs.frames[i]
        z = logits[i, : len(gate)].astype(float)
        check(np.isfinite(z).all(), "nonfinite Gate logit")
        # Compare realized slopes with a stable float64 reference.
        exp = np.exp(-np.abs(z))
        stable = exp / (1 + exp) ** 2
        unit = row.nt_per_unit * rate
        slope = gate * (1 - gate)
        for phase, ix in (
            ("all", slice(None)),
            ("even", slice(0, None, 2)),
            ("odd", slice(1, None, 2)),
        ):
            if not len(z[ix]):
                continue
            records.append(
                dict(
                    read_id=row.Index,
                    nominal_length_nt=getattr(row, NT),
                    condition=condition,
                    phase=phase,
                    frames=len(z[ix]),
                    logit_mean=z[ix].mean(),
                    gate_mean=gate[ix].mean(),
                    low=(gate[ix] <= 0.001).mean(),
                    high=(gate[ix] >= 0.999).mean(),
                    zero_slope=(slope[ix] == 0).mean(),
                    mean_slope=slope[ix].mean(),
                    abs_logit_gt10=(abs(z[ix]) > 10).mean(),
                    derivative_nt=(slope * unit)[ix].sum(),
                    reference_derivative_nt=(stable * unit)[ix].sum(),
                    status=obs.calls[i],
                    failure=obs.calls[i] == "failure",
                )
            )
    return pd.DataFrame(records)


def frame_map(rows, old, new, cuts):
    """Align retained frames on the edited grid, keeping the last partial frame."""
    blocks = []
    for i, row in enumerate(rows.itertuples()):
        g, r = old.frames[i]
        h, s = new.frames[i]
        cut = cuts[i]
        j = np.arange(len(g))
        k = np.where(j < cut, j, j + DELTA)
        change = (h[k] * s[k] - g * r) * row.nt_per_unit
        blocks.append(
            pd.DataFrame(
                dict(
                    read_id=row.Index,
                    nominal_length_nt=getattr(row, NT),
                    frame=j,
                    long_frame=k,
                    cut_frame=cut,
                    side=np.where(j < cut, "prefix", "suffix"),
                    phase=j % 2,
                    from_long_end=len(h) - 1 - k,
                    short_gate=g,
                    long_gate=h[k],
                    gate_drop=g - h[k],
                    delta_nt=change,
                    abs_start_gap=abs(g - h[: len(g)]),
                    abs_end_gap=abs(g - h[DELTA:]),
                )
            )
        )
    return pd.concat(blocks, ignore_index=True)


def controls(small, large, seed):
    """Move the exact stage VI insertion and its phase surrogate to the same cuts."""
    x, n, cuts = small
    y, m, _ = large
    width = DELTA * GRID
    donor = np.stack([signal[c : c + width] for signal, c in zip(y, cuts, strict=True)])
    rng = np.random.default_rng(seed)
    random = np.stack([surrogate(block, rng) for block in donor])
    for position, fixed in CUTS.items():
        new_cuts = cuts if fixed is None else np.full_like(cuts, fixed * GRID)
        check(
            ((new_cuts > 0) & (new_cuts < n)).all()
            and (new_cuts % (2 * GRID) == 0).all(),
            "invalid insertion position",
        )
        for method, material in (("copied", donor), ("phase_random", random)):
            edited = np.zeros_like(x)
            for i, c in enumerate(new_cuts):
                edited[i, : m[i]] = np.concatenate(
                    [x[i, :c], material[i], x[i, c : n[i]]]
                )
            if position == "original" and method == "copied":
                check(np.array_equal(edited, y), "stage VI insertion mismatch")
            yield position, method, edited, new_cuts // GRID


def long_batch(model, rows, x, speed, anchor, seed, parts):
    """Anchor the two widths and reconstruct all three stage VI mass components."""
    small = resize(rows, x, 400)
    large = resize(rows, x, 500)
    cuts, added = aligned(small, large)
    check(added == DELTA, "changed duration step")
    old, z = inspect_gate(model, *small[:2], speed)
    new, w = inspect_gate(model, *large[:2], speed)
    base = contributions(rows, old, new, new, cuts, added)
    cols = [
        "cut_frame",
        "short_frames",
        "long_frames",
        "short_nt",
        "long_nt",
        "inserted_nt",
        "prefix_delta_nt",
        "suffix_delta_nt",
    ]
    check(
        np.allclose(base[cols], anchor[cols], atol=0.01, rtol=0)
        and np.array_equal(old.calls, anchor.short_status)
        and np.array_equal(new.calls, anchor.long_status),
        "stage VI anchor drift",
    )
    if "p0" in parts:
        frames = frame_map(rows, old, new, cuts)
        parts["p0"].append(frames)
    if "p1" in parts:
        for pos, method, y, k in controls(small, large, seed):
            obs = (
                new
                if (pos, method) == ("original", "copied")
                else observe(model, y, large[1], speed)
            )
            df = contributions(rows, old, obs, obs, k, added)
            # Compare the same outer regions at all three cuts.
            prefix = []
            suffix = []
            for i, ((g, r), (h, s)) in enumerate(
                zip(old.frames, obs.frames, strict=True)
            ):
                delta = h * s
                mass = g * r
                unit = rows.nt_per_unit.iloc[i]
                prefix.append((delta[:64] - mass[:64]).sum() * unit)
                suffix.append((delta[-32:] - mass[-32:]).sum() * unit)
            parts["p1"].append(
                df.assign(
                    position=pos,
                    method=method,
                    status_changed=old.calls != obs.calls,
                    first64_delta_nt=prefix,
                    last32_delta_nt=suffix,
                    vs_original_nt=obs.values - new.values,
                )
            )
    if "p2" in parts:
        parts["p2"].extend(
            [
                sensitivity(rows, old, z, "short400"),
                sensitivity(rows, new, w, "long500"),
            ]
        )


def native_anchor(obs, rows, tag):
    """Verify that the correct C2/C5 endpoint, chunk and mask have been replayed."""
    diff = abs(obs.values - rows[tag + "_predicted_nt"].to_numpy())
    check(
        (diff <= 0.01).all()
        and np.array_equal(obs.calls, rows[tag + "_status"])
        and np.allclose(
            [g.sum() for g, _ in obs.frames],
            rows[tag + "_gate_frames"],
            rtol=0,
            atol=0.01,
        ),
        f"{tag} native endpoint drift (max {diff.max():.6g} nt)",
    )


def outputs(job, parts):
    """Keep paired frame maps and summarize read-weighted effects by treatment."""
    for stage, blocks in parts.items():
        df = pd.concat(blocks, ignore_index=True)
        if stage == "p0":
            keys = ["model", ID, NT, "side"]
            check(
                not df.duplicated(["model", ID, "frame"]).any(),
                "duplicate retained frame",
            )
            save_table(df, job.out / "p0_frames.tsv")
            grouped = df.groupby(keys, as_index=False, sort=False)
            per_read = grouped.agg(
                frames=("frame", "size"),
                delta_nt=("delta_nt", "sum"),
                gate_drop=("gate_drop", "mean"),
                abs_start_gap=("abs_start_gap", "mean"),
                abs_end_gap=("abs_end_gap", "mean"),
            )
            publish(
                job.out,
                stage,
                per_read,
                ["model", "side"],
                ["frames", "delta_nt", "gate_drop", "abs_start_gap", "abs_end_gap"],
            )
            for column in ("frame", "from_long_end"):
                save_table(
                    summarize(
                        df,
                        ["model", "side", column],
                        ["short_gate", "long_gate", "gate_drop", "delta_nt"],
                    ),
                    job.out / f"p0_by_{column}.tsv",
                )
        elif stage == "p1":
            check(
                len(df) == len(job.panel) * len(job.arms) * len(CUTS) * 2,
                "incomplete P1 grid",
            )
            publish(
                job.out,
                stage,
                df,
                ["model", "position", "method"],
                [*MASS, "first64_delta_nt", "last32_delta_nt", "vs_original_nt"],
            )
        else:
            publish(
                job.out,
                stage,
                df,
                ["model", "condition", "phase"],
                [
                    "frames",
                    "logit_mean",
                    "gate_mean",
                    "low",
                    "high",
                    "abs_logit_gt10",
                    "zero_slope",
                    "mean_slope",
                    "derivative_nt",
                    "reference_derivative_nt",
                    "failure",
                ],
            )


@torch.no_grad()
def replay(job, device):
    """Reuse cached chunks, and share one natural forward across P3–P5."""
    from readout_metrics import natural_replay

    width = job.plan["settings"]["chunk_size_samples"]
    raw = cached_chunks(job.src, job.entries, job.selected, width)
    batch = job.plan["batch"]

    def batches(rows):
        """Select cached rows in original order, preserving suffix padding."""
        order = job.selected.index.get_indexer(rows.index)
        check((order >= 0).all(), "missing cached row")
        for start in range(0, len(rows), batch):
            sl = slice(start, start + batch)
            group = rows.iloc[sl]
            speed = torch.tensor(
                group.s_local.to_numpy(), device=device, dtype=torch.float32
            )
            yield start, group, raw[order[sl]], speed

    if job.pair_ids is not None:
        controls = job.full.loc[job.pair_ids].copy()
        controls["nt_per_unit"] = GRID / controls.s_local.clip(
            *job.plan["model_config"]["s_local_clamp"]
        )
        save_table(controls.reset_index(), job.out / "p2_controls.tsv")
    parts = {s: [] for s in job.stages if s in ("p0", "p1", "p2")}
    natural = []
    for tag, mode in job.arms:
        model = restore(job, tag, mode, device)
        check(
            model.basecaller.stride == GRID
            and not model.training
            and model.basecaller.encoder.upsample.scale_factor == 2,
            "unexpected model grid",
        )
        if job.long:
            chunks = {s: [] for s in parts}
            for start, rows, x, speed in batches(job.panel.join(job.design)):
                anchor = job.anchor.loc[tag].loc[rows.index]
                long_batch(
                    model, rows, x, speed, anchor, job.shuffle_seed + start, chunks
                )
                print(tag, "long", start + len(rows), "/", len(job.panel))
            if job.pair_ids is not None:
                for _, rows, x, speed in batches(controls):
                    obs, z = inspect_gate(model, x, rows.samples.to_numpy(), speed)
                    native_anchor(obs, rows, tag)
                    df = sensitivity(rows, obs, z, "matched")
                    df["condition"] = np.where(
                        df[NT].eq(0), "matched_zero", "matched_positive"
                    )
                    chunks["p2"].append(df)
            for stage, blocks in chunks.items():
                parts[stage].append(
                    pd.concat(blocks, ignore_index=True).assign(model=tag)
                )
        if job.natural is not None:
            natural.append(natural_replay(job, model, tag, batches(job.natural)))
        del model
    outputs(job, parts)
    if natural:
        from readout_metrics import evaluate

        evaluate(job, natural)

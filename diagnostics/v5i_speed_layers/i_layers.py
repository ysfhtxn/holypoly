"""Frozen, masked D4 activations and held-file centroid readouts."""

import numpy as np
import pandas as pd
import torch
from cohort import FILE, NT, check
from d_metrics import detector
from e_replay import restore, verify
from encoder_trace import capture
from g_metrics import GRID, ID, SIZE
from g_replay import observe
from h_replay import fixed_inputs
from i_signals import DOSES, LAYERS, segment
from perturb import native_forward


def pooled(states, counts, layer):
    """Average valid pre-upsampling tokens [B,T,C] for each input, excluding pads."""
    tensor = states[f"transformer_{layer:02d}"]
    n = (counts + 1) // 2
    check(
        tensor.ndim == 3
        and len(tensor) == len(n)
        and (n > 0).all()
        and n.max() <= tensor.size(1),
        "invalid Transformer pooling grid",
    )
    size = torch.as_tensor(n, device=tensor.device)[:, None]
    valid = torch.arange(tensor.size(1), device=tensor.device)[None, :] < size
    return tensor.masked_fill(~valid[..., None], 0).sum(1) / size


def vectors(states, counts):
    """Move only compact [B,C] means off the GPU."""
    x = (
        torch.stack([pooled(states, counts, k) for k in LAYERS], dim=1)
        .float()
        .cpu()
        .numpy()
    )
    check(np.isfinite(x).all(), "nonfinite features")
    return x


def inputs(rows, raw, width):
    """Pack a native batch on its original coordinate and zero-padding grid."""
    x = np.zeros((len(rows), width), np.float32)
    for i, r in enumerate(rows.itertuples()):
        chunk = segment(raw, r.Index, r.chunk_start_sample, r.chunk_end_sample)
        x[i, : len(chunk)] = chunk
    return x


def native(model, rows, x, device, features):
    """Verify original D4 values before any activation comparisons."""
    with capture(model, features) as states:
        output, _, speed = native_forward(model, rows, x, rows, device)
    counts = rows.valid_frames.to_numpy()
    verify(output, counts, rows.alpha.iloc[0])
    return speed, vectors(states, counts) if features else None


def distance(a, b):
    """Cosine distance on equally pooled tokens, separately per layer."""
    x = a.astype(float)
    y = b.astype(float)
    norm = np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1)
    check((norm > 0).all(), "zero feature vector")
    return (1 - np.clip((x * y).sum(-1) / norm, -1, 1)).ravel()


def contrast(job, model, rows, raw, device):
    """Measure same-duration donor gaps and within-donor response to extension."""
    x = inputs(rows, raw, job.plan["settings"]["chunk_size_samples"])
    speed, _ = native(model, rows, x, device, False)
    heads = np.zeros((len(rows), SIZE), np.float32)
    for i, r in enumerate(rows.itertuples()):
        if r.supported:
            heads[i] = segment(raw, r.Index, r.head_start, r.donor_end)
    valid = rows.supported.to_numpy()
    baseline = {}
    for frames in DOSES:
        a, b, n = fixed_inputs(rows, x, heads, frames)
        refs = job.controls.xs(frames, level="frames").loc[rows.index]
        check(refs.supported.equals(rows.supported), "V5-H support drift")
        means = {}
        for key, signal in (("platform", a), ("head", b)):
            with capture(model, True) as states:
                obs = observe(model, signal, n, rows, speed)
            check(
                np.allclose(
                    obs.values[valid], refs.loc[valid, key + "_nt"], atol=0.01, rtol=0
                )
                and np.array_equal(obs.calls[valid], refs.loc[valid, key + "_status"]),
                "V5-H donor replay drift",
            )
            means[key] = vectors(states, (n + GRID - 1) // GRID)
            del states, obs
        if not baseline:
            baseline = means
        repeated = refs.reset_index().loc[
            :, [ID, NT, "supported", "reason", "gate_gap", "gap_nt"]
        ]
        data = repeated.iloc[np.repeat(np.arange(len(rows)), len(LAYERS))].copy()
        data["frames"] = frames
        data["layer"] = np.tile(LAYERS, len(rows))
        data["content_gap"] = distance(means["platform"], means["head"])
        for key in ("platform", "head"):
            data[key + "_duration_gap"] = distance(means[key], baseline[key])
        fields = ["content_gap", "platform_duration_gap", "head_duration_gap"]
        data.loc[~data.supported, fields] = np.nan
        yield data


def probe(rows, matrix, label):
    """Calibrate zero and positive nominal-length centroids on other files only."""
    x = np.asarray(matrix, dtype=float)
    check(np.isfinite(x).all() and len(rows) == len(x), "invalid probe vectors")
    valid = ~rows.failure.to_numpy()
    calls = detector(rows[valid], x[valid], 150).reindex(rows.index)
    target = rows[NT].to_numpy()
    lengths = np.sort(np.unique(target[target > 0]))
    selected = np.full(len(x), np.nan)
    for name in rows[FILE].unique():
        held = rows[FILE].eq(name).to_numpy()
        means = []
        for length in lengths:
            take = valid & ~held & (target == length)
            check(take.any(), "missing positive calibration stratum")
            means.append(x[take].mean(0))
        centers = np.stack(means)
        cost = (centers**2).sum(1) - 2 * x[held] @ centers.T
        selected[held] = lengths[cost.argmin(1)]
    check(np.isfinite(selected).all(), "incomplete held-out predictions")
    failure = rows.failure
    zero = calls.early_status.eq("zero_nt") & ~failure
    pos = rows[NT].gt(0) & ~failure
    estimated = pd.Series(selected, index=rows.index).mask(failure)
    combined = estimated.mask(zero, 0)
    return (
        rows[[FILE, NT, "quality_tier", "failure", "failure_reason", "position"]]
        .assign(
            layer=label,
            calibration_n=calls.calibration_n,
            zero_score=calls.score,
            threshold=calls.threshold,
            called_zero=zero,
            zero_missed=rows[NT].eq(0) & ~zero & ~failure,
            positive_zero=zero & pos,
            positive_nt=estimated,
            combined_nt=combined,
            positive_abs_nt=(estimated - rows[NT]).abs().where(pos),
            combined_abs_nt=(combined - rows[NT]).abs(),
            positive_hit=pos & estimated.eq(rows[NT]),
            combined_hit10=(combined - rows[NT]).abs().le(10),
        )
        .reset_index()
    )


def probes(rows, x):
    """Compare seven feature layers with duration-only and speed-adjusted controls."""
    items = [probe(rows, x[:, i, :], f"T{k:02d}") for i, k in enumerate(LAYERS)]
    for name, measure in (
        ("frames", rows.valid_frames),
        ("duration_nt", rows.valid_frames * rows.nt_per_unit),
    ):
        items.append(probe(rows, measure.to_numpy()[:, None], name))
    frame = pd.concat(items, ignore_index=True)

    def summary(keys):
        """Separate status and positive-only results from combined calls."""
        return (
            frame.groupby(["layer", *keys])
            .agg(
                n=(ID, "size"),
                failure=("failure", "sum"),
                zero_n=(NT, lambda z: z.eq(0).sum()),
                zero_missed=("zero_missed", "sum"),
                positive_zero=("positive_zero", "sum"),
                positive_n=("positive_abs_nt", "count"),
                positive_exact=("positive_hit", "sum"),
                positive_abs_nt=("positive_abs_nt", "mean"),
                within10=("combined_hit10", "sum"),
                mean_abs_nt=("combined_abs_nt", "mean"),
            )
            .reset_index()
        )

    return dict(
        p4_reads=frame,
        p4_summary=summary([]),
        p4_by_length=summary([NT]),
        p4_by_file=summary([FILE]),
    )


@torch.no_grad()
def replay(job, raw, device):
    """Share one D4 restore across matched donor sweeps and natural inputs."""
    print("Restoring D4")
    model = restore(job, "d4", device)
    batch = job.plan["batch"]
    tables = {}
    check(
        len(list(model.basecaller.encoder.transformer_encoder.children())) == 18,
        "expected 18 encoder blocks",
    )
    if "p3" in job.stages:
        parts = []
        for start in range(0, len(job.panel), batch):
            rows = job.panel.iloc[start : start + batch]
            parts.extend(contrast(job, model, rows, raw, device))
            print("P3", start + len(rows), "/", len(job.panel))
        data = pd.concat(parts, ignore_index=True)
        check(
            not data.duplicated([ID, "layer", "frames"]).any()
            and len(data) == len(job.panel) * len(LAYERS) * len(DOSES),
            "incomplete donor grid",
        )
        summary = (
            data.groupby(["layer", "frames"])
            .agg(
                n=(ID, "size"),
                used=("supported", "sum"),
                content_gap=("content_gap", "mean"),
                platform_duration_gap=("platform_duration_gap", "mean"),
                head_duration_gap=("head_duration_gap", "mean"),
            )
            .reset_index()
        )
        tables.update(p3_reads=data, p3_summary=summary)
    if "p4" in job.stages:
        pieces = []
        for start in range(0, len(job.natural), batch):
            rows = job.natural.iloc[start : start + batch]
            x = inputs(rows, raw, job.plan["settings"]["chunk_size_samples"])
            _, features = native(model, rows, x, device, True)
            pieces.append(features)
            if start % 128 == 0 or start + batch == len(job.natural):
                print("P4", start + batch, "/", len(job.natural))
        tables.update(probes(job.natural, np.concatenate(pieces)))
    return tables

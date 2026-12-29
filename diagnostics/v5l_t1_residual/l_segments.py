"""Replay only the matched D4 panel and compare valid-token thirds of T1."""

import numpy as np
import pandas as pd
from cohort import check
from g_metrics import ID
from l_pairs import probe

REGIONS = ("start", "middle", "end")


def pool(tensor, frames):
    """Mean-pool three non-overlapping thirds of valid [read,token,channel] T1."""
    import torch

    counts = (np.asarray(frames) + 1) // 2
    check(
        tensor.ndim == 3
        and len(counts) == len(tensor)
        and counts.min() >= 3
        and counts.max() <= tensor.shape[1],
        "invalid T1 grid",
    )
    n = torch.as_tensor(counts, device=tensor.device)[:, None]
    index = torch.arange(tensor.shape[1], device=tensor.device)[None, :]
    values = {}
    for i, name in enumerate(REGIONS):
        left, right = n * i // 3, n * (i + 1) // 3
        used = (index >= left) & (index < right)
        values[name] = tensor.masked_fill(~used[..., None], 0).sum(1) / (right - left)
    values["T01"] = tensor.masked_fill((index >= n)[..., None], 0).sum(1) / n
    return {name: v.float().cpu().numpy() for name, v in values.items()}


def segments(job, raw, device):
    """Verify native predictions, Gate integral and pooled T1 correspondence."""
    import torch
    from e_replay import restore, verify
    from encoder_trace import capture
    from i_layers import inputs
    from perturb import native_forward

    model = restore(job, "d4", device)
    batch = job.plan["batch"]
    pieces = []
    with torch.no_grad():
        for start in range(0, len(job.natural), batch):
            rows = job.natural.iloc[start : start + batch]
            signal = inputs(rows, raw, job.plan["settings"]["chunk_size_samples"])
            with capture(model, True) as states:
                output, _, _ = native_forward(model, rows, signal, rows, device)
            frames = rows.valid_frames.to_numpy()
            verify(output, frames, rows.alpha.iloc[0])
            pieces.append(pool(states["transformer_01"], frames))
            del output, states
            print("T1 segments", start + len(rows), "/", len(job.natural))
    vectors = {k: np.concatenate([part[k] for part in pieces]) for k in pieces[0]}
    position = job.scores.index.get_indexer(job.natural.index)
    check((position >= 0).all(), "missing archived T1 read")
    ref = job.early[position]
    error = np.linalg.norm(vectors["T01"] - ref, axis=1) / np.maximum(
        np.linalg.norm(ref, axis=1), 1e-12
    )
    check(
        np.isfinite(error).all() and error.max() <= 1e-3,
        f"pooled T1 replay drift, max relative L2 {error.max()}",
    )
    result = probe(job, "p3", job.natural, job.probe_pairs, vectors)
    n = (job.natural.valid_frames.to_numpy() + 1) // 2
    result["p3_replay"] = pd.DataFrame(
        {
            ID: job.natural.index,
            "tokens": n,
            "start_tokens": n // 3,
            "middle_tokens": 2 * n // 3 - n // 3,
            "end_tokens": n - 2 * n // 3,
            "relative_l2": error,
        }
    )
    return result

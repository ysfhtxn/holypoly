"""Read and coordinate checks, exact signal edits, and duration-only baselines."""

import json

import numpy as np
import pandas as pd
from cohort import NT, check
from insertions import GRID
from platforms import BACKGROUND

SIZE = BACKGROUND * GRID
ID = "read_id"
MODES = ("head_center", "head_tiled", "upstream")
ORDER = ("reverse", "shuffle", "block_shuffle")
LAYOUTS = ("left", "both", "right")


def design(panel, donors, width):
    """Align the single matching span to the chunk, retaining unsupported head rows."""
    rows = panel.copy()
    rows["samples"] = rows.chunk_end_sample - rows.chunk_start_sample
    spans = [json.loads(x) for x in rows.matching_spans]
    check(
        all(len(s) == 1 for s in spans), "expected one matched platform per panel read"
    )
    rows["left"] = [s[0][0] for s in spans] - rows.chunk_start_sample
    rows["right"] = [s[0][1] for s in spans] - rows.chunk_start_sample
    rows["span"] = rows.right - rows.left
    check(
        rows.left.ge(0).all()
        and rows.right.le(rows.samples).all()
        and rows.span.gt(0).all()
        and rows.samples.le(width).all(),
        "invalid platform coordinates",
    )
    rows["reason"] = "not_requested" if donors is None else donors.p3_reason.fillna("")
    rows["supported"] = rows.reason.eq("")
    rows["head_start"] = (
        rows.chunk_start_sample if donors is None else donors.head_start_sample
    )
    rows["donor_end"] = rows.head_start + SIZE
    rows["continuous_ok"] = rows.supported & rows.donor_end.ge(rows.span)
    rows["fetch_start"] = rows.chunk_start_sample
    rows.loc[rows.supported, "fetch_start"] = rows.head_start
    rows.loc[rows.continuous_ok, "fetch_start"] = rows.donor_end - rows.span
    good = rows[rows.supported]
    check(
        good.span.ge(SIZE).all()
        and good.donor_end.le(good.chunk_start_sample).all()
        and good.head_start.ge(0).all()
        and (good.samples + SIZE <= width).all()
        and rows.fetch_start.ge(0).all()
        and (donors is None or len(good) > 0),
        "invalid donor geometry or padding",
    )
    return rows


def load_inputs(job):
    """Gather one standardized float32 range per read."""
    from paired import cached_chunks

    rows = job.panel
    scan = rows.assign(chunk_start_sample=rows.fetch_start)
    width = job.plan["settings"]["chunk_size_samples"]
    data = cached_chunks(
        job.cache,
        job.entries,
        scan,
        int((rows.chunk_end_sample - rows.fetch_start).max()),
    )
    x = np.zeros((len(rows), width), np.float32)
    heads = np.zeros((len(rows), SIZE), np.float32)
    upstream = []
    for i, row in enumerate(rows.itertuples()):
        off = row.chunk_start_sample - row.fetch_start
        x[i, : row.samples] = data[i, off : off + row.samples]
        end = row.donor_end - row.fetch_start
        if row.supported:
            heads[i] = data[i, end - SIZE : end]
        upstream.append(
            data[i, end - row.span : end].copy() if row.continuous_ok else None
        )
    return x, heads, upstream


def edits(rows, x, heads, upstream, mode, seed):
    """Edit the platform only, keeping duration, sample order outside it and padding."""
    check(mode in MODES + ORDER, "unknown content treatment")
    y = x.copy()
    bounds = []
    for i, row in enumerate(rows.itertuples()):
        a, b = row.left, row.right
        reason = ""
        if mode in MODES and not row.supported:
            reason = row.reason
        elif mode == "upstream" and not row.continuous_ok:
            reason = "insufficient_upstream"
        elif mode == "head_center":
            a += (row.span - SIZE) // 2
            b = a + SIZE
            y[i, a:b] = heads[i]
        elif mode == "head_tiled":
            y[i, a:b] = np.resize(heads[i], row.span)
        elif mode == "upstream":
            check(
                upstream[i] is not None and len(upstream[i]) == row.span,
                "short upstream",
            )
            y[i, a:b] = upstream[i]
        elif mode == "reverse":
            y[i, a:b] = x[i, a:b][::-1]
        else:
            # Preserve the permutation across single-stage, smoke and full runs.
            rng = np.random.default_rng([seed, int(row.position)])
            if mode == "shuffle":
                y[i, a:b] = rng.permutation(x[i, a:b])
            else:
                step = 2 * GRID
                stop = a + row.span // step * step
                blocks = x[i, a:stop].reshape(-1, step)
                y[i, a:stop] = rng.permutation(blocks, axis=0).ravel()
                b = stop
        bounds.append((a, b, reason))
    return y, bounds


def flank(rows, x, heads, size, layout):
    """Split one head fragment by layout name or an explicit left sample count."""
    if isinstance(layout, int):
        left = layout
    else:
        check(size in (SIZE // 2, SIZE) and layout in LAYOUTS, "invalid flank")
        left = {"left": size, "right": 0, "both": size // 2}[layout]
    check(0 <= left <= size and 0 < size <= SIZE, "invalid flank")
    check(left % (2 * GRID) == size % (2 * GRID) == 0, "phase mismatch")
    y = x.copy()
    sizes = rows.samples.to_numpy(copy=True)
    for i, row in enumerate(rows.itertuples()):
        if row.supported:
            n = row.samples
            check(n + size <= x.shape[1], "flank exceeds padding")
            y[i, : n + size] = np.r_[heads[i, :left], x[i, :n], heads[i, left:size]]
            sizes[i] += size
    return y, sizes, left


def mass(frames, unit, n, a, b):
    """Allocate Gate × Rate mass by overlap with [a,b), including partial end bins."""
    g, r = frames
    lo = np.arange(len(g)) * GRID
    hi = np.minimum(lo + GRID, n)
    overlap = np.maximum(0, np.minimum(hi, b) - np.maximum(lo, a))
    check(
        0 <= a <= b <= n and (hi > lo).all() and overlap.sum() == b - a,
        "unaligned mass",
    )
    return float(unit * np.dot(g * r, overlap / (hi - lo)))


def baselines(job):
    """Compare raw duration, supported platform duration and D4 on common rows."""
    df = job.audit.reset_index().copy()
    lengths = df.chunk_end_sample - df.chunk_start_sample
    observed = []
    for row in df.itertuples():
        prev = row.chunk_start_sample
        n = 0
        for a, b in json.loads(row.matching_spans):
            check(prev <= a < b <= row.chunk_end_sample, "overlapping platform spans")
            n += b - a
            prev = b
        observed.append(n)
    check(
        df.platform_samples.eq(observed).all()
        and df.has_platform.eq(df.platform_samples.gt(0)).all()
        and df.valid_frames.eq((lengths + GRID - 1) // GRID).all()
        and np.allclose(
            df.gate_sum * GRID * df.alpha / df.s_used,
            df.predicted_nt,
            atol=0.01,
            rtol=0,
        ),
        "platform duration or regression mismatch",
    )
    df["candidate_nt"] = lengths / df.s_used
    df["platform_nt"] = df.platform_samples.where(df.has_platform) / df.s_used
    df["scaled_platform_nt"] = df.alpha * df.platform_nt
    df["paired"] = df.has_platform & ~df.failure
    pieces = []
    for method in ("candidate", "platform", "open", "scaled_platform", "predicted"):
        value = df[method + "_nt"]
        err = value - df[NT]
        pieces.append(
            df[
                [
                    ID,
                    NT,
                    "quality_tier",
                    "focus",
                    "zero",
                    "failure",
                    "paired",
                    "has_platform",
                ]
            ].assign(
                method=method,
                estimate_nt=value,
                bias_nt=err,
                abs_nt=abs(err),
                hit10=abs(err) <= 10,
                to_d4_nt=abs(value - df.predicted_nt),
                gain_vs_d4_nt=df.predicted_abs_nt - abs(err),
            )
        )
    all_rows = pd.concat(pieces, ignore_index=True)

    def summary(keys, paired=True):
        """Compare equal denominators and report missing support."""
        records = []
        for key, g in all_rows.groupby(["method", *keys], dropna=False):
            valid = g[g.paired] if paired else g[~g.failure & g.estimate_nt.notna()]
            records.append(
                dict(
                    zip(["method", *keys], key, strict=True),
                    n=len(g),
                    used=len(valid),
                    no_platform=(~g.has_platform).sum(),
                    zero=g.zero.sum(),
                    failure=g.failure.sum(),
                    mean_nt=valid.estimate_nt.mean(),
                    bias_nt=valid.bias_nt.mean(),
                    mean_abs_nt=valid.abs_nt.mean(),
                    median_abs_nt=valid.abs_nt.median(),
                    within10=valid.hit10.mean(),
                    mean_to_d4_nt=valid.to_d4_nt.mean(),
                    gain_vs_d4_nt=valid.gain_vs_d4_nt.mean(),
                )
            )
        return pd.DataFrame(records)

    return dict(
        p5_reads=df,
        p5_summary=summary([NT]),
        p5_by_quality=summary([NT, "quality_tier"]),
        p5_by_focus=summary([NT, "focus"]),
        p5_available=summary([NT], False),
    )

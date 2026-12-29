"""Bounded validation selections, one cached read per ID and boundary diagnostics."""

import json

import numpy as np
import pandas as pd
from cohort import FILE, NT, check
from g_metrics import GRID, ID
from paired import cached_chunks
from timing import METHODS

WINDOWS = (96, 192, 384)
HISTORY = max(WINDOWS)
DOSES = (96, 208, 320, 384)
LAYERS = (1, 4, 8, 12, 14, 16, 18)


def natural_batches(scores, plan, smoke):
    """Select original batches per length independently of predictions."""
    batch = plan["batch"]
    order = scores[NT].to_numpy()
    groups = order[: len(order) // batch * batch].reshape(-1, batch)
    rng = np.random.default_rng(plan["training_seed"])
    blocks = 1 if smoke else 8
    indices = []
    for length in sorted(set(order)):
        choices = rng.permutation(np.flatnonzero((groups == length).all(1)))
        check(len(choices) >= blocks, "not enough full batches")
        indices.extend(choices[:blocks])
    pos = (np.sort(indices)[:, None] * batch + np.arange(batch)).ravel()
    rows = scores.iloc[pos].copy()
    check(rows.groupby(NT)[FILE].nunique().ge(2).all(), "insufficient file coverage")
    return rows.assign(position=pos, nt_per_unit=GRID / rows.s_used)


def cases_for(long, grid, smoke):
    """Find V5-H's difficult reads and verify the six unit-scale ceilings."""
    cases = long[long.focus].copy()
    timing = grid[grid[ID].isin(cases.index) & grid.scale.eq("unit")].copy()
    check(
        set(timing.method) == set(METHODS)
        and timing.usable.all()
        and not timing.duplicated([ID, "method"]).any()
        and len(timing) == len(cases) * len(METHODS)
        and cases.at_read_end.all()
        and cases[NT].eq(150).all(),
        "incomplete timing or read-end evidence",
    )
    ref = cases.loc[timing[ID]]
    ceiling = ref.valid_frames.to_numpy() * GRID / timing.speed
    fixed = ref.gate_sum.to_numpy() * GRID / timing.speed
    check(
        np.allclose(ceiling, timing.open_nt, atol=0.01, rtol=0)
        and np.allclose(fixed, timing.fixed_nt, atol=0.01, rtol=0)
        and timing.limited.eq(ceiling.lt(140)).all(),
        "invalid V5-H ceilings",
    )
    cases["best_open_nt"] = timing.groupby(ID).open_nt.max()
    cases["best_fixed_nt"] = timing.groupby(ID).fixed_nt.max()
    check(
        cases.always_limited.eq(cases.best_open_nt.lt(140)).all()
        and cases.unit_hit.eq(cases.unit_alpha_nt.between(140, 160)).all(),
        "different V5-H hard subset",
    )
    cases["stratum"] = np.select(
        [cases.always_limited, cases.unit_hit],
        ["limited_51", "in_band_83"],
        default="other_65",
    )
    if smoke:
        cases = cases.groupby("stratum", sort=False).head(2)
    cases["fetch_start"] = (cases.chunk_start_sample - HISTORY).clip(lower=0)
    return cases, timing[timing[ID].isin(cases.index)].copy()


def selection(job):
    """Union repeated IDs, reading from the earliest requested raw sample."""
    pieces = []
    for name in ("cases", "panel", "natural"):
        rows = getattr(job, name, None)
        if rows is None:
            continue
        start = (
            rows.head_start.where(rows.supported, rows.chunk_start_sample)
            if name == "panel"
            else rows.get("fetch_start", rows.chunk_start_sample)
        )
        check(
            start.notna().all()
            and start.ge(0).all()
            and start.le(rows.chunk_start_sample).all(),
            "invalid raw prefix",
        )
        pieces.append(
            rows[[FILE, "chunk_end_sample"]].assign(
                chunk_start_sample=start.astype(int)
            )
        )
    stacked = pd.concat(pieces)
    groups = stacked.groupby(level=0, sort=False)
    check(
        groups[FILE].nunique().eq(1).all()
        and groups.chunk_end_sample.nunique().eq(1).all(),
        "unmatched cache request",
    )
    return groups.agg(
        {FILE: "first", "chunk_end_sample": "first", "chunk_start_sample": "min"}
    )


def signals(job):
    """Return requested standardized float32 arrays and their raw sample origins."""
    scan = job.scan
    lengths = scan.chunk_end_sample - scan.chunk_start_sample
    x = cached_chunks(job.cache, job.entries, scan, int(lengths.max()))
    return {
        row.Index: (
            row.chunk_start_sample,
            x[i, : row.chunk_end_sample - row.chunk_start_sample],
        )
        for i, row in enumerate(scan.itertuples())
    }


def segment(raw, uid, start, end):
    """Access a checked 0-based half-open interval of the original sample grid."""
    origin, x = raw[uid]
    check(origin <= start < end <= origin + len(x), "window outside cache request")
    return x[start - origin : end - origin]


def boundaries(job, raw):
    """Compare upstream and terminal windows to the same matched platform center."""
    rows = job.cases.copy()
    samples = rows.chunk_end_sample - rows.chunk_start_sample
    rows["min_gap_samples"] = (140 * job.timing.groupby(ID).speed.min() - samples).clip(
        lower=0
    )
    rows["min_gap_ms"] = 1000 * rows.min_gap_samples / rows.sample_rate_hz
    details = []
    for r in rows.itertuples():
        spans = json.loads(r.matching_spans)
        check(len(spans) == 1, "expected one matching span")
        a, b = spans[0]
        start, end = r.chunk_start_sample, r.chunk_end_sample
        check(
            start <= a < b <= end and r.platform_samples == b - a,
            "platform geometry drift",
        )
        for size in WINDOWS:
            mid = (a + b - size) // 2
            for label, left in (
                ("upstream", start - size),
                ("start", start),
                ("end", end - size),
                ("center", mid),
            ):
                rec = dict(
                    read_id=r.Index,
                    stratum=r.stratum,
                    window=label,
                    samples=size,
                    start_sample=left,
                    end_sample=left + size,
                )
                if left < r.fetch_start or b - a < size or left + size > end:
                    details.append(dict(**rec, supported=False, reason="short_window"))
                    continue
                y = segment(raw, r.Index, left, left + size).astype(float)
                center = segment(raw, r.Index, mid, mid + size).astype(float)
                delta = np.sort(y) - np.sort(center)
                details.append(
                    dict(
                        **rec,
                        supported=True,
                        reason="",
                        median_z=np.median(y),
                        mad_z=np.median(abs(y - np.median(y))),
                        median_abs_step_z=np.median(abs(np.diff(y))),
                        distribution_gap_z=np.mean(abs(delta)),
                    )
                )
    windows = pd.DataFrame(details)
    keys = ["stratum", "samples", "window"]
    summary = windows.groupby(keys).agg(
        n=(ID, "size"),
        used=("supported", "sum"),
        median_distribution_gap_z=("distribution_gap_z", "median"),
        median_mad_z=("mad_z", "median"),
        median_abs_step_z=("median_abs_step_z", "median"),
    )
    counts = rows.groupby("stratum").agg(
        n=("focus", "size"),
        gate=("gate_fraction", "mean"),
        duration_ms=("raw_duration_ms", "median"),
        min_gap_ms=("min_gap_ms", "median"),
        local_gap_ms=("raw_gap_ms", "median"),
        best_open_nt=("best_open_nt", "median"),
        uncertain=("uncertain_boundary", "sum"),
        unknown=("right_edge_unknown", "sum"),
        at_end=("at_read_end", "sum"),
        coverage=("platform_coverage", "mean"),
    )
    return dict(
        p2_reads=rows.reset_index(),
        p2_summary=counts.reset_index(),
        p2_windows=windows,
        p2_by_window=summary.reset_index(),
        p2_speeds=job.timing,
    )

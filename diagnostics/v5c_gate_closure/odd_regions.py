"""Localize suppressed C5 odd frames on the archived raw-sample grid."""

import json

import numpy as np
import pandas as pd
from cohort import NT, check
from curves import summarize
from regions import runs

CUT = 0.5
NA = np.nan


def platform_mask(row):
    """Mark archived provisional current spans, with no implicit background labels."""
    start = row.chunk_start_sample
    mask = np.zeros(row.chunk_end_sample - start, dtype=bool)
    last = start
    for left, right in json.loads(row.matching_spans):
        check(
            last <= left < right <= row.chunk_end_sample, "invalid platform intervals"
        )
        mask[left - start : right - start] = True
        last = right
    return mask


def odd_bins(row, g, stride):
    """Return clipped odd-frame raw bins, excluding the even tail when T is odd."""
    idx = np.arange(1, row.valid_frames, 2)
    start = idx * stride
    end = np.minimum(start + stride, row.chunk_end_sample - row.chunk_start_sample)
    check(len(g) == len(idx) > 0 and (end > start).all(), "wrong odd-frame coordinates")
    return idx, start, end


def profile(row, g, stride):
    """Describe odd-frame runs. Event spans enclose ignored even frames as well."""
    idx, start, end = odd_bins(row, g, stride)
    closed = g < CUT
    loss = (1 - g) * row.nt_per_unit * row.alpha
    events = []
    for i, j in runs(closed):
        kind = (
            "all"
            if i == 0 and j == len(g)
            else "left"
            if i == 0
            else "right"
            if j == len(g)
            else "internal"
        )
        events.append(
            dict(
                read_id=row.Index,
                nominal_length_nt=row.nominal_length_nt,
                region=kind,
                start_sample=row.chunk_start_sample + start[i],
                end_sample=row.chunk_start_sample + end[j - 1],
                first_frame=idx[i],
                last_frame=idx[j - 1],
                closed_odd=j - i,
                deficit_nt=loss[i:j].sum(),
            )
        )
    pos = (np.arange(len(g)) + 0.5) / len(g)
    stats = dict(
        odd_n=len(g),
        closed_n=closed.sum(),
        closed_fraction=closed.mean(),
        closed_left=closed[0],
        closed_right=closed[-1],
        all_closed=closed.all(),
        internal=any(x["region"] == "internal" for x in events),
        runs=len(events),
        deficit_nt=loss.sum(),
        first30_deficit_nt=loss[pos < 0.3].sum(),
    )
    return stats, events


def support(row, g, stride, mask, trace):
    """Aggregate actual pA samples and exact partial-bin provisional overlap."""
    idx, a, b = odd_bins(row, g, stride)
    pa = trace[: len(mask)]
    widths = b - a
    prefix = np.r_[0, mask.cumsum()]
    overlap = prefix[b] - prefix[a]
    frac = overlap / widths if mask.any() else np.full(len(a), np.nan)
    loss = (1 - g) * row.nt_per_unit * row.alpha
    odd = (np.arange(len(mask)) // stride) % 2 == 1
    values = pa[odd]
    closed = np.repeat(g < CUT, widths)
    bins = pd.DataFrame(
        dict(
            read_id=row.Index,
            nominal_length_nt=row.nominal_length_nt,
            frame=idx,
            start_sample=row.chunk_start_sample + a,
            end_sample=row.chunk_start_sample + b,
            gate=g,
            closed=g < CUT,
            platform_fraction=frac,
            deficit_nt=loss,
            mean_pa=np.add.reduceat(values, np.r_[0, widths.cumsum()[:-1]]) / widths,
        )
    )
    stats = dict(
        supported=bool(mask.any()),
        has_closed=closed.any(),
        has_open=(~closed).any(),
        inside_deficit_nt=np.dot(loss, frac),
        outside_deficit_nt=np.dot(loss, 1 - frac),
    )
    inside = mask[odd]
    for label, take in (("closed", closed), ("open", ~closed)):
        x = values[take]
        stats[label + "_pa_median"] = np.median(x) if len(x) else NA
        stats[label + "_pa_mad"] = np.median(abs(x - np.median(x))) if len(x) else NA
        stats[label + "_platform_fraction"] = (
            inside[take].mean() if mask.any() and take.any() else NA
        )
    stats["closed_minus_open_platform"] = (
        stats["closed_platform_fraction"] - stats["open_platform_fraction"]
    )
    return stats, bins


def boundary(row, g, stride, mask):
    """Compare active and platform edges on the same odd grid and retain censoring."""
    _, a, b = odd_bins(row, g, stride)
    active = np.flatnonzero(g >= CUT)
    raw = np.flatnonzero(mask)
    supported = np.flatnonzero([mask[i:j].any() for i, j in zip(a, b, strict=True)])
    factor = 1000 / row.sample_rate_hz
    paired = len(active) > 0 and len(supported) > 0
    reason = (
        "no_platform"
        if not len(raw)
        else "no_odd_overlap"
        if not len(supported)
        else "all_closed"
        if not len(active)
        else ""
    )
    return dict(
        paired=paired,
        reason=reason,
        all_closed=not len(active),
        cross_head_platform=row.cross_head_platform,
        right_edge_unknown=row.right_edge_unknown,
        uncertain_boundary=row.uncertain_boundary,
        multiple_platforms=row.multiple_platforms,
        gate_start_sample=row.chunk_start_sample + a[active[0]] if len(active) else NA,
        gate_end_sample=row.chunk_start_sample + b[active[-1]] if len(active) else NA,
        platform_start_sample=row.chunk_start_sample + raw[0] if len(raw) else NA,
        platform_end_sample=row.chunk_start_sample + raw[-1] + 1 if len(raw) else NA,
        left_closed_ms=(a[active[0]] - a[0]) * factor if len(active) else NA,
        right_closed_ms=(b[-1] - b[active[-1]]) * factor if len(active) else NA,
        head_gap_ms=raw[0] * factor if len(raw) else NA,
        tail_gap_ms=(len(mask) - raw[-1] - 1) * factor if len(raw) else NA,
        left_inside_ms=(a[active[0]] - a[supported[0]]) * factor if paired else NA,
        right_inside_ms=(b[supported[-1]] - b[active[-1]]) * factor if paired else NA,
    )


def analyze(panel, frames, plan, stages, raw=None):
    """Resolve odd-frame deficits per read, never pooling the even phase into gaps."""
    stride = plan["model_config"]["poly_stride"]
    grouped = {
        uid: df.gate.to_numpy()[1::2]
        for uid, df in frames[frames.model.eq("c5")].groupby("read_id", sort=False)
    }
    records = {k: [] for k in ("p0", "p1", "p2") if k in stages}
    events, parts = [], []
    for i, row in enumerate(panel.itertuples()):
        base = dict(
            read_id=row.Index,
            nominal_length_nt=row.nominal_length_nt,
            half_match=row.half_match,
            valid_frames=row.valid_frames,
            native_status=row.shared_status,
        )
        g = grouped[row.Index]
        if "p0" in records:
            stats, spans = profile(row, g, stride)
            records["p0"].append({**base, **stats})
            events.extend(spans)
        if "p1" in records or "p2" in records:
            mask = platform_mask(row)
        if "p1" in records:
            norm = plan["standardisation"]
            trace = raw[i].astype(float) * norm["stdev"] + norm["mean"]
            stats, bins = support(row, g, stride, mask, trace)
            records["p1"].append({**base, **stats})
            parts.append(bins)
        if "p2" in records:
            records["p2"].append({**base, **boundary(row, g, stride, mask)})
    tables = {}
    for stage, items in records.items():
        df = pd.DataFrame(items)
        fields = [
            k
            for k in df.select_dtypes(include=["number", "bool"])
            if k not in (NT, "half_match")
        ]
        tables[stage + "_reads"] = df
        tables[stage + "_summary"] = summarize(df, [NT, "half_match"], fields)
        if stage == "p0":
            tables["p0_events"] = pd.DataFrame(
                events,
                columns=[
                    "read_id",
                    NT,
                    "region",
                    "start_sample",
                    "end_sample",
                    "first_frame",
                    "last_frame",
                    "closed_odd",
                    "deficit_nt",
                ],
            )
        if stage == "p1":
            tables["p1_odd_frames"] = pd.concat(parts, ignore_index=True)
            tables["p1_support"] = (
                df.groupby([NT, "supported", "has_closed", "has_open"])
                .size()
                .rename("n")
                .reset_index()
            )
        if stage == "p2":
            tables["p2_by_risk"] = summarize(
                df,
                [NT, "right_edge_unknown", "cross_head_platform"],
                ["valid_frames", "paired", "left_inside_ms", "right_inside_ms"],
            )
            tables["p2_support"] = (
                df.groupby([NT, "reason"]).size().rename("n").reset_index()
            )
    return tables

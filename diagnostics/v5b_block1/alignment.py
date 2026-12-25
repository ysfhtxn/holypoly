"""CPU-only alignment of existing Gate frames to provisional signal platforms."""

import json

import numpy as np
import pandas as pd
from cohort import NT, check
from measures import save_table
from paired import MODELS


def region_masks(row, frames, stride):
    """Use actual valid sample widths, respecting 0-based half-open raw coordinates."""
    start, end = int(row.chunk_start_sample), int(row.chunk_end_sample)
    edges = np.r_[np.arange(start, end, stride, dtype=int), end]
    check(
        len(frames) == len(edges) - 1 == row.valid_frames
        and np.array_equal(frames.frame, np.arange(len(frames)))
        and np.array_equal(frames.start_sample, edges[:-1])
        and np.array_equal(frames.end_sample, edges[1:]),
        "frame coordinates changed",
    )
    spans = json.loads(row.matching_spans)
    inside = np.zeros(end - start, dtype=bool)
    last = start
    for left, right in spans:
        check(last <= left < right <= end, "invalid platform interval")
        inside[left - start : right - start] = True
        last = right
    check(inside.sum() == row.platform_samples, "platform sample count changed")
    return np.diff(edges), inside


def align(panel, frames, plan):
    """Summarize inside and outside separately. No matched platform stays unknown."""
    cut, edge = plan["gate_cut"], plan["edge"]
    check(0 < edge < cut < 1 - edge < 1, "invalid Gate thresholds")
    grouped = frames.groupby("read_id", sort=False)
    check(set(grouped.groups) == set(panel.index), "frame panel changed")
    records = []
    for row in panel.itertuples():
        part = grouped.get_group(row.Index)
        widths, inside = region_masks(row, part, plan["model_config"]["poly_stride"])
        for i, tag in enumerate(MODELS):
            gate = np.repeat(part[f"gate_{i}"].to_numpy(), widths)
            check(
                np.isfinite(gate).all() and gate.min() >= 0 and gate.max() <= 1,
                "invalid Gate probability",
            )
            for area, mask in (("inside", inside), ("outside", ~inside)):
                matched = inside.any()
                reason = "" if matched else "no_matched_platform"
                if matched and not mask.any():
                    reason = "no_outside_samples"
                values = gate[mask] if not reason else np.array([])
                record = dict(
                    read_id=row.Index,
                    model=tag,
                    nominal_length_nt=row.nominal_length_nt,
                    region=area,
                    reason=reason,
                    samples=len(values),
                    supported=not reason,
                    gate=np.nan,
                    open_fraction=np.nan,
                    saturated_high=np.nan,
                    saturated_low=np.nan,
                )
                if len(values):
                    record.update(
                        gate=values.mean(),
                        open_fraction=(values >= cut).mean(),
                        saturated_high=(values >= 1 - edge).mean(),
                        saturated_low=(values <= edge).mean(),
                    )
                records.append(record)
    return pd.DataFrame(records)


def run_alignment(panel, frames, plan, out):
    """Keep the read denominator explicit and give every supported read equal weight."""
    df = align(panel, frames, plan)
    save_table(df, out / "p3_reads.tsv")
    groups = df.groupby(["model", NT, "region"])
    summary = groups[
        ["gate", "open_fraction", "saturated_high", "saturated_low"]
    ].mean()
    summary = summary.join(groups.size().rename("n")).join(
        groups.supported.sum().rename("supported")
    )
    save_table(summary.reset_index(), out / "p3_summary.tsv")
    print(
        "P3",
        summary.reset_index()
        .query("nominal_length_nt==150")
        .round(4)
        .to_string(index=False),
    )

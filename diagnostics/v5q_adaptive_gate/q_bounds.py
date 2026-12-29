"""Retrospective V5-Q bounds. No target-derived value is used as a predictor."""

import numpy as np
import pandas as pd
from ceiling_metrics import BAND
from cohort import NT, check
from measures import save_table
from p_metrics import ID_FIELDS

FEATURES = [
    "valid_frames",
    "duration_equiv_nt",
    "s_used",
    "gate_coverage",
    "signed_gap",
    "flip1",
]
SPEEDS = ("used", "original", "median", "nearest")


def bounds(frame, base, increment):
    """Solve nominal ±10 nt for k in [0,1] on each continuous readout."""
    check(
        base.index.equals(frame.index)
        and increment.index.equals(frame.index)
        and np.isfinite(base).all()
        and np.isfinite(increment).all()
        and increment.ge(0).all(),
        "invalid or unpaired response",
    )
    low, high = frame[NT] - BAND, frame[NT] + BAND
    category = np.select(
        [frame.shared_status.eq("failure"), base + increment < low, base > high],
        ["failure", "below_max", "above_min"],
        default="reachable",
    )
    reachable = category == "reachable"
    # A constant response already in band admits every k, including both endpoints.
    slope = increment.where(increment > 0)
    begin = ((low - base) / slope).clip(0, 1).fillna(0).where(reachable)
    end = ((high - base) / slope).clip(0, 1).fillna(1).where(reachable)
    check(begin[reachable].le(end[reachable]).all(), "empty feasible interval")
    return frame[ID_FIELDS].assign(
        base_nt=base,
        increment_nt=increment,
        max_nt=base + increment,
        k_min=begin,
        k_max=end,
        interval_width=end - begin,
        category=category,
        shortfall_nt=(low - base - increment)
        .clip(lower=0)
        .where(category != "failure"),
        early_reachable=np.where(
            frame.status.eq("zero_nt"), frame[NT].le(BAND), reachable
        )
        & frame.status.ne("failure"),
    )


def peak_count(data):
    """Peak overlap of closed intervals, counting starts before coincident ends."""
    start = np.sort(data.k_min.dropna().to_numpy())
    stop = np.sort(data.k_max.dropna().to_numpy())
    if not len(start):
        return 0
    active = np.searchsorted(start, start, side="right") - np.searchsorted(
        stop, start, side="left"
    )
    return int(active.max())


def totals(group):
    """Report both the single-coefficient and per-read theoretical upper bounds."""
    return dict(
        n=len(group),
        failures=group.category.eq("failure").sum(),
        below_max=group.category.eq("below_max").sum(),
        above_min=group.category.eq("above_min").sum(),
        reachable=group.category.eq("reachable").sum(),
        early_reachable=group.early_reachable.sum(),
        peak_uniform=peak_count(group),
        median_k_min=group.k_min.median(),
        median_k_max=group.k_max.median(),
        median_width=group.interval_width.median(),
    )


def reachability(job, frame):
    """P0 measure three frozen variants using only their archived Gate response."""
    parts = {}
    for mode in ("constant", "global", "nearest"):
        parts[mode] = bounds(
            frame, frame[mode + "_nt"], frame[mode + "_gain_nt"]
        ).assign(rate=mode)
    if "p0" in job.stages:
        data = pd.concat(parts.values())
        save_table(data.reset_index(), job.out / "p0_reads.tsv")
        summary = [
            dict(rate=tag, nominal_length_nt=nt, **totals(group))
            for (tag, nt), group in data.groupby(["rate", NT])
        ]
        summary = pd.DataFrame(summary)
        save_table(summary, job.out / "p0_summary.tsv")
        print(
            "P0 theoretical bounds",
            summary[summary[NT].eq(150)].round(3).to_string(index=False),
        )
    return parts


def associations(job, frame, intervals):
    """P1 separate missing overlap from compensation required within feasible reads."""
    data = intervals.copy()
    for name in [
        *FEATURES,
        "frame_bin_start",
        "duration_samples",
        "even_gate",
        "odd_gate",
    ]:
        data[name] = frame[name]
    data["midpoint_k"] = (data.k_min + data.k_max) / 2
    save_table(data.reset_index(), job.out / "p1_reads.tsv")
    records = []
    for nt, group in data.groupby(NT):
        for feature in FEATURES:
            for metric in ("k_min", "midpoint_k", "shortfall_nt"):
                pair = group[[feature, metric]].dropna()
                rho = np.nan
                if len(pair) > 1 and pair.nunique().min() > 1:
                    rho = pair[feature].rank().corr(pair[metric].rank())
                records.append(
                    dict(
                        nominal_length_nt=nt,
                        feature=feature,
                        metric=metric,
                        n=len(pair),
                        spearman=rho,
                    )
                )
    save_table(pd.DataFrame(records), job.out / "p1_summary.tsv")
    bins = []
    for feature in (
        "frame_bin_start",
        "speed_reliability",
        "quality_tier",
        "s_used",
        "gate_coverage",
        "signed_gap",
    ):
        labels = data[feature]
        if feature == "s_used":
            labels = np.floor(labels)
        if feature in ("gate_coverage", "signed_gap"):
            labels = np.floor(labels * 10) / 10
        for (nt, label), group in data.groupby([NT, labels], dropna=False):
            bins.append(
                dict(
                    nominal_length_nt=nt,
                    feature=feature,
                    bin_start=label,
                    median_shortfall_nt=group.shortfall_nt.median(),
                    **totals(group),
                )
            )
    save_table(pd.DataFrame(bins), job.out / "p1_bins.tsv")


def difficult(job, parts):
    """P5 cross D10 reachability with historical D4 speed and boundary evidence."""
    data = job.audit.copy()
    for mode, rows in parts.items():
        panel = rows.loc[data.index]
        data[mode + "_category"] = panel.category
        data[mode + "_k_min"] = panel.k_min
        data[mode + "_max_nt"] = panel.max_nt
    cols = [f"open_max_{name}_nt" for name in SPEEDS]
    short = data[cols].lt(150 - BAND)
    check(
        short.sum(axis=1).equals(data.short_count), "changed D4 speed classifications"
    )
    data["d4_speed_limit"] = np.select(
        [data.short_count.eq(4), data.short_count.eq(0)],
        ["all_four", "none"],
        default="some",
    )
    data["d10_can_reach"] = data.constant_category.eq(
        "reachable"
    ) | data.nearest_category.eq("reachable")
    data["room_unknown"] = data.available_right_samples.isna()
    save_table(data.reset_index(), job.out / "p5_reads.tsv")
    save_table(data[data.focus].reset_index(), job.out / "p5_focus.tsv")

    def stats(group):
        """Missing evidence remains distinct from a negative boundary flag."""
        result = dict(
            n=len(group),
            failures=group.status.eq("failure").sum(),
            d10_gate_reachable=group.constant_category.eq("reachable").sum(),
            d10_nearest_reachable=group.nearest_category.eq("reachable").sum(),
            d10_either=group.d10_can_reach.sum(),
            d4_all_short=group.short_count.eq(4).sum(),
            d4_used_short=group.open_max_used_nt.lt(150 - BAND).sum(),
            median_ms=group.candidate_ms.median(),
            right_room_missing=group.room_unknown.sum(),
            right_room_short=group.right_room_short.sum(),
        )
        for key in (
            "right_edge_unknown",
            "uncertain_boundary",
            "internal_interruption",
            "move_anomaly",
            "multiple_platforms",
            "cross_head_platform",
        ):
            result[key + "_yes"] = group[key].eq(1).sum()
            result[key + "_missing"] = group[key].isna().sum()
        return result

    for suffix, keys in [
        ("summary", ["cohort"]),
        ("by_limit", ["cohort", "d4_speed_limit"]),
        ("by_boundary", ["cohort", "right_edge_unknown", "uncertain_boundary"]),
    ]:
        lines = [
            dict(zip(keys, key, strict=True), **stats(group))
            for key, group in data.groupby(keys, dropna=False)
        ]
        save_table(pd.DataFrame(lines), job.out / f"p5_{suffix}.tsv")

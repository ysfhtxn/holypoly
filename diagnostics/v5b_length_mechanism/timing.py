"""Counterfactual timing references from the archived, evenly spaced move probes."""

import numpy as np
from cohort import check

METHODS = (
    "original",
    "nearest2",
    "head_median",
    "whole_read",
    "train_median",
    "reliability",
)


def alternatives(windows, row, plan):
    """Use only move coordinates/QC, never nominal length, to construct denominators."""
    params = plan["settings"]["timing_windows"]
    windows = sorted(windows, key=lambda w: int(w["window_index"]))
    check(
        len(windows) >= 2
        and [int(w["window_index"]) for w in windows] == list(range(len(windows))),
        "incomplete timing audit",
    )
    first, last = windows[0], windows[-1]
    bases = int(last["end_base"])
    check(
        int(first["start_base"]) == 0
        and bases > 0
        and len(windows)
        == min(params["max_probe_windows"], bases // params["window_bases"]),
        "move probes do not cover both ends",
    )
    # The first and last probe endpoints use move_bounds(0, query_length).
    # Include low-Q endpoint coordinates but never use failed window rates.
    span = int(last["end_sample"]) - int(first["start_sample"])
    check(0 < span <= row.raw_signal_length, "invalid called span")
    passing = [w for w in windows if w["status"] == "ok"]
    picked = [float(w["samples_per_base"]) for w in passing if w["selected"] == "1"]
    check(
        len(picked) >= 2
        and min(picked) > 0
        and np.isclose(np.median(picked), row.s_local),
        "timing disagrees with original s_local",
    )
    sd = float(np.std(np.log(picked)))
    check(np.isclose(sd, row.speed_log_sd), "timing log dispersion differs")
    before = [w for w in passing if int(w["end_sample"]) <= row.chunk_start_sample]
    head = [float(w["samples_per_base"]) for w in before]
    fallback = len(head) < 2
    orig = float(np.float32(row.s_local))
    median = plan["train_median"]
    weight = 1 / (1 + (sd / plan["settings"]["rules"]["speed_log_sd_limit"]) ** 2)
    return dict(
        s_original=orig,
        s_nearest2=orig if fallback else np.median(head[-2:]),
        s_head_median=orig if fallback else np.median(head),
        s_whole_read=span / bases,
        s_train_median=median,
        s_reliability=median ** (1 - weight) * orig**weight,
        head_windows=len(head),
        selected_after_head=sum(
            w["selected"] == "1" and int(w["end_sample"]) > row.chunk_start_sample
            for w in passing
        ),
        nearest_gap_samples=row.chunk_start_sample - int(before[-1]["end_sample"])
        if before
        else np.nan,
        head_fallback=fallback,
        called_bases=bases,
        called_samples=span,
        reliability_weight=weight,
    )

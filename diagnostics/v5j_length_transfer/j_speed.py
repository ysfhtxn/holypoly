"""V5-J speed transfer and long-window controls on archived validation outputs."""

import numpy as np
import pandas as pd
from cohort import FILE, NT, check
from g_metrics import GRID, ID
from i_speed import policies, scored, summarize, weights
from j_folds import KEYS, LOFO, LOLO, LONG, STRICT, TAGS, calls, folds, report

METHODS = ("native", "step", "ramp", "stratified", "reliability", "no_increase")
FIXED = {"fixed_step": "step_304", "fixed_ramp": "ramp_288_32_0.5"}
RISKS = [
    "move_anomaly",
    "internal_interruption",
    "uncertain_boundary",
    "head_fallback",
    "has_platform",
]


def candidates(rows, median, method):
    """Interpolate log speed at fixed Gate and alpha. Each array is [policy, read]."""
    grid = "p0" if method in ("step", "fixed_step") else "p1"
    specs = [
        s
        for s in policies(grid)
        if (method not in FIXED or s[0] == FIXED[method])
        and (method != "native" or s[0] == "native")
    ]
    frames = rows.valid_frames.to_numpy()
    w = np.stack([weights(frames, *spec[1:]) for spec in specs])
    local = rows.s_used.to_numpy()
    if method == "reliability":
        w *= 1 - rows.reliability_weight.to_numpy()
    if method == "no_increase":
        # A smaller speed denominator would increase the original length.
        w[:, local > median] = 0
    speed = local * np.exp(w * np.log(median / local))
    speed[w == 1] = median
    numerator = (rows.gate_sum * GRID * rows.alpha).to_numpy()
    values = np.where(speed == local, rows.predicted_nt.to_numpy(), numerator / speed)
    check(
        np.isfinite(values).all() and np.all((w >= 0) & (w <= 1)), "invalid speed grid"
    )
    return np.array([s[0] for s in specs]), w, speed, values


def calibrate(rows, median, protocol, method):
    """Select by positive hits then error, preserving the original grid order."""
    names, weight, speed, values = candidates(rows, median, method)
    lengths = rows[NT].to_numpy()
    err = np.abs(values - lengths)
    selected = np.full(len(rows), -1, dtype=int)
    groups = rows.speed_reliability.to_numpy()
    audit = []
    for fit, held, info in folds(rows, protocol):
        fit &= lengths > 0
        for group in np.unique(groups[held]) if method == "stratified" else ["all"]:
            target = held if group == "all" else held & (groups == group)
            cal = fit if group == "all" else fit & (groups == group)
            # A missing stratum receives the pooled calibration choice.
            fallback = not cal.any()
            if fallback:
                cal = fit
            sub = err[:, cal]
            hits, ae = (sub <= 10).sum(1), sub.mean(1)
            best = np.lexsort((np.arange(len(names)), ae, -hits))[0]
            selected[target] = best
            audit.append(
                dict(
                    **info,
                    method=method,
                    stratum=group,
                    fallback=fallback,
                    calibration_n=cal.sum(),
                    evaluation_n=target.sum(),
                    policy=names[best],
                    fit_hits=hits[best],
                    fit_abs_nt=ae[best],
                )
            )
    keep = selected >= 0
    check(
        np.array_equal(keep, (lengths > 0) | (protocol == LOFO)),
        "incomplete speed coverage",
    )
    idx = selected[keep], np.flatnonzero(keep)
    part = rows.loc[keep, TAGS].assign(
        protocol=protocol,
        method=method,
        policy=names[selected[keep]],
        weight=weight[idx],
        speed=speed[idx],
        native_nt=rows.loc[keep, "predicted_nt"],
        estimate_nt=values[idx],
    )
    return part, pd.DataFrame(audit)


def long_controls(rows, prior, median):
    """Diagnose both historical V5-I schedules without reselecting their parameters."""
    long = rows.valid_frames.ge(LONG)
    target = rows[NT].between(20, 100) & long
    keep = rows[NT].isin(rows.loc[target, NT]) | (long & rows[NT].eq(150))
    fields = [
        *TAGS,
        *RISKS,
        "raw_duration_ms",
        "gate_fraction",
        "gate_sum",
        "alpha",
        "s_original",
        "s_used",
        "speed_log_sd",
        "reliability_weight",
        "platform_coverage",
        "platform_samples",
        "platform_nt",
        "predicted_nt",
    ]
    items = []
    for method, ref in prior.items():
        frame = rows.loc[keep, fields].join(
            ref[["policy", "speed", "weight", "estimate_nt"]]
        )
        frame["cohort"] = np.select(
            [frame[NT].eq(150), frame.valid_frames.ge(LONG)],
            ["long_150", "long_20_100"],
            default="shorter_same_lengths",
        )
        frame["speed_side"] = np.where(
            frame.s_used > median, "above_median", "at_or_below"
        )
        frame["method"] = method
        frame = scored(frame, frame.predicted_nt)
        frame["delta_nt"] = frame.estimate_nt - frame.predicted_nt
        frame["worsened"] = frame.abs_gain_nt.lt(-1e-6)
        frame["over50"] = frame.bias_nt.gt(50)
        frame["abs_gt50"] = frame.abs_nt.gt(50)
        frame["native_abs_nt"] = (
            (frame.predicted_nt - frame[NT]).abs().where(frame.used)
        )
        frame["gate_closed_nt"] = (
            (frame.valid_frames - frame.gate_sum) * GRID * frame.alpha / frame.s_used
        )
        items.append(frame.reset_index())
    data = pd.concat(items, ignore_index=True)

    def aggregate(extra):
        """Keep missing evidence separate from negative flags."""
        keys = ["method", "cohort", *extra]
        detail = (
            data.groupby(keys, dropna=False)
            .agg(
                native_abs_nt=("native_abs_nt", "mean"),
                mean_delta_nt=("delta_nt", "mean"),
                worsened=("worsened", "sum"),
                over50=("over50", "sum"),
                abs_gt50=("abs_gt50", "sum"),
                median_speed=("s_used", "median"),
                median_sd=("speed_log_sd", "median"),
                median_ms=("raw_duration_ms", "median"),
                median_gate=("gate_fraction", "median"),
                median_coverage=("platform_coverage", "median"),
            )
            .reset_index()
        )
        return summarize(data, keys).merge(detail, on=keys, validate="one_to_one")

    return dict(
        p2_reads=data,
        p2_summary=aggregate([]),
        p2_by_length=aggregate([NT]),
        p2_by_speed=aggregate(["speed_reliability", "speed_side"]),
        p2_by_risk=pd.concat(
            [aggregate([c]).rename(columns={c: "value"}).assign(risk=c) for c in RISKS],
            ignore_index=True,
        ),
    )


def candidates_summary(data):
    """Compare positive paired deltas and file consistency without choosing on test."""
    pos = data[data[NT].gt(0)].copy()
    pos["net"] = pos.gained.astype(int) - pos.lost.astype(int)
    pos["net100"] = pos.net.where(pos[NT].eq(100), 0)
    pos["net150"] = pos.net.where(pos[NT].eq(150), 0)
    pos["gain100"] = pos.abs_gain_nt.where(pos[NT].eq(100))
    long_short = pos[NT].between(20, 100) & pos.valid_frames.ge(LONG)
    pos["gain_long_short"] = pos.abs_gain_nt.where(long_short)
    pos["net_long_short"] = pos.net.where(long_short, 0)
    group = pos.groupby(KEYS)
    detail = group.agg(
        net=("net", "sum"),
        net100=("net100", "sum"),
        net150=("net150", "sum"),
        mean_gain100_nt=("gain100", "mean"),
        net_long_short=("net_long_short", "sum"),
        mean_gain_long_short_nt=("gain_long_short", "mean"),
    )
    by_file = pos.groupby([*KEYS, FILE]).net.sum()
    detail["files_improved"] = by_file.gt(0).groupby(level=KEYS).sum()
    detail["files_worse"] = by_file.lt(0).groupby(level=KEYS).sum()
    return (
        summarize(pos, KEYS)
        .merge(detail.reset_index(), on=KEYS)
        .sort_values(
            ["protocol", "within10", "mean_abs_nt"], ascending=[True, False, True]
        )
    )


def speed_tables(job):
    """Share selections and refit T1 calls in each file or double holdout."""
    rows, median = job.scores, job.plan["train_median"]
    tables, cache = {}, {}
    if "p2" in job.stages:
        tables.update(long_controls(rows, job.prior, median))
    for stage, protocols, methods in (
        ("p0", (LOLO,), ("native", "step", "ramp", *FIXED)),
        ("p1", (LOFO,), METHODS),
        ("p5", (LOFO, STRICT), METHODS),
    ):
        if stage not in job.stages:
            continue
        print(stage, protocols)
        parts, fits, status = [], [], []
        for protocol in protocols:
            if stage == "p5":
                call, audit = calls(rows, [job.early], protocol)
                if protocol == LOFO:
                    check(
                        call.called_zero.equals(rows.loc[call.index, "early_zero"]),
                        "V5-H early zero drift",
                    )
                status.append(audit)
            for method in methods:
                key = protocol, method
                if key not in cache:
                    cache[key] = calibrate(rows, median, *key)
                item, audit = cache[key]
                fits.append(audit)
                base = item.native_nt
                if stage == "p5":
                    item = item.join(
                        call[
                            [
                                "called_zero",
                                "zero_score",
                                "threshold",
                                "zero_missed",
                                "positive_zero",
                            ]
                        ],
                        validate="one_to_one",
                    )
                    base = base.mask(item.called_zero, 0)
                    item = item.assign(
                        estimate_nt=item.estimate_nt.mask(item.called_zero, 0)
                    )
                parts.append(
                    scored(
                        item.assign(reference_nt=base.where(~item.failure)), base
                    ).reset_index()
                )
        data = pd.concat(parts, ignore_index=True)
        tables.update(report(stage, data))
        tables[stage + "_folds"] = pd.concat(fits, ignore_index=True)
        if stage == "p5":
            tables["p5_candidates"] = candidates_summary(data)
            tables["p5_zero_folds"] = pd.concat(status, ignore_index=True)
            tables["p5_status"] = (
                data[data.method.eq("native")]
                .groupby(["protocol", NT])
                .agg(
                    n=(ID, "size"),
                    failure=("failure", "sum"),
                    zero_missed=("zero_missed", "sum"),
                    positive_zero=("positive_zero", "sum"),
                )
                .reset_index()
            )
    return tables

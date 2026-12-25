"""Frozen speed corrections, matched metrics and calibration sensitivity."""

from itertools import product

import numpy as np
import pandas as pd
from cohort import NT, check
from counterfactual import BAND, META, denominator, strata
from measures import save_table

METHODS = ("max", "union")
FIXED = ("local", "duration", "dispersion", *METHODS)


def grid(ramp, sd, offset, step):
    """Vary each time endpoint independently and use five log-SD reference scales."""
    lo, hi = ramp
    times = [
        (lo + i * offset, hi + j * offset) for i, j in product((-1, 0, 1), repeat=2)
    ]
    scales = [sd + i * step for i in range(-2, 3)]
    check(
        offset > 0
        and step > 0
        and all(0 <= a < b < np.inf for a, b in times)
        and all(0 < s < np.inf for s in scales),
        "invalid time or dispersion grid",
    )
    return [(a, b, s) for (a, b), s in product(times, scales)]


def weights(ms, log_sd, params):
    """Return train-median fractions using inference-time observables only."""
    lo, hi, limit = params
    dur = ((ms - lo) / (hi - lo)).clip(0, 1)
    rel = 1 / (1 + (log_sd / limit) ** 2)
    return dict(
        local=dur * 0,
        duration=dur,
        dispersion=1 - rel,
        max=np.maximum(dur, 1 - rel),
        union=1 - (1 - dur) * rel,
    )


def multiplier(local, weight, plan):
    """Rescale the original integral by the ratio of clamped denominators."""
    return local.clip(*plan["model_config"]["s_local_clamp"]) / denominator(
        local, weight, plan
    )


def predict(rows, plan, params, methods=FIXED):
    """Predict all chosen arms without reading labels, split, status or quality."""
    w = weights(rows.duration_ms, rows.speed_log_sd, params)
    return pd.DataFrame(
        {
            name: rows.prediction_nt * multiplier(rows.s_local, w[name], plan)
            for name in methods
        },
        index=rows.index,
    )


def metrics(target, base, pred):
    """Paired nominal-length deviations with positive gains favoring the new arm."""
    diff = np.asarray(pred) - np.asarray(target)
    ae = np.abs(diff)
    old = np.abs(np.asarray(base) - np.asarray(target))
    check(
        len(ae) > 0 and np.isfinite(ae).all() and np.isfinite(old).all(),
        "invalid paired lengths",
    )
    near = ae <= BAND
    was = old <= BAND
    return dict(
        n=len(ae),
        abs_error_nt=ae.mean(),
        median_ae_nt=np.median(ae),
        p95_ae_nt=np.quantile(ae, 0.95),
        bias_nt=diff.mean(),
        within1=(ae <= 1).mean(),
        within5=(ae <= 5).mean(),
        within10=near.mean(),
        under10=(diff < -BAND).sum(),
        over10=(diff > BAND).sum(),
        gained10=(near & ~was).sum(),
        lost10=(~near & was).sum(),
        gain_pp=100 * (near.mean() - was.mean()),
        ae_gain_nt=(old - ae).mean(),
    )


def summary(rows, predictions):
    """Compare arms on the same reads without replacing calls or zeroing lengths."""
    results = []
    for key, value, part in strata(rows):
        for arm, pred in predictions.loc[part.index].items():
            results.append(
                dict(
                    group=key,
                    value=value,
                    arm=arm,
                    zero_calls=part.shared_status.eq("zero_nt").sum(),
                    failure=part.shared_status.eq("failure").sum(),
                    **metrics(part[NT], part.prediction_nt, pred),
                )
            )
    return pd.DataFrame(results)


def baseline(rows, plan, params, out):
    """Reproduce the prior controls, then report Max and Union per validation read."""
    predictions = predict(rows, plan, params)
    detail = rows[
        META + ["duration_ms", "s_local", "speed_log_sd", "prediction_nt"]
    ].copy()
    for name, weight in weights(rows.duration_ms, rows.speed_log_sd, params).items():
        detail["weight_" + name] = weight
        detail["nt_" + name] = predictions[name]
    save_table(detail.reset_index(), out / "p0_reads.tsv")
    result = summary(rows, predictions)
    save_table(result, out / "p0_summary.tsv")
    print(
        "P0",
        result[result.value.isin(["all", "20-100", "150"])][
            ["value", "arm", "n", "within10", "gain_pp", "abs_error_nt", "ae_gain_nt"]
        ]
        .round(4)
        .to_string(index=False),
    )


def candidates(rows, plan, params):
    """Return [read, candidate] estimates and a shared ordered parameter table."""
    blocks = [predict(rows, plan, p, METHODS) for p in params]
    config = pd.DataFrame(
        [(name, *p) for p in params for name in METHODS],
        columns=["arm", "low_ms", "high_ms", "sd_limit"],
    )
    return np.column_stack([block.to_numpy() for block in blocks]), config


def sensitivity(rows, values, config, default, stage, out):
    """Sweep one family of thresholds with the other held at its archived value."""
    lo, hi, sd = default
    use = (
        config.sd_limit.eq(sd)
        if stage == "p1"
        else config.low_ms.eq(lo) & config.high_ms.eq(hi)
    )
    results = []
    for key, value, part in strata(rows):
        if key not in ("all", NT, "range", "speed_reliability"):
            continue
        idx = rows.index.get_indexer(part.index)
        for i, arm in config[use].iterrows():
            results.append(
                dict(
                    group=key,
                    value=value,
                    **arm.to_dict(),
                    **metrics(part[NT], part.prediction_nt, values[idx, i]),
                )
            )
    save_table(pd.DataFrame(results), out / f"{stage}_summary.tsv")
    print(stage, "settings including both methods", int(use.sum()))


def regressions(rows, pred, params, out):
    """Inspect 0 and 100 nt losses including errors within the same tolerance band."""
    focus = rows[rows[NT].isin([0, 100])].copy()
    check(set(focus[NT]) == {0, 100}, "P4 needs both nominal 0 and 100")
    focus["time_band"] = pd.cut(
        focus.duration_ms,
        [-np.inf, *params[:2], np.inf],
        labels=["up_to_low", "transition", "above_high"],
    )
    details = []
    for name in METHODS:
        after = pred.loc[focus.index, name]
        before = focus.prediction_nt
        delta = (after - focus[NT]).abs() - (before - focus[NT]).abs()
        band = (after - focus[NT]).abs() <= BAND
        old = (before - focus[NT]).abs() <= BAND
        details.append(
            focus.assign(
                arm=name,
                adjusted_nt=after,
                ae_increase_nt=delta,
                lost10=old & ~band,
                gained10=~old & band,
            )
        )
    df = pd.concat(details)
    save_table(df.reset_index(), out / "p4_reads.tsv")
    result = []
    for (nt, arm), group in df.groupby([NT, "arm"]):
        for key in [
            "all",
            "time_band",
            "speed_reliability",
            "quality_tier",
            "shared_status",
            "move_anomaly",
            "right_edge_unknown",
            "uncertain_boundary",
        ]:
            groups = (
                [("all", group)]
                if key == "all"
                else group.groupby(key, dropna=False, observed=True)
            )
            for value, part in groups:
                result.append(
                    dict(
                        nominal_length_nt=nt,
                        arm=arm,
                        group=key,
                        value="unknown" if pd.isna(value) else value,
                        worsened_gt5=(part.ae_increase_nt > 5).sum(),
                        improved_gt5=(part.ae_increase_nt < -5).sum(),
                        **metrics(part[NT], part.prediction_nt, part.adjusted_nt),
                    )
                )
    summary_table = pd.DataFrame(result)
    save_table(summary_table, out / "p4_summary.tsv")
    print(
        "P4",
        summary_table[summary_table.group == "all"].round(4).to_string(index=False),
    )

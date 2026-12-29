"""Validation-only D4 timing selection and frozen early-zero combinations."""

import numpy as np
import pandas as pd
from cohort import FILE, NT, check
from g_metrics import GRID, ID

CENTERS = tuple(range(240, 401, 16))
HALF_WIDTHS = (32, 64, 96)
FRACTIONS = (0.5, 1.0)
TAGS = [FILE, NT, "quality_tier", "focus", "valid_frames", "failure", "failure_reason"]


def policies(kind):
    """Return a fixed grid, with native first to resolve exact ties."""
    yield "native", 0, 0, 0.0
    if kind == "p0":
        for center in CENTERS:
            yield f"step_{center}", center, 0, 1.0
    else:
        check(kind == "p1", "unknown speed grid")
        for center in CENTERS:
            for width in HALF_WIDTHS:
                for strength in FRACTIONS:
                    yield f"ramp_{center}_{width}_{strength:g}", center, width, strength
    yield "median", 0, 0, 1.0


def weights(frames, center, width, strength):
    """Return training-median weight from observed candidate frames only."""
    if width == 0:
        return (frames >= center) * strength
    return np.clip(0.5 + (frames - center) / (2 * width), 0, 1) * strength


def select(rows, kind, median):
    """Fit per-file speed choices on other files' positive raw regressions only."""
    frames = rows.valid_frames.to_numpy()
    speed = rows.s_used.to_numpy()
    local = rows.predicted_nt.to_numpy()
    numerator = (rows.gate_sum * GRID * rows.alpha).to_numpy()
    specs = list(policies(kind))
    w = np.stack([weights(frames, *s[1:]) for s in specs])
    # As in V5-B, interpolate log(samples/nt) between two clipped speeds.
    speeds = speed[None, :] * np.exp(w * np.log(median / speed[None, :]))
    speeds[w == 1] = median
    values = np.where(
        speeds == speed[None, :], local[None, :], numerator[None, :] / speeds
    )
    check(
        np.isfinite(values).all()
        and np.allclose(numerator / speed, local, atol=0.01, rtol=0),
        "invalid speed estimates or D4 anchor",
    )
    err = np.abs(values - rows[NT].to_numpy())
    positive = (~rows.failure & rows[NT].gt(0)).to_numpy()
    files = rows[FILE].to_numpy()
    check(rows[FILE].notna().all() and rows[FILE].nunique() >= 2, "need multiple files")
    chosen = np.full(len(rows), -1, dtype=int)
    fits = []

    def stats(mask):
        """Compare each frozen candidate on exactly the supplied subset."""
        check(mask.any(), "empty calibration or evaluation subset")
        subset = err[:, mask]
        return (subset <= 10).sum(1), subset.mean(1)

    for name in sorted(set(files)):
        held = files == name
        cal = ~held & positive
        hit, ae = stats(cal)
        best = int(np.lexsort((np.arange(len(specs)), ae, -hit))[0])
        chosen[held] = best
        fits.append(
            dict(
                held_file=name,
                calibration_n=cal.sum(),
                held_n=held.sum(),
                policy=specs[best][0],
                fit_hits=hit[best],
                fit_abs_nt=ae[best],
            )
        )
    check((chosen >= 0).all(), "missing held-file decision")
    hit, ae = stats(positive)
    scan = pd.DataFrame(
        specs, columns=["policy", "center_frames", "half_width", "strength"]
    )
    scan = scan.assign(n=positive.sum(), within10=hit, mean_abs_nt=ae)
    scan["selected_folds"] = (
        scan.policy.map(pd.DataFrame(fits).policy.value_counts()).fillna(0).astype(int)
    )
    index = (chosen, np.arange(len(rows)))
    result = rows[TAGS].assign(
        policy=scan.policy.to_numpy()[chosen],
        weight=w[index],
        speed=speeds[index],
        native_nt=rows.predicted_nt,
        estimate_nt=values[index],
    )
    return result, pd.DataFrame(fits), scan


def scored(rows, baseline):
    """Compute paired errors relative to nominal labels, leaving failures unscored."""
    valid = ~rows.failure
    value = rows.estimate_nt.where(valid)
    err = value - rows[NT]
    ref = (baseline - rows[NT]).abs().where(valid)
    hit = err.abs().le(10)
    return rows.assign(
        estimate_nt=value,
        used=valid,
        bias_nt=err,
        abs_nt=err.abs(),
        within1=err.abs().le(1),
        within5=err.abs().le(5),
        within10=hit,
        gained=hit & ref.gt(10),
        lost=err.abs().gt(10) & ref.le(10),
        abs_gain_nt=ref - err.abs(),
    )


def summarize(df, keys):
    """Count paired gains and losses and separate failures from correct zero calls."""
    return (
        df.groupby(keys, dropna=False)
        .agg(
            n=(ID, "size"),
            used=("used", "sum"),
            failure=("failure", "sum"),
            within1=("within1", "sum"),
            within5=("within5", "sum"),
            within10=("within10", "sum"),
            gained=("gained", "sum"),
            lost=("lost", "sum"),
            mean_abs_nt=("abs_nt", "mean"),
            median_abs_nt=("abs_nt", "median"),
            bias_nt=("bias_nt", "mean"),
            mean_abs_gain_nt=("abs_gain_nt", "mean"),
        )
        .reset_index()
    )


def report(df, stage, keys):
    """Keep long-window collateral effects visible alongside pooled outcomes."""
    cohorts = {
        "all": df,
        "positive": df[df[NT].gt(0)],
        "prior_199": df[df.focus],
        "other_150": df[df[NT].eq(150) & ~df.focus],
        "long_150": df[df.valid_frames.ge(320) & df[NT].eq(150)],
        "long_20_100": df[df.valid_frames.ge(320) & df[NT].between(20, 100)],
    }
    pooled = pd.concat(
        [
            summarize(v.assign(cohort=k), [*keys, "cohort"])
            for k, v in cohorts.items()
            if len(v)
        ],
        ignore_index=True,
    )
    return {
        stage + "_reads": df,
        stage + "_summary": pooled,
        stage + "_by_length": summarize(df, [*keys, NT]),
        stage + "_by_file": summarize(df, [*keys, FILE]),
        stage + "_by_quality": summarize(df, [*keys, "quality_tier"]),
    }


def speed_tables(rows, stages, median):
    """Select both schedules independently of early calls and audit each combination."""
    tables = {}
    rates = {
        "native": rows.s_used,
        "step_320": rows.s_used.mask(rows.valid_frames.ge(320), median),
    }
    for stage in ("p0", "p1"):
        if stage not in stages and "p5" not in stages:
            continue
        result, folds, grid = select(rows, stage, median)
        key = stage if stage in stages else "p5_" + stage
        tables[key + "_folds"] = folds
        tables[key + "_grid"] = grid
        rates[stage + "_held"] = result.speed
        if stage in stages:
            data = scored(result, rows.predicted_nt).reset_index()
            tables.update(report(data, stage, []))
    if "p5" in stages:
        parts = []
        for policy, speed in rates.items():
            raw = (rows.gate_sum * GRID * rows.alpha / speed).where(
                speed.ne(rows.s_used), rows.predicted_nt
            )
            for call, zero in (
                ("raw", pd.Series(False, index=rows.index)),
                ("shared", rows.shared_zero),
                ("early", rows.early_zero),
            ):
                estimate = raw.mask(zero, 0).mask(rows.failure)
                if policy == "native" and call == "early":
                    check(
                        np.allclose(
                            estimate,
                            rows.combined_nt,
                            atol=0.01,
                            rtol=0,
                            equal_nan=True,
                        ),
                        "early-zero anchor drift",
                    )
                item = rows[TAGS].assign(
                    policy=policy,
                    readout=call,
                    speed=speed,
                    called_zero=zero & ~rows.failure,
                    estimate_nt=estimate,
                    reference_nt=rows.combined_nt,
                )
                parts.append(scored(item, rows.combined_nt).reset_index())
        data = pd.concat(parts, ignore_index=True)
        check(
            not data.duplicated([ID, "policy", "readout"]).any(),
            "duplicate speed results",
        )
        tables.update(report(data, "p5", ["policy", "readout"]))
    return tables

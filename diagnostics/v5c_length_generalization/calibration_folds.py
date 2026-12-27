"""Stage X. Fit length multipliers on disjoint validation subsets only."""

import json

import numpy as np
import pandas as pd
from alpha_audit import multipliers
from ceiling_metrics import compare
from cohort import FILE, NT, check
from measures import save_table
from readout_metrics import FAIL, PRESENT, ZERO, threshold

LOFO = "leave_file_out"
STRICT = "leave_file_and_length_out"
SIGNAL = "speed_signal"
DURATION = "speed_signal_duration"
BINS = ("bin_signal", "bin_duration")
RIDGE = ("ridge_signal", "ridge_duration")
TIMINGS = ("local", "reliable")
KEYS = [NT, FILE, "quality_tier", "speed_reliability", "status"]
METHODS = {
    "p0": ("native", *BINS, *RIDGE),
    "p1": ("native", *BINS),
    "p2": ("native", *BINS),
    "p3": (*BINS, *RIDGE),
}


def early_zero(rows, vectors):
    """Replay VIII's first-layer centroid and threshold outside each held file."""
    check(
        vectors.ndim == 2
        and len(vectors) == len(rows)
        and vectors.shape[1] > 0
        and np.isfinite(vectors).all(),
        "invalid early matrix",
    )
    # [read, channel], uncompressed valid-token means, calculated in float64.
    x = vectors.astype(float)
    zero = rows[NT].eq(0).to_numpy()
    parts = []
    for name in sorted(rows[FILE].unique()):
        held = rows[FILE].eq(name).to_numpy()
        train = ~held
        check((train & zero).any() and (train & ~zero).any(), "one-class training fold")
        direction = x[train & zero].mean(0) - x[train & ~zero].mean(0)
        norm = np.linalg.norm(direction)
        scores = x @ (direction / norm if norm > 0 else direction)
        cut = threshold(scores[train], zero[train])
        parts.append(
            rows.loc[held, [FILE, NT]].assign(
                fold=name,
                calibration_n=int(train.sum()),
                threshold=cut,
                score=scores[held],
                early_status=np.where(scores[held] >= cut, ZERO, PRESENT),
            )
        )
    return pd.concat(parts, verify_integrity=True).loc[rows.index]


def splits(rows, strict):
    """Hold out a file. For strict folds also remove the target length elsewhere."""
    for name, group in rows.groupby(FILE, sort=True):
        fit = rows.loc[
            rows[FILE].ne(name)
            & rows[NT].between(1, 150)
            & rows.status.ne(FAIL)
            & rows.predicted_nt.gt(0)
        ]
        if strict:
            for length, held in group[group[NT].gt(0)].groupby(NT):
                yield STRICT, fit[fit[NT].ne(length)], held
        else:
            yield LOFO, fit, group


def continuous(train, held, duration, penalty):
    """Estimate a continuous log multiplier using fold-local ridge regression."""
    fields = ["s_used", "speed_log_sd", "platform_coverage"]
    if duration:
        fields.append("valid_frames")

    def design(rows):
        """Log scale positive speed and optional frame count in [read, feature]."""
        x = rows[fields].to_numpy(dtype=float, copy=True)
        x[:, 0] = np.log(x[:, 0])
        if duration:
            x[:, -1] = np.log(x[:, -1])
        return x

    x = design(train)
    center, scale = x.mean(0), x.std(0)
    scale[scale < 1e-10] = 1
    x = (x - center) / scale
    target = np.log(train[NT].to_numpy() / train.predicted_nt.to_numpy())
    limits = np.quantile(target, [0.01, 0.99])
    target = target.clip(*limits)
    intercept = target.mean()
    coef = np.linalg.solve(
        x.T @ x + penalty * np.eye(x.shape[1]), x.T @ (target - intercept)
    )
    log_gain = intercept + ((design(held) - center) / scale) @ coef
    gain = np.exp(log_gain.clip(*limits))
    return gain, dict(
        features=fields,
        center=center.tolist(),
        scale=scale.tolist(),
        coef=coef.tolist(),
        intercept=float(intercept),
        limits=limits.tolist(),
        clipped=int(np.count_nonzero(log_gain != log_gain.clip(*limits))),
    )


def fit_predictions(rows, stages, minimum, penalty):
    """Share paired folds, preserving the native speed covariates after correction."""
    predictions, audit = [], []
    use_ridge = "p0" in stages or "p3" in stages
    timings = TIMINGS if set(stages) - {"p1"} else ("local",)
    for strict in (False, True):
        if strict and set(stages) == {"p0"}:
            continue
        for protocol, fit, held in splits(rows, strict):
            check(len(fit) > 0, "empty positive calibration fold")
            info = dict(
                protocol=protocol,
                held_file=held[FILE].iat[0],
                held_length_nt=held[NT].iat[0] if strict else None,
                held_n=len(held),
                fit_n=len(fit),
                fit_lengths=json.dumps(sorted(map(int, fit[NT].unique()))),
                fit_files=json.dumps(sorted(fit[FILE].unique())),
            )
            out = held[KEYS].assign(protocol=protocol)
            for timing in timings:
                base = "predicted_nt" if timing == "local" else "reliable_nt"
                train = fit.assign(predicted_nt=fit[base])
                factors, records = multipliers(train, held, minimum)
                out[timing + "_native"] = held[base]
                for method, key in zip(BINS, (SIGNAL, DURATION), strict=True):
                    out[timing + "_" + method] = held[base] * factors[key]
                if use_ridge:
                    for method in RIDGE:
                        gain, details = continuous(
                            train, held, method == "ridge_duration", penalty
                        )
                        out[timing + "_" + method] = held[base] * gain
                        records.append(dict(method=method, fit=json.dumps(details)))
                audit.extend(dict(**info, timing=timing, **r) for r in records)
            predictions.append(out)
    df = pd.concat(predictions)
    for protocol, part in df.groupby("protocol"):
        expected = rows if protocol == LOFO else rows[rows[NT].gt(0)]
        check(
            part.index.is_unique and set(part.index) == set(expected.index),
            "incomplete or duplicate held-out reads",
        )
    values = df.drop(columns=[*KEYS, "protocol"]).to_numpy()
    check(np.isfinite(values).all() and (values >= 0).all(), "invalid calibration")
    return df, pd.DataFrame(audit)


def decode(values, status):
    """Apply the early zero override only when the original endpoint succeeded."""
    return values.mask(status.eq(ZERO), 0).mask(status.eq(FAIL))


def evaluation(group, columns, stage):
    """Compare each method on the same reads and preserve status denominators."""
    base = group.local_native
    if stage == "p0":
        base = decode(base, group.status)
    results = []
    for column in columns:
        timing, method = column.split("_", 1)
        part = group.assign(reference_nt=base, output_nt=group[column])
        result = compare(part)
        if stage == "p0":
            result.update(
                zero_missed=(group[NT].eq(0) & group.status.eq(PRESENT)).sum(),
                positive_called_zero=(group[NT].gt(0) & group.status.eq(ZERO)).sum(),
            )
        results.append(dict(timing=timing, method=method, **result))
    return pd.DataFrame(results)


def publish(predictions, stage, out, calls=None):
    """P0 combines calls, P1–P3 compare raw positive lengths without overrides."""
    timings = ("local",) if stage == "p1" else TIMINGS
    columns = [f"{t}_{m}" for t in timings for m in METHODS[stage]]
    if "local_native" not in columns:
        columns.insert(0, "local_native")
    mask = predictions.protocol.eq(LOFO) if stage == "p0" else predictions[NT].gt(0)
    df = predictions.loc[mask, [*KEYS, "protocol", *columns]].copy()
    if stage == "p0":
        df = df.rename(columns={"status": "original_status"}).join(
            calls.drop(columns=[FILE, NT]), validate="one_to_one"
        )
        df["status"] = df.early_status.mask(df.original_status.eq(FAIL), FAIL)
        for col in columns:
            df[col] = decode(df[col], df.status)
    else:
        df.loc[df.status.eq(FAIL), columns] = np.nan
    save_table(df.reset_index(), out / f"{stage}_reads.tsv")
    df["cohort"] = np.where(df[NT].eq(0), "zero", "positive")
    if stage == "p0":
        df = pd.concat([df, df.assign(cohort="all")])
    for suffix, fields in (
        ("summary", []),
        ("by_length", [NT]),
        ("by_file", [FILE]),
        ("by_tier", ["quality_tier"]),
        ("by_speed", ["speed_reliability"]),
    ):
        if stage == "p0" and suffix == "by_length":
            groups = df[df.cohort.ne("all")]
        else:
            groups = df
        keys = ["protocol", "cohort", *fields]
        parts = [
            evaluation(group, columns, stage).assign(
                **dict(zip(keys, key, strict=True))
            )
            for key, group in groups.groupby(keys, sort=False, dropna=False)
        ]
        save_table(pd.concat(parts, ignore_index=True), out / f"{stage}_{suffix}.tsv")

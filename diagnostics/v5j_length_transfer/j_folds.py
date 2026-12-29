"""Shared validation splits, fold-local status readout and nominal agreement."""

import numpy as np
import pandas as pd
from cohort import FILE, NT, check
from g_metrics import ID
from i_speed import summarize
from readout_metrics import threshold

LOFO = "leave_file_out"
LOLO = "leave_length_out"
STRICT = "leave_file_and_length_out"
LONG = 304
TAGS = [
    FILE,
    NT,
    "quality_tier",
    "speed_reliability",
    "valid_frames",
    "failure",
    "failure_reason",
]
KEYS = ["protocol", "method"]


def folds(rows, protocol):
    """Exclude the union of held groups. Only file folds evaluate nominal zero."""
    check(protocol in (LOFO, LOLO, STRICT), "unknown protocol")
    lengths = rows[NT].to_numpy()
    files = rows[FILE].to_numpy()
    check(
        rows.index.is_unique and rows[FILE].notna().all() and rows[NT].ge(0).all(),
        "invalid validation keys",
    )
    expected = np.ones(len(rows), bool) if protocol == LOFO else lengths > 0
    seen = np.zeros(len(rows), int)
    keys = {LOFO: [FILE], LOLO: [NT], STRICT: [FILE, NT]}[protocol]
    for key in rows.loc[expected, keys].drop_duplicates().itertuples(index=False):
        name = getattr(key, FILE, None)
        length = getattr(key, NT, None)
        in_file = files == name if name is not None else np.ones_like(expected)
        in_length = lengths == length if length is not None else np.ones_like(expected)
        held = in_file & in_length
        fit = ~rows.failure.to_numpy()
        if name is not None:
            fit &= ~in_file
        if length is not None:
            fit &= ~in_length
        seen += held
        check(held.any() and (fit & (lengths > 0)).any(), "empty calibration fold")
        yield (
            fit,
            held,
            dict(
                protocol=protocol,
                held_file=name,
                held_length_nt=length,
                held_n=held.sum(),
                fit_n=fit.sum(),
                fit_positive_n=(fit & (lengths > 0)).sum(),
                fit_lengths=",".join(map(str, np.unique(lengths[fit & (lengths > 0)]))),
                fit_files=",".join(map(str, np.unique(files[fit]))),
            ),
        )
    check(np.array_equal(seen, expected), "missing or duplicate held reads")


def calls(rows, blocks, protocol):
    """Fit a zero centroid projection with equal RMS scaling per feature block."""
    x = [np.asarray(v, float) for v in blocks]
    check(
        x
        and all(
            v.ndim == 2 and len(v) == len(rows) and v.shape[1] and np.isfinite(v).all()
            for v in x
        ),
        "invalid status features",
    )
    zero = rows[NT].eq(0).to_numpy()
    parts, audit = [], []
    for fit, held, info in folds(rows, protocol):
        check((fit & zero).any(), "missing zero calibration")
        # Each block is [read, channel]. Single layers retain V5-I's raw scores.
        projection = np.zeros(len(rows))
        norm_sq = 0.0
        for v in x:
            scale = 1.0
            if len(x) > 1:
                scale = max(float(v[fit].var(0).sum()), 1e-12)
            direction = v[fit & zero].mean(0) - v[fit & ~zero].mean(0)
            projection += (v @ direction) / scale
            norm_sq += direction @ direction / scale
        if norm_sq > 0:
            projection /= np.sqrt(norm_sq)
        cut = threshold(projection[fit], zero[fit])
        selected = rows.loc[held]
        pred = (projection[held] >= cut) & ~selected.failure
        parts.append(
            selected[TAGS].assign(
                protocol=protocol,
                zero_score=projection[held],
                threshold=cut,
                called_zero=pred,
                zero_missed=~pred & zero[held] & ~selected.failure,
                positive_zero=pred & ~zero[held],
            )
        )
        audit.append(dict(**info, threshold=cut))
    return pd.concat(parts, verify_integrity=True), pd.DataFrame(audit)


def report(stage, frame):
    """Separate nominal-zero, positive, long-window and paired reference outcomes."""
    check(
        not frame.duplicated([ID, *KEYS]).any()
        and frame.estimate_nt.isna().equals(frame.failure)
        and np.isfinite(frame.loc[~frame.failure, "estimate_nt"]).all(),
        f"{stage} invalid estimates",
    )
    long = frame.valid_frames.ge(LONG)
    groups = {
        "all": frame,
        "positive": frame[frame[NT].gt(0)],
        "zero": frame[frame[NT].eq(0)],
        "long_20_100": frame[long & frame[NT].between(20, 100)],
        "long_150": frame[long & frame[NT].eq(150)],
    }
    tables = {
        stage + "_reads": frame,
        stage + "_summary": pd.concat(
            [summarize(v, KEYS).assign(cohort=k) for k, v in groups.items() if len(v)],
            ignore_index=True,
        ),
    }
    for title, fields in (
        ("length", [NT]),
        ("file", [FILE]),
        ("quality", ["quality_tier"]),
        ("speed", ["speed_reliability", NT]),
    ):
        tables[stage + "_by_" + title] = summarize(frame, [*KEYS, *fields])
    return tables

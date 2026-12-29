"""Continuous read-level validation probes on archived early vectors."""

import numpy as np
import pandas as pd
from cohort import FILE, NT, check
from g_metrics import ID
from i_speed import scored, summarize
from j_folds import LOFO, LONG, STRICT, TAGS, folds
from j_probes import RIDGE

SPEEDS = ("s_used", "s_nearest2", "s_original", "s_head_median", "s_whole_read")
CAP = "leave_file_out_fit_to_100"
DESIGNS = {
    "bias_only": (),
    "timing": ("timing",),
    "timing_nearest": ("timing", "nearest"),
    "T01": ("T01",),
    "timing_nearest_T01": ("timing", "nearest", "T01"),
}
KEYS = ["model", "protocol", "method"]


def regress(blocks, designs, fit, held, response):
    """Fit centered linear probes, scaling each block by its fit-only total variance."""
    # X is [read, channel], Y is [read, target], all float64.
    train, test = {}, {}
    check(fit.any() and held.any() and not (fit & held).any(), "invalid probe split")
    y = response[fit]
    mean = y.mean(0)
    for key, x in blocks.items():
        center = x[fit].mean(0)
        centered = x[fit] - center
        scale = np.sqrt(np.square(centered).sum() / len(centered))
        if scale < 1e-10:
            scale = 1.0
        train[key] = centered / scale
        test[key] = (x[held] - center) / scale
    for method, keys in designs.items():
        if not keys:
            yield method, np.tile(mean, (held.sum(), 1))
            continue
        a = np.column_stack([train[key] for key in keys])
        b = np.column_stack([test[key] for key in keys])
        gram = a.T @ a
        # Equivalent to normalizing the concatenated blocks by sqrt(len(keys)).
        gram.flat[:: len(gram) + 1] += RIDGE * len(keys)
        coefficients = np.linalg.solve(gram, a.T @ (y - mean))
        pred = mean + b @ coefficients
        check(np.isfinite(pred).all(), "nonfinite ridge projection")
        yield method, pred


def split(rows, protocol):
    """Exclude failed and zero reads from calibration; keep failed evaluation rows."""
    protocol_key = LOFO if protocol == CAP else protocol
    positive = rows[NT].gt(0).to_numpy()
    for fit, held, info in folds(rows, protocol_key):
        fit &= positive
        held &= positive
        if protocol == CAP:
            fit &= rows[NT].le(100).to_numpy()
        if not held.any():
            continue
        check(fit.any(), "empty positive fit")
        info.update(
            protocol=protocol,
            fit_n=fit.sum(),
            fit_positive_n=fit.sum(),
            held_n=held.sum(),
            fit_lengths=",".join(map(str, sorted(rows.loc[fit, NT].unique()))),
            fit_files=",".join(sorted(rows.loc[fit, FILE].unique())),
        )
        yield fit, held, info


def speed_summary(data, extra=()):
    """Measure held-file recovery of log samples per nt within strata."""
    keys = ["method", "speed_source", *extra]
    records = []
    for key, part in data.groupby(keys):
        used = part[~part.failure]
        x, y = used.actual_log_speed, used.predicted_log_speed

        def corr(a, b):
            """Leave correlations missing for a constant or insufficient sample."""
            return a.corr(b) if a.nunique() > 1 and b.nunique() > 1 else np.nan

        records.append(
            dict(
                **dict(zip(keys, key, strict=True)),
                n=len(part),
                used=len(used),
                failure=part.failure.sum(),
                pearson_log=corr(x, y),
                spearman=corr(x.rank(), y.rank()),
                mean_abs_log=(x - y).abs().mean(),
            )
        )
    return pd.DataFrame(records)


def speed_probe(job):
    """Predict five timing references with duration, T1 or their combination."""
    rows = job.scores
    y = np.log(rows[list(SPEEDS)].to_numpy(float))
    blocks = {
        "duration": np.log(rows.valid_frames.to_numpy(float))[:, None],
        "T01": job.early,
    }
    modes = {
        "duration": ("duration",),
        "T01": ("T01",),
        "duration_T01": ("duration", "T01"),
    }
    parts, audit = [], []
    for fit, held, info in split(rows, LOFO):
        audit.append(info)
        for name, pred in regress(blocks, modes, fit, held, y):
            for i, key in enumerate(SPEEDS):
                part = rows.loc[held, TAGS].assign(
                    method=name,
                    speed_source=key,
                    actual_log_speed=y[held, i],
                    predicted_log_speed=pred[:, i],
                )
                part.loc[part.failure, "predicted_log_speed"] = np.nan
                parts.append(part.reset_index())
    data = pd.concat(parts, ignore_index=True)
    check(
        not data.duplicated([ID, "method", "speed_source"]).any(),
        "duplicate timing probe",
    )
    return dict(
        p0_reads=data,
        p0_summary=speed_summary(data),
        p0_folds=pd.DataFrame(audit),
        p0_by_length=speed_summary(data, [NT]),
        p0_by_file=speed_summary(data, [FILE]),
    )


def predictions(job, tag, protocol):
    """Calibrate continuous signed residuals without using a held nominal label."""
    rows = job.refs[tag]
    base = rows.predicted_nt.to_numpy(float)
    delta = rows[NT].to_numpy(float) - base
    nearest = job.scores.s_nearest2.to_numpy(float)
    blocks = {
        "timing": np.column_stack(
            (np.log(rows.valid_frames), np.log(rows.s_used), base / 100)
        ),
        "nearest": np.log(nearest)[:, None],
        "T01": job.early,
    }
    parts, audit = [], []
    for fit, held, info in split(rows, protocol):
        audit.append(dict(**info, model=tag))
        test = rows.loc[held, TAGS].assign(
            model=tag,
            protocol=protocol,
            reference_nt=base[held],
            s_used=rows.loc[held, "s_used"],
            s_nearest2=nearest[held],
        )
        candidates = {"native": base[held]}
        for method, value in regress(blocks, DESIGNS, fit, held, delta[:, None]):
            candidates[method] = np.maximum(0.0, base[held] + value[:, 0])
        for key, estimate in candidates.items():
            part = test.assign(
                method=key, estimate_nt=estimate, timing_nt=candidates["timing_nearest"]
            )
            parts.append(scored(part, part.reference_nt).reset_index())
    data = pd.concat(parts, ignore_index=True)
    check(
        data.groupby("method").size().eq(rows[NT].gt(0).sum()).all()
        and not data.duplicated([ID, "method"]).any()
        and data.failure.equals(data.estimate_nt.isna()),
        "invalid residual coverage",
    )
    return data, pd.DataFrame(audit)


def aggregate(data):
    """Keep timing-controlled gains, 150 nt extrapolation and tail risk visible."""
    long = data.valid_frames.ge(LONG)
    groups = {
        "positive": data,
        "in_cap": data[data[NT] <= 100],
        "nominal_150": data[data[NT] == 150],
        "long_20_100": data[long & (data[NT] <= 100)],
    }
    pooled = pd.concat(
        [v.assign(cohort=k) for k, v in groups.items() if len(v)], ignore_index=True
    )
    keys = [*KEYS, "cohort"]
    tail = (
        pooled.assign(over50=pooled.abs_nt.gt(50))
        .groupby(keys)
        .agg(
            abs_gt50=("over50", "sum"),
            p95_abs_nt=("abs_nt", lambda x: x.quantile(0.95)),
        )
    )
    return summarize(pooled, keys).merge(
        tail.reset_index(), on=keys, validate="one_to_one"
    )


def residual_tables(job, stage):
    """Separate D4 file-only calibration from strict and capped D4/D10 comparisons."""
    cases = (
        (("d4", LOFO),)
        if stage == "p4"
        else (("d4", STRICT), ("d4", CAP), ("d10", CAP))
    )
    results = [predictions(job, *case) for case in cases]
    data, audit = (
        pd.concat(items, ignore_index=True) for items in zip(*results, strict=True)
    )
    controlled = scored(data, data.timing_nt)
    return {
        stage + "_reads": data,
        stage + "_folds": audit,
        stage + "_summary": aggregate(data),
        stage + "_vs_timing": aggregate(controlled),
        stage + "_by_length": summarize(data, [*KEYS, NT]),
        stage + "_by_quality": summarize(data, [*KEYS, "quality_tier"]),
        stage + "_by_file": summarize(data, [*KEYS, FILE]),
        stage + "_by_file_length": summarize(data, [*KEYS, FILE, NT]),
    }

"""Matched V5-K pair evidence and held-file tests of incremental T1 information."""

import numpy as np
import pandas as pd
from cohort import FILE, check
from j_probes import RIDGE
from k_pairs import sides
from k_probe import PERMUTATIONS, credit, kernel

LIMITS = (0.05, 0.10, 0.15)
BOTH = 0.10


def annotate(rows, pairs):
    """Attach symmetric, label-independent speed ratios to existing frame matches."""
    a, b = sides(rows, pairs)
    out = pairs.copy()
    for key in ("s_used", "s_nearest2"):
        gap = np.log(b[key] / a[key])
        out[key + "_log_delta"] = gap
        out[key + "_ratio"] = np.exp(gap.abs())
    out["d4_gap_nt"] = b.predicted_nt - a.predicted_nt
    return out


def masks(pairs):
    """Use nested V5-K pair groups without rematching by outcome."""
    result = {
        "same_frame": np.ones(len(pairs), bool),
        "same_samples": pairs.exact_raw.to_numpy(),
    }
    for limit in LIMITS:
        result[f"used_{round(limit * 100)}pct"] = pairs.s_used_ratio.le(
            1 + limit
        ).to_numpy()
    result["nearest_10pct"] = pairs.s_nearest2_ratio.le(1 + BOTH).to_numpy()
    result["both_10pct"] = result["used_10pct"] & result["nearest_10pct"]
    return result


def matching(job):
    """Audit speed balance and the original K decisions on the constrained subsets."""
    pairs = job.pairs.copy()
    anchor = job.anchor.set_index("pair_id").loc[pairs.pair_id]
    pairs["T01"] = anchor.credit.to_numpy()
    pairs["native"] = credit(pairs.d4_gap_nt.to_numpy())
    pairs["nearest"] = credit(-pairs.s_nearest2_log_delta.to_numpy())
    pairs["speed"] = credit(-pairs.s_used_log_delta.to_numpy())
    keys = ["T01", "native", "nearest", "speed"]
    pairs.loc[pairs.failed_pair, keys] = np.nan
    entries = []
    for cohort, mask in masks(pairs).items():
        pairs[cohort] = mask
        part = pairs[mask]
        entries.append(
            dict(
                cohort=cohort,
                n=len(part),
                used=(~part.failed_pair).sum(),
                files=part[FILE].nunique(),
                max_ratio=part.s_used_ratio.max(),
                max_nearest_ratio=part.s_nearest2_ratio.max(),
                **{key: part[key].mean() for key in keys},
            )
        )
    return dict(p1_reads=pairs, p1_summary=pd.DataFrame(entries))


def designs(rows, pairs, vectors):
    """Difference row-aligned [read,channel] vectors in signed, matched pairs."""
    low, high = (rows.index.get_indexer(pairs[col]) for col in ("id100", "id150"))
    check((low >= 0).all() and (high >= 0).all(), "missing pair member")
    x = {
        "used": pairs.s_used_log_delta.to_numpy()[:, None],
        "nearest": pairs.s_nearest2_log_delta.to_numpy()[:, None],
    }
    for name, values in vectors.items():
        check(
            values.ndim == 2 and len(values) == len(rows) and np.isfinite(values).all(),
            "invalid pair feature matrix",
        )
        x[name] = values[high].astype(float) - values[low].astype(float)
    methods = {name: (name,) for name in x}
    methods.update(
        speeds=("used", "nearest"),
        T01_nearest=("T01", "nearest"),
        T01_speeds=("T01", "used", "nearest"),
    )
    for name in vectors:
        methods[name + "_adjusted"] = (name + "_adjusted",)
    return x, methods


def pair_scores(pairs, x, methods, seed):
    """Project out speed using only calibration pairs; refit every null permutation."""
    gap = pairs.gap_samples.to_numpy(float)
    nuisance = np.column_stack((gap, x["used"], x["nearest"]))
    valid = ~pairs.failed_pair.to_numpy()
    signs = np.random.default_rng(seed).choice(
        [-1.0, 1.0], (len(pairs), PERMUTATIONS + 1)
    )
    signs[:, 0] = 1.0
    margins = {k: np.full_like(signs, np.nan) for k in methods}
    audit = []
    for name in sorted(pairs[FILE].unique()):
        held = pairs[FILE].eq(name).to_numpy()
        fit = ~held & valid
        check(fit.any(), "empty held-file pair fit")
        grams = {k: kernel(v, gap, fit, True) for k, v in x.items()}
        for k, v in x.items():
            if k + "_adjusted" in methods:
                coef = np.linalg.lstsq(nuisance[fit], v[fit], rcond=None)[0]
                grams[k + "_adjusted"] = kernel(v - nuisance @ coef, gap, fit, False)
        for method, keys in methods.items():
            full = sum(grams[k] for k in keys) / len(keys)
            train = full[np.ix_(fit, fit)]
            train.flat[:: len(train) + 1] += RIDGE
            margins[method][held] = full[np.ix_(held, fit)] @ np.linalg.solve(
                train, signs[fit]
            )
        audit.append(
            dict(
                held_file=name,
                fit_n=fit.sum(),
                held_n=held.sum(),
                fit_files=",".join(sorted(pairs.loc[fit, FILE].unique())),
            )
        )
    points = {key: credit(value * signs) for key, value in margins.items()}
    for key, values in points.items():
        check(np.isfinite(margins[key]).all(), "missing held pair score")
        values[~valid] = np.nan
    return margins, points, pd.DataFrame(audit)


def probe(job, stage, rows, pairs, vectors):
    """Compare paired directions against T1 and both speed estimates in each cohort."""
    x, methods = designs(rows, pairs, vectors)
    margins, points, audit = pair_scores(pairs, x, methods, job.plan["training_seed"])
    valid = ~pairs.failed_pair.to_numpy()
    items = []
    for key, score in points.items():
        items.append(
            pairs.assign(
                method=key,
                margin=np.where(valid, margins[key][:, 0], np.nan),
                credit=score[:, 0],
                gain_vs_T01=score[:, 0] - points["T01"][:, 0],
                gain_vs_speeds=score[:, 0] - points["speeds"][:, 0],
            )
        )
    results = []
    for cohort, mask in masks(pairs).items():
        take = mask & valid
        if not take.any():
            continue
        rates = {k: v[take].mean(0) for k, v in points.items()}
        maxima = np.max([v[1:] for v in rates.values()], axis=0)
        for key, rate in rates.items():
            score = points[key][take, 0]
            other = points["speeds"][take, 0]
            results.append(
                dict(
                    method=key,
                    cohort=cohort,
                    n=mask.sum(),
                    used=take.sum(),
                    files=pairs.loc[take, FILE].nunique(),
                    pair_score=rate[0],
                    correct=(score == 1).sum(),
                    ties=(score == 0.5).sum(),
                    won_vs_speeds=(score > other).sum(),
                    lost_vs_speeds=(score < other).sum(),
                    null_mean=rate[1:].mean(),
                    permutation_p=(1 + (rate[1:] >= rate[0]).sum()) / len(rate),
                    max_stat_p=(1 + (maxima >= rate[0]).sum()) / len(rate),
                )
            )
    data = pd.concat(items, ignore_index=True)
    by_file = (
        data.groupby(["method", FILE])
        .agg(
            n=("pair_id", "size"),
            used=("credit", "count"),
            pair_score=("credit", "mean"),
            gain_vs_speeds=("gain_vs_speeds", "mean"),
        )
        .reset_index()
    )
    return {
        stage + "_reads": data,
        stage + "_summary": pd.DataFrame(results),
        stage + "_by_file": by_file,
        stage + "_folds": audit,
    }

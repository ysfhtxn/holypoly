"""Within-pair, leave-file-out diagnostics on frozen Transformer activations."""

import numpy as np
import pandas as pd
from cohort import FILE, NT, check
from i_signals import LAYERS
from j_probes import DEPTHS, RIDGE
from k_pairs import sides, strata

PERMUTATIONS = 199


def panel(rows, pairs, smoke, seed):
    """Keep pairs together in mixed batches and retain original read positions."""
    if smoke:
        pairs = (
            pairs.sample(frac=1, random_state=seed).groupby(FILE).head(2).sort_index()
        )
    members = pairs[["id100", "id150"]].to_numpy(copy=True)
    rng = np.random.default_rng(seed)
    swap = rng.random(len(members)) < 0.5
    members[swap] = members[swap, ::-1]
    chosen = members[rng.permutation(len(members))].ravel()
    natural = rows.loc[chosen].assign(position=rows.index.get_indexer(chosen))
    a, b = sides(natural, pairs)
    check(
        len(natural) == 2 * len(pairs)
        and natural.index.is_unique
        and a[NT].eq(100).all()
        and b[NT].eq(150).all()
        and a[FILE].equals(pairs[FILE])
        and b[FILE].equals(pairs[FILE])
        and a.valid_frames.equals(b.valid_frames)
        and pairs[~pairs.failed_pair][FILE].nunique() >= 2,
        "invalid or insufficient matched probe panel",
    )
    return natural, pairs


def kernel(x, gap, fit, remove_gap):
    """Remove the remaining raw sample difference using fit pairs only."""
    # Float64 [pair,channel] differences cancel the common frame count exactly.
    if remove_gap:
        denom = gap[fit] @ gap[fit]
        if denom:
            x = x - gap[:, None] * ((gap[fit] @ x[fit]) / denom)
    scale = np.square(x[fit]).sum() / fit.sum()
    if scale <= 1e-12:
        return np.zeros((len(x), len(x)))
    return x @ x.T / scale


def credit(margin):
    """A positive held 150-minus-100 score earns one, a numerical tie one half."""
    return np.where(np.abs(margin) <= 1e-10, 0.5, (margin > 0).astype(float))


def compare(rows, pairs, features, seed):
    """Fit an antisymmetric ridge readout with fold-local preprocessing and nulls."""
    check(
        features.ndim == 3
        and features.shape[:2] == (len(rows), len(LAYERS))
        and np.isfinite(features).all(),
        "invalid D4 layer features",
    )
    lo, hi = (rows.index.get_indexer(pairs[col]) for col in ("id100", "id150"))
    check((lo >= 0).all() and (hi >= 0).all(), "missing probe member")
    gap = pairs.gap_samples.to_numpy(float)
    low, high = sides(rows, pairs)
    x = {
        "frames": (high.valid_frames - low.valid_frames).to_numpy(float)[:, None],
        "samples": gap[:, None],
        "speed": np.log(high.s_used / low.s_used).to_numpy()[:, None],
    }
    for k in DEPTHS:
        layer = features[:, LAYERS.index(k), :].astype(float)
        x[f"T{k:02d}"] = layer[hi] - layer[lo]
    groups = {k: (k,) for k in x}
    for k in DEPTHS[1:]:
        groups[f"T01+T{k:02d}"] = ("T01", f"T{k:02d}")
    # Column 0 uses the nominal orientation. Null columns independently swap
    # pair members and refit the same projection on every calibration fold.
    signs = np.random.default_rng(seed).choice(
        [-1.0, 1.0], (len(pairs), PERMUTATIONS + 1)
    )
    signs[:, 0] = 1.0
    valid = ~pairs.failed_pair.to_numpy()
    scores = {k: np.full(signs.shape, np.nan) for k in groups}
    audit = []
    for name in sorted(pairs[FILE].unique()):
        held = pairs[FILE].eq(name).to_numpy()
        fit = ~held & valid
        check(fit.any(), "empty probe fit")
        grams = {
            k: kernel(v, gap, fit, k not in ("samples", "frames")) for k, v in x.items()
        }
        for method, fields in groups.items():
            gram = sum(grams[k] for k in fields) / len(fields)
            train = gram[np.ix_(fit, fit)]
            train.flat[:: len(train) + 1] += RIDGE
            # No intercept or pair position input. Reversing a held pair negates
            # its margin. Labels from the held file are only used for evaluation.
            coef = np.linalg.solve(train, signs[fit])
            scores[method][held] = gram[np.ix_(held, fit)] @ coef
        audit.append(
            dict(
                held_file=name,
                calibration_pairs=fit.sum(),
                held_pairs=held.sum(),
                fit_files=",".join(sorted(pairs.loc[fit, FILE].unique())),
            )
        )
    results, tests = [], []
    maxima = {}
    for method, values in scores.items():
        check(np.isfinite(values).all(), "missing held scores")
        points = credit(values * signs)
        points[~valid] = np.nan
        results.append(
            pairs.assign(
                method=method,
                margin=np.where(valid, values[:, 0], np.nan),
                credit=points[:, 0],
                correct=points[:, 0] == 1,
                tied=points[:, 0] == 0.5,
            )
        )
        for cohort, mask in (
            ("same_frame", valid),
            ("same_samples", valid & pairs.exact_raw.to_numpy()),
        ):
            if not mask.any():
                continue
            rates = points[mask].mean(0)
            maxima[cohort] = np.maximum(maxima.get(cohort, 0), rates[1:])
            tests.append(
                dict(
                    method=method,
                    cohort=cohort,
                    observed=rates[0],
                    null_mean=rates[1:].mean(),
                    permutation_p=(1 + (rates[1:] >= rates[0]).sum()) / len(rates),
                )
            )
    for test in tests:
        null = maxima[test["cohort"]]
        test["max_stat_p"] = (1 + (null >= test.pop("observed")).sum()) / (
            len(null) + 1
        )
    data = pd.concat(results, ignore_index=True)

    def summary(keys):
        """Use one decision per pair with exact sample matches listed separately."""
        return (
            strata(data)
            .groupby(["method", "cohort", *keys])
            .agg(
                n=("pair_id", "size"),
                used=("credit", "count"),
                failed=("failed_pair", "sum"),
                correct=("correct", "sum"),
                ties=("tied", "sum"),
                pair_score=("credit", "mean"),
            )
            .reset_index()
        )

    return dict(
        p3_reads=data,
        p3_folds=pd.DataFrame(audit),
        p3_by_file=summary([FILE]),
        p3_summary=summary([]).merge(
            pd.DataFrame(tests),
            on=["method", "cohort"],
            how="left",
            validate="one_to_one",
        ),
    )

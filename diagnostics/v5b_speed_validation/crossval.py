"""Seeded stratified internal cross-validation and paired read bootstrap."""

import numpy as np
import pandas as pd
from cohort import NT, check
from counterfactual import BAND, META
from measures import save_table
from speed_grid import METHODS, metrics, summary

FOLDS = 5
STRATA = [NT, "speed_reliability"]


def assign_folds(rows, seed):
    """Balance nominal length and archived speed class with each read held out once."""
    check(
        rows.index.is_unique and rows[STRATA].notna().all().all(),
        "invalid strata or IDs",
    )
    rng = np.random.default_rng(seed)
    fold = np.full(len(rows), -1, dtype=int)
    for idx in rows.groupby(STRATA, sort=True).indices.values():
        check(len(idx) >= FOLDS, "need at least five reads in each observed stratum")
        fold[rng.permutation(idx)] = np.arange(len(idx)) % FOLDS
    check((fold >= 0).all(), "missing fold")
    return fold


def choose(target, values, config, train, method):
    """Use four calibration folds. Break ties by mean AE then grid order."""
    candidates = np.flatnonzero(config.arm.eq(method))
    ae = np.abs(values[train][:, candidates] - target[train, None])
    hits = (ae <= BAND).sum(axis=0)
    ranked = np.lexsort((candidates, ae.mean(axis=0), -hits))
    return candidates[ranked[0]]


def bootstrap(rows, pred, reps, seed):
    """Paired percentile intervals for fixed arms with invariant stratum counts."""
    rng = np.random.default_rng(seed)
    pairs = [("max", "local"), ("union", "local"), ("union", "max")]
    error = pred.sub(rows[NT], axis=0).abs()
    hit = (error <= BAND).astype(float)
    # [read, 6] columns alternate percentage point gain and reduction in AE (nt).
    effects = np.column_stack(
        [
            values
            for new, old in pairs
            for values in (100 * (hit[new] - hit[old]), error[old] - error[new])
        ]
    )
    boot = {}
    for (nt, _), idx in rows.groupby(STRATA, sort=True).indices.items():
        dest = boot.setdefault(nt, np.zeros((reps, effects.shape[1])))
        for start in range(0, reps, 64):
            take = rng.choice(idx, size=(min(64, reps - start), len(idx)), replace=True)
            dest[start : start + len(take)] += effects[take].sum(axis=1)
    output = []
    pools = {
        "all": list(boot),
        "positive": [k for k in boot if k > 0],
        "20-100": [k for k in boot if 20 <= k <= 100],
        **{str(k): [k] for k in boot},
    }
    for label, keys in pools.items():
        if not keys:
            continue
        which = rows[NT].isin(keys).to_numpy()
        n = int(which.sum())
        point = effects[which].mean(axis=0)
        draws = sum(boot[k] for k in keys) / n
        lower, upper = np.quantile(draws, [0.025, 0.975], axis=0)
        for i, (arm, ref) in enumerate(pairs):
            row = dict(group=label, arm=arm, reference=ref, n=n, replicates=reps)
            for j, key in enumerate(("gain_pp", "ae_gain_nt")):
                col = 2 * i + j
                row.update(
                    {key: point[col], key + "_lo": lower[col], key + "_hi": upper[col]}
                )
            output.append(row)
    return pd.DataFrame(output)


def validate(rows, fixed, values, config, reps, seed, out):
    """Report fixed controls and out-of-fold estimates separately for both methods."""
    folds = assign_folds(rows, seed)
    target = rows[NT].to_numpy()
    check(
        values.shape == (len(rows), len(config)) and np.isfinite(values).all(),
        "invalid candidate matrix",
    )
    combined = fixed[["local", *METHODS]].copy()
    records = []
    for method in METHODS:
        oof = np.full(len(rows), np.nan)
        for fold in range(FOLDS):
            test = folds == fold
            selected = choose(target, values, config, ~test, method)
            oof[test] = values[test, selected]
            base = rows.prediction_nt.to_numpy()[test]
            for choice, pred in [
                ("fixed", fixed[method].to_numpy()[test]),
                ("selected", oof[test]),
            ]:
                rec = dict(
                    fold=fold,
                    method=method,
                    choice=choice,
                    calibration_n=(~test).sum(),
                    **metrics(target[test], base, pred),
                )
                if choice == "selected":
                    rec.update(config.iloc[selected].drop("arm").to_dict())
                records.append(rec)
        check(np.isfinite(oof).all(), "missing held-out score")
        combined["oof_" + method] = oof
    detail = rows[META].join(combined.add_prefix("nt_")).assign(fold=folds)
    save_table(detail.reset_index(), out / "p3_reads.tsv")
    save_table(pd.DataFrame(records), out / "p3_folds.tsv")
    save_table(summary(rows, combined), out / "p3_summary.tsv")
    intervals = bootstrap(rows, fixed, reps, seed + 1)
    save_table(intervals, out / "p3_bootstrap.tsv")
    print(
        "P3 fixed arms",
        intervals[intervals.group.isin(["all", "20-100", "150"])]
        .round(4)
        .to_string(index=False),
    )

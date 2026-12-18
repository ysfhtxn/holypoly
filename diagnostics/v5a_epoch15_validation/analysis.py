"""Five validation diagnostics. Estimands use construct-level weak labels only."""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
from datetime import UTC, datetime

import numpy as np
import pandas as pd
from cohort import (
    CONTINUOUS,
    FILE,
    HERE,
    NT,
    PRED,
    PROJECT,
    RISKS,
    TIER,
    check,
    collect,
    digest,
    paths,
)

DRAWS = 2000
SEED = 20261218
MIN_N = 20
LENGTHS = (20, 40, 60, 80, 100, 150)
OUTCOMES = ("abs_nt", "within10", "signed_nt")
FRAME = ("gate_mean", "rate_mean", "weighted_rate", "outside_nt")
MODEL = [
    "move_anomaly",
    "cross_head_platform",
    "long_platform",
    "excess_background",
    "internal_interruption",
    "variable_speed",
    "right_edge_unknown",
    "uncertain_boundary",
]


def summary(group):
    """Count every eligible row and summarize only existing raw predictions."""
    x = group.dropna(subset=[PRED])
    result = dict(total=len(group), n=len(x), missing=len(group) - len(x))
    if not len(x):
        return result
    return dict(
        **result,
        abs_nt=x.abs_nt.mean(),
        median_abs_nt=x.abs_nt.median(),
        signed_nt=x.signed_nt.mean(),
        rmse_nt=np.sqrt(np.mean(x.signed_nt**2)),
        sd_nt=x.signed_nt.std(ddof=0),
        pred_mean=x[PRED].mean(),
        pred_median=x[PRED].median(),
        p95_nt=x[PRED].quantile(0.95),
        p99_nt=x[PRED].quantile(0.99),
        within1=x.within1.mean(),
        within5=x.within5.mean(),
        within10=x.within10.mean(),
        over10=(x.signed_nt > 10).mean(),
        under10=(x.signed_nt < -10).mean(),
        status_wrong=x.wrong_status.sum(),
        status_rate=x.wrong_status.mean(),
        **{k: x[k].mean() for k in FRAME},
        n_outside=x.outside_nt.count(),
    )


def bootstrap_means(group, rng):
    """Resample reads jointly for the three endpoints within one exposure and length."""
    vals = group[list(OUTCOMES)].to_numpy(dtype=float)
    result = np.empty((DRAWS, len(OUTCOMES)))
    for start in range(0, DRAWS, 100):
        ix = rng.integers(len(vals), size=(min(100, DRAWS - start), len(vals)))
        result[start : start + 100] = vals[ix].mean(axis=1)
    return result


def interval(diff, boot):
    """Estimate differences and two-sided read bootstrap intervals."""
    bounds = (
        np.quantile(boot, [0.025, 0.975], axis=0)
        if boot is not None
        else np.full((2, 3), np.nan)
    )
    return {
        k: v
        for i, name in enumerate(OUTCOMES)
        for k, v in (
            (name, diff[i]),
            (name + "_lo", bounds[0, i]),
            (name + "_hi", bounds[1, i]),
        )
    }


def compare(df, rng):
    """Tiers, within-length risk contrasts, standardized summaries and overlap."""
    tiers, groups, effects, overlap, files = [], [], [], [], []
    pos = df[df[NT] > 0]
    valid = pos.dropna(subset=[PRED])
    check(tuple(sorted(valid[NT].unique())) == LENGTHS, "unexpected length groups")
    for scope, x in [
        ("all", df),
        ("positive", pos),
        ("no150", pos[pos[NT] != 150]),
        *df.groupby(NT),
    ]:
        for key, selection in [
            ("all", x),
            ("tier_12", x[x.tier3 == 0]),
            *((key, x[x[TIER] == key]) for key in ("tier_1", "tier_2", "tier_3")),
        ]:
            tiers.append(dict(scope=scope, group=key, **summary(selection)))
    for i, a in enumerate(RISKS):
        for b in RISKS[i + 1 :]:
            common = valid.dropna(subset=[a, b])
            joint = int(((common[a] == 1) & (common[b] == 1)).sum())
            overlap.append(
                dict(
                    a=a,
                    b=b,
                    n=len(common),
                    both=joint,
                    only_a=int(common[a].sum()) - joint,
                    only_b=int(common[b].sum()) - joint,
                    agreement=(common[a] == common[b]).mean(),
                )
            )
    for flag in ["tier3", *RISKS]:
        if flag == "multiple_platforms" and pos[flag].equals(pos.cross_head_platform):
            # Identical exposure implies identical intervals for these two labels.
            for rows in (groups, effects):
                rows.extend(
                    [
                        dict(row, flag=flag)
                        for row in rows
                        if row["flag"] == "cross_head_platform"
                    ]
                )
            continue
        eligible = {}
        for nt, x in df.groupby(NT):
            if nt == 0 and flag != "tier3":
                continue
            arms = []
            for code in [0, 1, -1]:
                y = x[x[flag].fillna(-1) == code]
                groups.append(dict(nt=nt, flag=flag, arm=code, **summary(y)))
                arms.append(y.dropna(subset=[PRED]))
            baseline, exposed, unknown = arms
            n0, n1 = len(baseline), len(exposed)
            row = dict(
                scope=nt,
                flag=flag,
                n0=n0,
                n1=n1,
                unknown_n=len(unknown),
                missing_pred=int(x[PRED].isna().sum()),
            )
            if not n0 or not n1:
                effects.append(dict(**row, scope_status="no_comparison"))
                continue
            diff = (
                exposed[list(OUTCOMES)].mean() - baseline[list(OUTCOMES)].mean()
            ).to_numpy()
            boot = None
            if min(n0, n1) >= MIN_N:
                boot = bootstrap_means(exposed, rng) - bootstrap_means(baseline, rng)
                if nt > 0:
                    eligible[nt] = (diff, boot, n0, n1, len(unknown))
            effects.append(
                dict(
                    **row,
                    scope_status="small" if boot is None else "ok",
                    **interval(diff, boot),
                )
            )
        for scope, keys in [
            ("eligible", list(eligible)),
            ("no150", [n for n in eligible if n != 150]),
        ]:
            if not keys:
                continue
            pooled = [eligible[n] for n in keys]
            effects.append(
                dict(
                    scope=scope,
                    flag=flag,
                    n0=sum(x[2] for x in pooled),
                    n1=sum(x[3] for x in pooled),
                    unknown_n=sum(x[4] for x in pooled),
                    lengths=",".join(map(str, keys)),
                    scope_status="equal_length",
                    **interval(
                        np.mean([x[0] for x in pooled], axis=0),
                        np.mean([x[1] for x in pooled], axis=0),
                    ),
                )
            )
    for i, (_, x) in enumerate(valid.groupby(FILE), 1):
        for nt, cell in x.groupby(NT):
            for code, z in cell.groupby("tier3"):
                files.append(dict(file=i, nt=nt, tier3=int(code), **summary(z)))
    return dict(
        tiers=tiers, groups=groups, contrasts=effects, overlap=overlap, by_file=files
    )


def bins(series):
    """Empirical octiles, preserving ties and separating zero when present."""
    edges = np.unique(series.quantile(np.arange(1, 8) / 8).to_numpy())
    if series.eq(0).any() and series.gt(0).any():
        edges = np.unique(np.r_[0, edges])
    return np.searchsorted(edges, series.to_numpy(), side="left")


def rho(a, b):
    """Spearman correlation with midranks, undefined for a constant vector."""
    if len(a) < 3 or a.nunique() < 2 or b.nunique() < 2:
        return np.nan
    return np.corrcoef(a.rank(), b.rank())[0, 1]


def continuous(df):
    """Use actual observed x coordinates and report ties and missingness."""
    curves, correlations = [], []
    for nt, g in df[df[NT] > 0].dropna(subset=[PRED]).groupby(NT):
        for key in CONTINUOUS:
            x = g.dropna(subset=[key])
            if x.empty:
                continue
            y = x[key]
            correlations.append(
                dict(
                    nt=nt,
                    metric=key,
                    n=len(x),
                    na=len(g) - len(x),
                    distinct=y.nunique(),
                    rho_abs=rho(y, x.abs_nt),
                    rho_signed=rho(y, x.signed_nt),
                    q10=y.quantile(0.10),
                    q50=y.median(),
                    q90=y.quantile(0.90),
                )
            )
            for i, part in x.groupby(bins(y)):
                sem = part.abs_nt.sem()
                curves.append(
                    dict(
                        nt=nt,
                        metric=key,
                        bin=int(i),
                        low=part[key].min(),
                        high=part[key].max(),
                        center=part[key].median(),
                        sem_abs=sem,
                        **summary(part),
                    )
                )
    return dict(curves=curves, correlations=correlations)


def wilson(k, n):
    """Wilson score interval for one proportion."""
    if not n:
        return (np.nan, np.nan)
    z = 1.959963984540054
    p = k / n
    mid = p + z * z / (2 * n)
    delta = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((mid - delta) / (1 + z * z / n), (mid + delta) / (1 + z * z / n))


def fisher(k1, n1, k0, n0):
    """Two-sided Fisher test by fixed-margin hypergeometric probability ordering."""

    def choose(n, k):
        """Compute the log binomial coefficient."""
        return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)

    total = k0 + k1
    possible = list(range(max(0, total - n0), min(total, n1) + 1))
    logs = np.array([choose(n1, k) + choose(n0, total - k) for k in possible])
    probs = np.exp(logs - logs.max())
    return probs[logs <= logs[possible.index(k1)] + 1e-10].sum() / probs.sum()


def adjust(p, method):
    """Holm family-wise or Benjamini-Hochberg false discovery adjustment."""
    p = np.asarray(p)
    indices = np.argsort(p)
    order = np.arange(1, len(p) + 1)
    if method == "holm":
        a = np.maximum.accumulate(p[indices] * (len(p) + 1 - order))
    elif method == "bh":
        a = np.minimum.accumulate((p[indices] * len(p) / order)[::-1])[::-1]
    else:
        raise ValueError("unknown adjustment")
    return np.minimum(a, 1)[np.argsort(indices)]


def zeros(df):
    """Report each audit class, union of evaluable controls and binary tests."""
    zero = df[df[NT] == 0]
    results, tests, distribution = [], [], []
    other = zero[
        zero.zero_control.isin(
            ["no_level_support", "short_or_weak_background", "review"]
        )
    ]
    for name, group in [
        ("all", zero),
        ("without_support", other),
        *zero.groupby("zero_control"),
    ]:
        x = group.dropna(subset=[PRED])
        row = dict(group=name, **summary(group))
        if len(x):
            row["above10_and_wrong"] = int(
                ((x[PRED] > 10) & x.wrong_status.eq(1)).sum()
            )
            row["predicted_poly"] = int(x.shared_status.eq("poly_present").sum())
            row["predicted_failure"] = int(x.shared_status.eq("failure").sum())
            for key, event in [
                ("above5", x[PRED] > 5),
                ("above10", x[PRED] > 10),
                ("wrong", x.wrong_status.eq(1)),
            ]:
                k = int(event.sum())
                low, high = wilson(k, len(x))
                row.update(
                    {
                        key: k,
                        key + "_rate": k / len(x),
                        key + "_lo": low,
                        key + "_hi": high,
                    }
                )
            if name in ("hard_negative", "without_support"):
                for val in np.unique(
                    np.r_[0, np.arange(0, 21, 0.25), 25, 30, 40, 50, 75, 100, 150]
                ):
                    distribution.append(
                        dict(group=name, threshold=val, above=(x[PRED] > val).mean())
                    )
        results.append(row)
    a, b = [
        next(item for item in results if item["group"] == name)
        for name in ("hard_negative", "without_support")
    ]
    for key in ("above5", "above10", "wrong"):
        tests.append(
            dict(
                endpoint=key,
                k1=a[key],
                n1=a["n"],
                k0=b[key],
                n0=b["n"],
                delta=a[key + "_rate"] - b[key + "_rate"],
                p=fisher(a[key], a["n"], b[key], b["n"]),
            )
        )
    for t, p in zip(tests, adjust([t["p"] for t in tests], "holm"), strict=True):
        t["p_holm"] = p
    return dict(zero=results, zero_tests=tests, zero_curve=distribution)


def fit(x, factors):
    """Within-cell OLS with HC3 leverage including the absorbed intercepts."""
    cells = pd.factorize(list_key(x))[0]
    counts = np.bincount(cells)

    def center(values):
        """Absorb every observed length by POD5 combination."""
        sums = np.zeros((len(counts), values.shape[1]))
        np.add.at(sums, cells, values)
        return values - (sums / counts[:, None])[cells]

    features = x[factors].copy()
    for col in factors:
        if features[col].isna().any():
            mask = features[col].isna().astype(float)
            if not any(
                mask.equals(features[k])
                for k in features.columns
                if k.startswith("na_")
            ):
                features["na_" + col] = mask
    design = center(features.fillna(0).to_numpy(dtype=float))
    response = center(x[list(OUTCOMES)].to_numpy(dtype=float))
    check(np.linalg.matrix_rank(design) == design.shape[1], "rank deficient design")
    weights = np.linalg.pinv(design)
    beta = weights @ response
    errors = response - design @ beta
    leverage = 1 / counts[cells] + np.sum(design * weights.T, axis=1)
    check(leverage.max() < 1 - 1e-9, "unit leverage")
    se = np.sqrt((weights**2) @ ((errors / (1 - leverage[:, None])) ** 2))
    r2 = 1 - (errors**2).sum(axis=0) / (response**2).sum(axis=0)
    rows = []
    for i, key in enumerate(features.columns):
        for j, y in enumerate(OUTCOMES):
            b, s = beta[i, j], se[i, j]
            rows.append(
                dict(
                    term=key,
                    outcome=y,
                    n=len(x),
                    n_cells=len(counts),
                    coef=b,
                    se_hc3=s,
                    lo=b - 1.959964 * s,
                    hi=b + 1.959964 * s,
                    p=math.erfc(abs(b / s) / math.sqrt(2)) if s else np.nan,
                    within_r2=r2[j],
                    condition_number=np.linalg.cond(design),
                )
            )
    return rows


def list_key(x):
    """Make opaque observation-cell keys without numerical coding of lengths."""
    return pd.MultiIndex.from_frame(x[[NT, FILE]])


def regress(df):
    """Check aliases, missingness, complete cases and sensitivity to each file."""
    pos = df[df[NT] > 0].dropna(subset=[PRED]).copy()
    check(pos.cross_head_platform.equals(pos.multiple_platforms), "revisit alias")
    files = sorted(pos[FILE].unique())
    variants = [
        ("main", pos, MODEL),
        ("complete", pos.dropna(subset=MODEL), MODEL),
        ("tier", pos, ["tier3"]),
        ("without150", pos[pos[NT] != 150], [f for f in MODEL if f != "long_platform"]),
    ]
    for ix, file in enumerate(files, 1):
        variants.append((f"omit_{ix}", pos[pos[FILE] != file], MODEL))
    rows = []
    for name, x, factors in variants:
        terms = fit(x, factors)
        if name == "main":
            chosen = [r for r in terms if r["term"] in MODEL]
            for row, q in zip(
                chosen, adjust([r["p"] for r in chosen], "bh"), strict=True
            ):
                row["q_bh"] = q
        rows.extend(dict(spec=name, **r) for r in terms)
    return {"coefficients": rows}


def all_tables(df):
    """Assemble all five prespecified analyses."""
    rng = np.random.default_rng(SEED)
    return compare(df, rng) | continuous(df) | zeros(df) | regress(df)


def process(output):
    """Create a new restricted output directory with complete replay metadata."""
    import json

    started = datetime.now(UTC).isoformat()
    df, evidence = collect()
    results = all_tables(df)
    for row in results["coefficients"]:
        if row["spec"] == "main" and row["outcome"] == "abs_nt":
            print(row["term"], *[round(row[k], 4) for k in ["coef", "lo", "hi", "p"]])
    if not output:
        return
    _, root = paths()
    dest = root / output
    check(
        dest.parent == root
        and not dest.is_symlink()
        and not dest.exists()
        and dest.resolve().parent == root
        and dest.name.startswith("v5a_epoch15_"),
        "choose a new v5a_epoch15_* name inside results/training_evaluation",
    )
    os.umask(0o077)
    dest.mkdir(mode=0o700)
    tables = dest / "tables"
    tables.mkdir()

    def git(cwd):
        """Record the current repository state without touching weights."""
        return subprocess.check_output(
            ["git", "-C", str(cwd), "rev-parse", "HEAD"], text=True
        ).strip()

    meta = dict(
        **evidence,
        started=started,
        bootstrap_seed=SEED,
        draws=DRAWS,
        min_n=MIN_N,
        command=sys.argv,
        numpy=np.__version__,
        pandas=pd.__version__,
        python=sys.version,
        git=git(PROJECT),
        bonito=git(PROJECT / "src/bonito"),
        device="CPU",
        output_dir=str(dest),
        model_loaded=False,
        raw_signal_access=False,
        code_sha256={
            n: digest(HERE / n) for n in ["analysis.py", "cohort.py", "PROTOCOL.md"]
        },
    )
    df.to_csv(dest / "validation_join.tsv", sep="\t", mode="x", na_rep="NA")
    for name, table in results.items():
        pd.DataFrame(table).to_csv(
            tables / (name + ".tsv"), sep="\t", mode="x", index=False, na_rep="NA"
        )
    meta.update(
        sha256={
            str(p.relative_to(dest)): digest(p) for p in sorted(dest.rglob("*.tsv"))
        },
        finished=datetime.now(UTC).isoformat(),
        status="complete",
    )
    (dest / "analysis.json").write_text(
        json.dumps(meta, indent=2, allow_nan=False) + "\n"
    )
    print(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-name", help="Fresh external name, omitted for no writes"
    )
    process(parser.parse_args().output_name)

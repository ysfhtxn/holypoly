"""Paired validation analyses from an existing, verified V5-B length replay."""

import numpy as np
import pandas as pd
from cohort import FILE, NT, check
from interpret import score

RAW = "predicted_nt"
SHRUNK = "length_reliability_nt"
ZERO = "length_p07_nt"
BOTH = "reliability_p07_nt"
BINS = [0, 300, 350, 400, 450, 500, 600, np.inf]


def groups(df):
    """Keep per-read weighting and explicit denominators in all length strata."""
    yield "all", df
    for key, part in (("positive", df[df[NT] > 0]), ("long", df[df[NT] >= 80])):
        if len(part):
            yield key, part
    for key, part in df.groupby(NT):
        yield str(int(key)), part


def compare(df, variants, strata=()):
    """Compare each simulated policy to the same read's raw regression."""
    rows = []
    for name, part in groups(df):
        sets = [("all", "all", part)]
        for field in strata:
            sets.extend(
                (field, str(k), g) for k, g in part.groupby(field, dropna=False)
            )
        for field, key, g in sets:
            for variant in variants:
                values = g[variant]
                errors = (values - g[NT]).abs().where(~g.status_failure)
                rows.append(
                    dict(
                        group=name,
                        stratum=field,
                        value=key,
                        variant=variant,
                        within_1_pct=100 * errors.le(1).mean(),
                        within_5_pct=100 * errors.le(5).mean(),
                        **score(g, values),
                    )
                )
    return pd.DataFrame(rows)


def intervals(part, before, after, rng, draws):
    """Resample paired read changes within nominal length and source file."""
    valid = ~part.status_failure
    e1 = (part[before] - part[NT]).abs().where(valid)
    e2 = (part[after] - part[NT]).abs().where(valid)
    change = e2.le(10).astype(int) - e1.le(10).astype(int)
    values = np.column_stack([change, (e2 - e1).fillna(0), valid])
    totals = np.zeros((draws, 3))
    for ids in part.groupby([NT, FILE]).indices.values():
        for start in range(0, draws, 64):
            count = min(64, draws - start)
            totals[start : start + count] += values[
                rng.choice(ids, (count, len(ids)))
            ].sum(1)
    lo, hi = np.percentile(100 * totals[:, 0] / len(part), [2.5, 97.5])
    usable = totals[:, 2] > 0
    ae_lo, ae_hi = (
        np.percentile(totals[usable, 1] / totals[usable, 2], [2.5, 97.5])
        if usable.any()
        else [np.nan, np.nan]
    )
    return dict(
        before=before,
        after=after,
        n=len(part),
        valid=int(valid.sum()),
        gained=int(change.eq(1).sum()),
        lost=int(change.eq(-1).sum()),
        delta_pp=100 * change.mean(),
        lo_pp=lo,
        hi_pp=hi,
        delta_abs_nt=(e2 - e1).mean(),
        lo_abs_nt=ae_lo,
        hi_abs_nt=ae_hi,
    )


def timing_comparison(df, plan, seed, draws):
    """Rebuild fixed shrinkage and zeroing independently, without fitting to labels."""
    cutoff = plan["settings"]["rules"]["speed_log_sd_limit"]
    clamp = plan["model_config"]["s_local_clamp"]
    weight = 1 / (1 + (df.speed_log_sd / cutoff) ** 2)
    speed = plan["train_median"] ** (1 - weight) * df.s_original**weight
    zero = df.shared_status.eq("zero_nt") & df.prob_zero_nt.ge(0.7)
    shrunk = df[RAW] * df.s_used / speed.clip(*clamp)
    p07 = df[RAW].mask(zero, 0).mask(df.status_failure)
    check(
        np.allclose(speed, df.s_reliability)
        and np.allclose(shrunk, df[SHRUNK])
        and np.allclose(p07, df[ZERO], equal_nan=True),
        "archived timing or status drift",
    )
    data = df.assign(
        reliability_p07_nt=shrunk.mask(zero, 0).mask(df.status_failure),
        called_zero_p07=zero,
    )
    variants = [
        RAW,
        ZERO,
        SHRUNK,
        BOTH,
        "length_train_median_nt",
        "length_head_median_nt",
        "length_whole_read_nt",
    ]
    output = compare(data, variants, (FILE, "speed_reliability", "quality_tier"))
    rng = np.random.default_rng(seed)
    pairs = []
    for name, part in groups(data):
        for before, after in ((RAW, SHRUNK), (ZERO, BOTH), (RAW, BOTH), (SHRUNK, BOTH)):
            pairs.append(dict(group=name, **intervals(part, before, after, rng, draws)))
    keys = [
        NT,
        FILE,
        "label_source",
        "split",
        "shared_status",
        "failure_reason",
        "prob_zero_nt",
        "called_zero_p07",
        "speed_reliability",
        "speed_log_sd",
        "s_used",
        "s_reliability",
        "reliability_weight",
        *variants,
    ]
    return {
        "reads": data[keys].reset_index(),
        "comparison": output,
        "paired": pd.DataFrame(pairs),
    }


def period(gate, rate, alpha, cut, margin):
    """Count adjacent open middle frames, zero-based phase relative to chunk start."""
    idx = np.arange(len(gate))
    delta = rate - alpha
    active = (gate >= cut) & (idx >= margin) & (idx < len(idx) - margin)
    pairs = active[1:] & active[:-1]
    even = active & (idx % 2 == 0)
    odd = active & ~even
    return dict(
        pairs=int(pairs.sum()),
        flips=int(((delta[1:] * delta[:-1] < 0) & pairs).sum()),
        even=int(even.sum()),
        even_low=int((even & (delta < 0)).sum()),
        odd=int(odd.sum()),
        odd_high=int((odd & (delta > 0)).sum()),
    )


def phase_summary(rows):
    """Compute pooled frame fractions, separate from read-level mean effects."""
    result = {}
    for key, denom in (("flips", "pairs"), ("even_low", "even"), ("odd_high", "odd")):
        count = rows[denom].sum()
        result[denom] = int(count)
        result[key + "_pct"] = 100 * rows[key].sum() / count if count else np.nan
    return result


def rate_comparison(df, frames, plan):
    """Split the actual correction at two margins without dropping odd final frames."""
    beta = plan["model_config"]["rate_beta"]
    rows = []
    for uid, row in df.iterrows():
        g, r = frames[uid]
        delta = r - row.alpha
        mass = row.nt_per_unit * g * delta
        check(np.isclose(mass.sum(), row.R_nt, atol=1e-4), "R mismatch")
        for margin in (20, 30):
            # Split non-overlapping ends even on short reads with no interior.
            k = min(margin, (len(g) + 1) // 2)
            j = max(k, len(g) - margin)
            rows.append(
                dict(
                    read_id=uid,
                    margin=margin,
                    frames=len(g),
                    saturated=int(
                        (np.abs(delta / (beta * row.alpha)) >= 1 - plan["edge"]).sum()
                    ),
                    left_nt=mass[:k].sum(),
                    middle_nt=mass[k:j].sum(),
                    right_nt=mass[j:].sum(),
                    middle_frames=j - k,
                    **period(g, r, row.alpha, plan["gate_cut"], margin),
                )
            )
    reads = pd.DataFrame(rows).join(
        df[[NT, FILE, "R_nt", "label_source"]], on="read_id"
    )
    out = []
    for margin, part in reads.groupby("margin"):
        for name, g in groups(part):
            out.append(
                dict(
                    group=name,
                    margin=margin,
                    n=len(g),
                    with_pairs=g.pairs.gt(0).sum(),
                    saturated_pct=100 * g.saturated.sum() / g.frames.sum(),
                    mean_left_nt=g.left_nt.mean(),
                    mean_right_nt=g.right_nt.mean(),
                    mean_middle_nt=g.middle_nt.mean(),
                    mean_R_nt=g.R_nt.mean(),
                    **phase_summary(g),
                )
            )
    middle = reads[reads.margin.eq(30)].set_index("read_id").middle_nt
    data = df.assign(
        fixed4_nt=df.without_rate_nt + 4,
        edges_only_nt=df[RAW] - middle,
        middle_only_nt=df.without_rate_nt + middle,
    )
    variants = [RAW, "without_rate_nt", "fixed4_nt", "edges_only_nt", "middle_only_nt"]
    return {
        "phase": pd.DataFrame(out),
        "reads": reads,
        "comparison": compare(data, variants),
    }


def gate_partition(g, cut):
    """Split excluded soft mass before, between, and after threshold crossings."""
    active = np.flatnonzero(g >= cut)
    missing = 1 - g
    if not len(active):
        return dict(left=0.0, middle=0.0, right=0.0, never=missing.sum())
    i, j = active[0], active[-1] + 1
    return dict(
        left=missing[:i].sum(),
        middle=missing[i:j].sum(),
        right=missing[j:].sum(),
        never=0.0,
    )


def slope(part, knot):
    """Estimate Gate-sum change per candidate frame on either side of a fixed knot."""
    x = part.valid_frames.to_numpy(dtype=float)
    y = part.gate_sum.to_numpy(dtype=float)
    left = x <= knot

    def fit(mask):
        """Require distinct frame counts on the fitted side."""
        if mask.sum() < 3 or np.ptp(x[mask]) == 0:
            return np.nan
        xx = x[mask] - x[mask].mean()
        yy = y[mask] - y[mask].mean()
        return np.dot(xx, yy) / np.dot(xx, xx)

    return dict(
        knot=knot,
        n_left=left.sum(),
        n_right=(~left).sum(),
        slope_left=fit(left),
        slope_right=fit(~left),
    )


def gate_comparison(df, frames, plan):
    """Quantify observed compression with 150-nt controls for speed and file."""
    parts = pd.DataFrame(
        [gate_partition(frames[i][0], plan["gate_cut"]) for i in df.index],
        index=df.index,
    )
    removed = parts.mul(df.nt_per_unit * df.alpha, axis=0).add_suffix("_removed_nt")
    check(np.allclose(removed.sum(axis=1), -df.G_nt, atol=1e-4), "gate mass mismatch")
    data = df.join(removed)
    data["bin"] = pd.cut(data.valid_frames, BINS).astype(str)
    data["still_under"] = data.under_threshold & (data.gate_all_open_nt < data[NT] - 10)
    cols = [
        "valid_frames",
        "gate_sum",
        "raw_duration_ms",
        "gate_duration_ms",
        "s_used",
        "gate_delay_ms",
        "platform_gate_coverage",
        "G_nt",
        *removed.columns,
        "predicted_nt",
        "bias_nt",
        "abs_nt",
        "within_threshold",
    ]

    def summarize(keys):
        """Report counts and means on observed bins only."""
        grouped = data.groupby(keys, observed=True, dropna=False)
        return (
            grouped[cols]
            .mean()
            .join(grouped.size().rename("n"))
            .join(
                grouped[
                    [
                        "under_threshold",
                        "still_under",
                        "cap_below_band",
                        "has_platform",
                        "status_failure",
                    ]
                ].sum()
            )
            .reset_index()
        )

    slopes = []
    for name, subset in groups(data):
        if name not in ("long", "80", "100", "150"):
            continue
        focus = subset[subset.valid_frames.between(200, 600)]
        sets = [("all", "all", focus)]
        for key in (FILE, "speed_reliability"):
            sets.extend((key, str(v), g) for v, g in focus.groupby(key))
        for key, value, g in sets:
            for knot in (300, 350, 400):
                slopes.append(
                    dict(group=name, stratum=key, value=value, **slope(g, knot))
                )
    return {
        "reads": data[
            [
                NT,
                FILE,
                "label_source",
                "bin",
                *cols,
                "cap_below_band",
                "under_threshold",
                "still_under",
            ]
        ].reset_index(),
        "summary": summarize(NT),
        "bins": summarize([NT, "bin"]),
        "slopes": pd.DataFrame(slopes),
        "comparison": compare(data, [RAW, "gate_all_open_nt", "platform_open_nt"]),
    }

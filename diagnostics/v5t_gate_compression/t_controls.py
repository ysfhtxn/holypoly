"""Same-read Gate interventions under a constant or interval-bounded Rate."""

import numpy as np
import pandas as pd
from cohort import FILE, NT, check
from t_archive import PAIR_KEYS

CUTS = (0.3, 0.5, 0.7)
MIX = (0.25, 0.5, 0.75)
KEYS = [
    NT,
    FILE,
    "quality_tier",
    "speed_reliability",
    "focus",
    "status",
    "failure_reason",
]


def length_interval(snap, changed, stride):
    """Bound the unarchived local correction using the actual change in Gate mass.

    For G replaced by H, the deviation from alpha alone is bounded by beta
    times the new integral. Its change from the observed deviation is also
    bounded by beta * alpha * stride / speed * sum(abs(H-G)).
    """
    rows = snap.rows
    check(
        changed.shape == snap.gate.shape
        and (changed >= 0).all()
        and (changed <= 1).all(),
        "invalid replacement Gate",
    )
    unit = rows.alpha * stride / rows.s_used
    fixed = unit * snap.total(changed)
    if rows.rate_beta.eq(0).all():
        return fixed, fixed, fixed
    # Allow float32 roundoff in the recorded per-frame Rate computation.
    beta = rows.rate_beta + 1e-6
    width = unit * beta * snap.total(abs(changed - snap.gate))
    center = fixed + rows.rate_correction_nt
    low = np.maximum(fixed * (1 - beta), center - width)
    high = np.minimum(fixed * (1 + beta), center + width)
    check((low <= high + 1e-7).all(), "inconsistent local Rate bounds")
    return fixed, np.minimum(low, high), high


def change_gate(snap, changed, stride, method, donor_step=None):
    """Use the recipient alpha for a matched exact comparison, with separate bounds."""
    fixed, low, high = length_interval(snap, changed, stride)
    return (
        method,
        "constant_alpha",
        donor_step,
        snap.rows.constant_rate_nt,
        fixed,
        low,
        high,
    )


def no_local(snap):
    """Remove the local Rate at the original Gate and global alpha."""
    rows = snap.rows
    value = rows.constant_rate_nt
    return "no_local", "native", None, rows.predicted_nt, value, value, value


def rate_controls(snap, initial_alpha, stride):
    """Keep Gate fixed to remove local Rate or freeze alpha. Also force Gate open."""
    r = snap.rows
    yield no_local(snap)
    for name, raw in [
        ("alpha_0512", r.constant_rate_nt * initial_alpha / r.alpha),
        ("rate_one", r.constant_rate_nt / r.alpha),
    ]:
        yield name, "native", None, r.predicted_nt, raw, raw, raw
    yield change_gate(snap, np.ones_like(snap.gate), stride, "open")


def binary(snap, stride):
    """Apply fixed cutoffs to valid frames only. Ties are open."""
    for cut in CUTS:
        yield change_gate(
            snap, (snap.gate >= cut).astype(float), stride, f"cut_{cut:.1f}"
        )


def replacements(snap, donor, stride):
    """Transfer Gate while keeping timing, alpha, early calls and failures."""
    check(
        snap.rows[PAIR_KEYS].equals(donor.rows[PAIR_KEYS])
        and np.array_equal(snap.offsets, donor.offsets),
        "unaligned Gate donor",
    )
    return change_gate(snap, donor.gate, stride, "swap", int(donor.rows.step.iloc[0]))


def sweep(snap, stride):
    """Prespecified endpoint tradeoff controls, with no fitting on validation labels."""
    yield from binary(snap, stride)
    hard = (snap.gate >= 0.5).astype(float)
    for fraction in MIX:
        values = (1 - fraction) * snap.gate + fraction * hard
        yield change_gate(snap, values, stride, f"mix_{fraction:.2f}")
    yield change_gate(snap, np.ones_like(hard), stride, "open")
    yield no_local(snap)


def outputs(rows, raw, combined):
    """Apply the recipient's early calls and retain masked failures in both views."""
    value = raw.mask(rows.status.eq("zero_nt"), 0.0) if combined else raw
    return value.mask(rows.status.eq("failure"))


def paired(rows, control):
    """Keep raw regression, matched baseline, early output and interval separate."""
    method, reference, donor, ref, value, low, high = control
    check(
        np.isfinite(value).all()
        and value.ge(0).all()
        and np.isfinite(low).all()
        and np.isfinite(high).all()
        and low.ge(0).all()
        and low.le(high).all(),
        "invalid intervention",
    )
    info = dict(
        model=rows.model.iloc[0],
        step=int(rows.step.iloc[0]),
        method=method,
        donor_step=donor,
        reference=reference,
    )
    data = rows[KEYS].assign(
        **info,
        native_nt=rows.predicted_nt,
        reference_nt=ref,
        fixed_nt=value,
        combined_nt=outputs(rows, value, True),
        lower_nt=low,
        upper_nt=high,
    )
    return info, data


def differences(data, combined):
    """Compute matched nominal agreement and bounds; a failure never counts as a hit."""
    target = data[NT].to_numpy()
    ref = outputs(data, data.reference_nt, combined).to_numpy()
    val = outputs(data, data.fixed_nt, combined).to_numpy()
    low = outputs(data, data.lower_nt, combined).to_numpy()
    high = outputs(data, data.upper_nt, combined).to_numpy()
    delta = val - target
    ae = abs(delta)
    old = abs(ref - target)
    hit = ae <= 10
    prior = old <= 10
    return pd.DataFrame(
        dict(
            failures=np.isnan(val),
            error=delta,
            ae=ae,
            ref_ae=old,
            hits1=ae <= 1,
            hits5=ae <= 5,
            hits10=hit,
            ref_hits10=prior,
            gained10=hit & ~prior,
            lost10=~hit & prior,
            guaranteed10=(low >= target - 10) & (high <= target + 10),
            possible10=(low <= target + 10) & (high >= target - 10),
            under=delta < -10,
            over=delta > 10,
        ),
        index=data.index,
    )


def summarize(data, combined, groups):
    """Aggregate over explicit, potentially overlapping validation strata."""
    x = differences(data, combined)
    fields = [
        "failures",
        "hits1",
        "hits5",
        "hits10",
        "ref_hits10",
        "gained10",
        "lost10",
        "guaranteed10",
        "possible10",
        "under",
        "over",
    ]
    counts = x[fields].to_numpy(dtype=np.int64)
    ae = x.ae.to_numpy()
    old = x.ref_ae.to_numpy()
    delta = x.error.to_numpy()
    for group, mask in groups.items():
        totals = counts[mask].sum(axis=0)
        record = dict(zip(fields, totals, strict=True))
        n = int(mask.sum())
        usable = n - int(record["failures"])
        yield dict(
            group=group,
            mode="early_zero" if combined else "raw",
            n=n,
            **record,
            net10=record["hits10"] - record["ref_hits10"],
            within10=record["hits10"] / n,
            nominal_mae=np.nansum(ae[mask]) / usable if usable else np.nan,
            reference_mae=np.nansum(old[mask]) / usable if usable else np.nan,
            nominal_bias=np.nansum(delta[mask]) / usable if usable else np.nan,
        )


def tradeoff(data, masks):
    """Compare positive agreement and zero spill on the same eligible read sets."""
    metrics = differences(data, True)
    zero = masks["nt_0"] & data.status.ne("failure").to_numpy()
    before = data.reference_nt.to_numpy()
    after = data.fixed_nt.to_numpy()
    result = dict(
        failures=int(metrics.failures.sum()),
        zero_n=int(masks["nt_0"].sum()),
        zero_usable=int(zero.sum()),
        zero_raw_gt10=int((after[zero] > 10).sum()),
        ref_zero_raw_gt10=int((before[zero] > 10).sum()),
        new_zero_gt10=int(((before[zero] <= 10) & (after[zero] > 10)).sum()),
        cleared_zero_gt10=int(((before[zero] > 10) & (after[zero] <= 10)).sum()),
        zero_combined_gt10=int(data.combined_nt[zero].gt(10).sum()),
        zero_raw_mean_nt=after[zero].mean() if zero.any() else np.nan,
    )
    for field, key in [
        ("short", "nt_20_100"),
        ("long", "nt_150"),
        ("hard", "prior_short"),
    ]:
        mask = masks[key]
        result[field + "_n"] = int(mask.sum())
        for col in ("hits10", "gained10", "lost10", "guaranteed10", "possible10"):
            result[field + "_" + col] = int(metrics[col].to_numpy()[mask].sum())
        result[field + "_net10"] = (
            result[field + "_gained10"] - result[field + "_lost10"]
        )
    return result

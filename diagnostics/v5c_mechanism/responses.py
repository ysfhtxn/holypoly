"""Paired context and marginal extension responses from a completed cap study."""

import numpy as np
import pandas as pd
from backgrounds import PREFIX, TARGETS
from cohort import CLASSES, NT, check
from curves import summarize


def contrast(df, plan):
    """Attribute a length change to Gate duration and the Gate-weighted mean Rate."""
    samples_ms = plan["settings"]["calibration"]["sample_rate_hz"] / 1000
    scale = samples_ms / df.s_local.clip(*plan["model_config"]["s_local_clamp"])
    before = df.before_ms * scale
    after = df.effective_ms * scale
    valid = (before > 0) & (after > 0)
    prior = df.before_nt / before.where(valid)
    rate = df.nt / after.where(valid)
    gate_part = (after - before) * (rate + prior) / 2
    rate_part = (rate - prior) * (before + after) / 2
    delta = df.nt - df.before_nt
    check(
        np.isfinite(delta).all()
        and df.before_status.isin(CLASSES).all()
        and df.status.isin(CLASSES).all()
        and np.allclose((gate_part + rate_part)[valid], delta[valid], atol=1e-8),
        "invalid context decomposition",
    )
    return df.assign(
        change_nt=delta,
        abs_change_nt=delta.abs(),
        changed_gt10=delta.abs().gt(10),
        gate_component_nt=gate_part,
        mean_rate_component_nt=rate_part,
        decomposable=valid,
        changed_status=df.status.ne(df.before_status),
        zero=df.status.eq("zero_nt"),
        failure=df.status.eq("failure"),
    )


METRICS = [
    "change_nt",
    "abs_change_nt",
    "changed_gt10",
    "gate_component_nt",
    "mean_rate_component_nt",
    "decomposable",
    "changed_status",
    "zero",
    "failure",
]


def contexts(position, content, plan):
    """Pair all placements and contents against native and same-position zeros."""
    key = ["read_id", "left_samples"]
    shared = ["nt", "effective_ms", "status"]
    reference = position[position.left_samples.eq(PREFIX)].set_index(
        [*key, "background"]
    )
    repeat = content[content.background.isin(["real", "zero"])].set_index(
        [*key, "background"]
    )
    check(
        reference[shared].sort_index().equals(repeat[shared].sort_index()),
        "prefix controls disagree",
    )
    data = pd.concat(
        [position, content[~content.background.isin(["real", "zero"])]],
        ignore_index=True,
    )
    check(not data.duplicated([*key, "background"]).any(), "duplicate context")
    zeros = data[data.background.eq("zero")].set_index(key)[shared]
    native = data.assign(
        before_nt=data.native_nt,
        before_ms=data.native_effective_ms,
        before_status=data.native_status,
        reference="native",
    )
    paired = data.join(
        zeros.rename(
            columns=dict(
                nt="before_nt", effective_ms="before_ms", status="before_status"
            )
        ),
        on=key,
        validate="many_to_one",
    ).assign(reference="zero")
    check(
        np.allclose(paired.nt - paired.before_nt, paired.delta_vs_zero_nt, atol=1e-6),
        "same-position zero control changed",
    )
    df = contrast(pd.concat([native, paired], ignore_index=True), plan)
    keys = [NT, "reference", "left_samples", "background"]
    return dict(
        p2_reads=df,
        p2_summary=summarize(df, keys, METRICS),
        p2_duration=summarize(df, [*keys, "duration_band"], METRICS),
    )


def extensions(data, plan):
    """Compare adjacent doses on the exact same reads, retaining missing reasons."""
    key = "target_equiv_nt"
    data = data.sort_values(["read_id", key]).copy()
    groups = data.groupby("read_id", sort=False)
    check(
        not data.duplicated(["read_id", key]).any()
        and set(data[key]) == set(TARGETS)
        and groups.size().eq(len(TARGETS)).all()
        and groups.supported.transform("all").equals(data.common),
        "incomplete extension grid",
    )
    first = data[key].eq(TARGETS[0])
    data["from_target"] = (
        groups[key].shift().astype("Int64").astype("string").fillna("native")
    )
    for dest, field, base in (
        ("before_nt", "nt", "native_nt"),
        ("before_ms", "effective_ms", "native_effective_ms"),
        ("before_status", "status", "native_status"),
        ("before_equiv_nt", "actual_equiv_nt", "original_equiv_nt"),
    ):
        data[dest] = groups[field].shift().where(~first, data[base])
    eligible = data.supported & (first | groups.supported.shift(fill_value=False))
    data["paired"] = eligible
    df = contrast(data[eligible].copy(), plan)
    step = df.actual_equiv_nt - df.before_equiv_nt
    check(step.gt(0).all() and df.common.any(), "empty or reversed extension")
    df["step_equiv_nt"] = step
    df["marginal_response"] = df.change_nt / step
    df["gate_response"] = df.gate_component_nt / step
    df["rate_response"] = df.mean_rate_component_nt / step
    df["declined"] = df.change_nt.lt(0)
    keys = ["from_target", key]
    fields = [
        *METRICS,
        "nt",
        "step_equiv_nt",
        "marginal_response",
        "gate_response",
        "rate_response",
        "declined",
    ]
    tables = []
    for cohort, rows in (("paired", df), ("common", df[df.common])):
        for subset in (rows, rows.assign(**{NT: "all"})):
            tables.append(summarize(subset, [NT, *keys], fields).assign(cohort=cohort))
    added = df.columns.difference(data.columns)
    return dict(
        p3_reads=data.join(df[added]),
        p3_summary=pd.concat(tables, ignore_index=True),
        p3_support=data.groupby([NT, *keys, "reason", "paired", "common"], dropna=False)
        .size()
        .rename("n")
        .reset_index(),
    )

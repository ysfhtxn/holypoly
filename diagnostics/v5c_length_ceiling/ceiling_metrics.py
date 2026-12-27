"""Offline integral bounds, timing substitutions, interval audit and Gate effects."""

import json

import numpy as np
import pandas as pd
from cohort import FILE, NT, check
from measures import save_table
from window_metrics import ID

SPEEDS = ("nearest2", "head_median", "whole_read", "train_median", "reliability")
KEYS = ["model", ID, NT, "quality_tier", "status"]
BAND = 10


def summarize(rows, keys, function):
    """Preserve unknown strata and count every read once within a stratum."""
    return pd.DataFrame(
        [
            dict(zip(keys, key, strict=True), **function(part))
            for key, part in rows.groupby(keys, sort=False, dropna=False)
        ]
    )


def cohorts(rows):
    """Provide positive and zero summaries without mixing their denominators."""
    return rows.assign(cohort=np.where(rows[NT].eq(0), "zero", "positive"))


def compare(df):
    """Compare continuous outputs to the same nominal targets, retaining failures."""
    target = df[NT]
    failed = df.status.eq("failure")
    error = (df.output_nt - target).mask(failed)
    ae = error.abs()
    old = (df.reference_nt - target).abs().mask(failed)
    hit = ae.le(BAND)
    before = old.le(BAND)
    return dict(
        n=len(df),
        failures=failed.sum(),
        status_zero=df.status.eq("zero_nt").sum(),
        nominal_mae=ae.mean(),
        nominal_bias=error.mean(),
        median_ae=ae.median(),
        within1=ae.le(1).mean(),
        within5=ae.le(5).mean(),
        within10=hit.mean(),
        under=error.lt(-BAND).sum(),
        over=error.gt(BAND).sum(),
        gained10=(hit & ~before).sum(),
        lost10=(~hit & before).sum(),
        gain_pp=100 * (hit.mean() - before.mean()),
        ae_gain_nt=(old - ae).mean(),
    )


def band(values, target, status):
    """Return a signed tolerance category without folding failure into zero."""
    delta = values - target
    return np.select(
        [status.eq("failure"), delta.lt(-BAND), delta.gt(BAND)],
        ["failure", "under", "over"],
        default="within",
    )


def decompose(rows, config):
    """P0. Keep all valid frames, including the last partially covered stride."""
    df = rows.copy()
    stride = config["poly_stride"]
    low, high = config["s_local_clamp"]
    df["s_used"] = df.s_local.clip(low, high)
    unit = stride * df.alpha / df.s_used
    df["maximum_nt"] = unit * df.valid_frames
    df["gate_loss_nt"] = df.maximum_nt - df.predicted_nt
    df["effective_samples"] = stride * df.gate_frames
    df["rounding_samples"] = stride * df.valid_frames - df.samples
    template = np.where(df.model.eq("c2"), df.valid_frames, df.valid_frames // 2)
    check(
        df.rounding_samples.between(0, stride - 1).all()
        and df.gate_frames.between(0, df.valid_frames + 1e-4).all()
        and np.allclose(df.predicted_nt, df.gate_frames * unit, atol=0.01, rtol=0)
        and np.allclose(df.template_nt, template * unit, atol=0.01, rtol=0),
        "archived stride, Gate sum or endpoint alpha drift",
    )
    target = df[NT]
    required = (target - BAND).clip(lower=0)
    df["required_alpha_open"] = required * df.s_used / (stride * df.valid_frames)
    df["required_alpha_fixed_gate"] = (
        required * df.s_used / df.effective_samples.where(df.gate_frames.gt(0))
    )
    df["required_s_open"] = (
        stride * df.alpha * df.valid_frames / required.where(required.gt(0))
    )
    df["band"] = band(df.predicted_nt, target, df.status)
    df["open_band"] = band(df.maximum_nt, target, df.status)
    df["ceiling_short"] = df.open_band.eq("under")
    df["gate_under"] = df.band.eq("under") & ~df.ceiling_short
    df["ceiling_gap_nt"] = (required - df.maximum_nt).clip(lower=0)
    df["at_ceiling_1nt"] = df.gate_loss_nt.abs().le(1)
    df["alpha_one_nt"] = df.predicted_nt / df.alpha
    return cohorts(df)


def bound_summary(df):
    """Count errors that cannot be resolved by changing Gate alone."""
    ok = df.status.ne("failure")
    under = df.band.eq("under")
    limited = df.ceiling_short
    return dict(
        n=len(df),
        failures=(~ok).sum(),
        status_zero=df.status.eq("zero_nt").sum(),
        under=under.sum(),
        within=df.band.eq("within").sum(),
        over=df.band.eq("over").sum(),
        ceiling_short=limited.sum(),
        gate_under=df.gate_under.sum(),
        ceiling_share_of_under=limited.sum() / under.sum() if under.any() else np.nan,
        near_ceiling=(ok & df.at_ceiling_1nt).sum(),
        median_ceiling_gap_nt=df.ceiling_gap_nt[limited].median(),
        median_maximum_nt=df.maximum_nt[ok].median(),
        median_required_alpha_open=df.required_alpha_open[limited].median(),
    )


def bounds(df, out):
    """Persist the auditable read-level ceiling and its controls."""
    keys = [
        *KEYS,
        FILE,
        "role",
        "label_source",
        "label_status",
        "alpha",
        "s_local",
        "s_used",
        "samples",
        "valid_frames",
        "rounding_samples",
        "gate_frames",
        "effective_samples",
        "predicted_nt",
        "maximum_nt",
        "gate_loss_nt",
        "template_nt",
        "alpha_one_nt",
        "required_alpha_open",
        "required_alpha_fixed_gate",
        "required_s_open",
        "band",
        "open_band",
        "ceiling_short",
        "gate_under",
        "ceiling_gap_nt",
        "at_ceiling_1nt",
        "speed_reliability",
    ]
    save_table(df[keys], out / "p0_reads.tsv")
    for suffix, fields in (
        ("summary", ["cohort"]),
        ("by_length", [NT]),
        ("by_tier", [NT, "quality_tier"]),
    ):
        save_table(
            summarize(df, ["model", *fields], bound_summary), out / f"p0_{suffix}.tsv"
        )


def speed_summary(group):
    """Check whether alternative timing moves the bound and/or actual prediction."""
    base = group.ceiling_short
    new = group.new_ceiling_short
    return dict(
        **compare(group),
        ceiling_short=new.sum(),
        released=(base & ~new).sum(),
        newly_limited=(~base & new).sum(),
        released_and_hit=(base & group.output_band.eq("within")).sum(),
        median_local_over_alternative=group.local_over_alternative.median(),
        local_slower=group.local_over_alternative.gt(1).sum(),
        local_faster=group.local_over_alternative.lt(1).sum(),
        median_speed_delta_samples_per_nt=group.speed_delta_samples_per_nt.median(),
        median_shift_nt=(group.output_nt - group.reference_nt).median(),
        head_fallback=group.head_fallback.sum(),
    )


def timing(df, config, out):
    """P1. Swap only the model denominator and preserve the original Gate sum."""
    parts = []
    for method in ("local", *SPEEDS):
        speed = df["s_" + method].clip(*config["s_local_clamp"])
        ratio = df.s_used / speed
        pred = df.predicted_nt * ratio
        maximum = df.maximum_nt * ratio
        parts.append(
            df[
                [
                    *KEYS,
                    "cohort",
                    "speed_reliability",
                    "head_fallback",
                    "ceiling_short",
                    "s_local",
                    "speed_log_sd",
                    "selected_after_head",
                    "required_s_open",
                    "endpoint",
                ]
            ].assign(
                method=method,
                alternative_speed=speed,
                local_over_alternative=ratio,
                speed_delta_samples_per_nt=df.s_used - speed,
                reference_nt=df.predicted_nt,
                output_nt=pred,
                output_band=band(pred, df[NT], df.status),
                maximum_nt=maximum,
                new_ceiling_short=(maximum < df[NT] - BAND) & df.status.ne("failure"),
            )
        )
    rows = pd.concat(parts, ignore_index=True)
    save_table(rows, out / "p1_reads.tsv")
    keys = ["model", "method"]
    for suffix, fields in (
        ("summary", ["cohort"]),
        ("by_length", [NT]),
        ("by_reliability", [NT, "speed_reliability"]),
        ("by_ceiling", ["cohort", "ceiling_short"]),
    ):
        save_table(
            summarize(rows, keys + fields, speed_summary), out / f"p1_{suffix}.tsv"
        )


def platform_gaps(row):
    """Split a raw [start,end) into platform, left, internal and right samples."""
    spans = json.loads(row.matching_spans)
    check(bool(spans) == row.has_platform, "inconsistent platform indicator")
    if not spans:
        check(row.platform_samples == 0, "missing platform intervals")
        return np.nan, np.nan, np.nan
    end = row.chunk_start_sample
    total = 0
    for left, right in spans:
        check(
            end <= left < right <= row.chunk_end_sample, "invalid platform coordinates"
        )
        total += right - left
        end = right
    check(total == row.platform_samples, "platform duration drift")
    return (
        spans[0][0] - row.chunk_start_sample,
        end - spans[0][0] - total,
        row.chunk_end_sample - end,
    )


def duration_table(df, config):
    """P2. Compute necessary extra input under all-open Gate and fixed timing."""
    stride = config["poly_stride"]
    fields = [
        *KEYS,
        "cohort",
        "chunk_start_sample",
        "chunk_end_sample",
        "samples",
        "valid_frames",
        "sample_rate_hz",
        "s_used",
        "speed_reliability",
        "alpha",
        "effective_samples",
        "maximum_nt",
        "predicted_nt",
        "ceiling_short",
        "gate_under",
        "band",
        "has_platform",
        "platform_samples",
        "platform_coverage",
        "endpoint",
        "right_edge_unknown",
        "cross_head_platform",
        "uncertain_boundary",
        "internal_interruption",
        "multiple_platforms",
        "move_anomaly",
    ]
    rows = df[fields].copy()
    rows[["left_gap_samples", "internal_gap_samples", "right_gap_samples"]] = np.array(
        [platform_gaps(row) for row in df.itertuples()]
    )
    rows["endpoint"] = rows.endpoint.fillna("unknown")
    rows["candidate_ms"] = 1000 * df.samples / df.sample_rate_hz
    rows["effective_ms"] = 1000 * df.effective_samples / df.sample_rate_hz
    frames = np.ceil((df[NT] - BAND).clip(lower=0) * df.s_used / (stride * df.alpha))
    more = (frames - df.valid_frames).clip(lower=0)
    # The first extra frame needs just one sample beyond the current frame end.
    extra = ((frames - 1) * stride + 1 - df.samples).clip(lower=0)
    rows["required_extra_frames"] = more.mask(df.status.eq("failure"))
    rows["required_extra_samples"] = extra.mask(df.status.eq("failure"))
    rows["required_extra_ms"] = 1000 * rows.required_extra_samples / df.sample_rate_hz
    rows["available_left_samples"] = df.chunk_start_sample
    rows["available_right_samples"] = df.raw_signal_length - df.chunk_end_sample
    # Hold alpha and the candidate fixed, varying only the all-open denominator.
    median = df.s_train_median.clip(*config["s_local_clamp"])
    rows["train_median_max_nt"] = stride * df.alpha * df.valid_frames / median
    rows["still_short_at_train_median"] = df.ceiling_short & (
        rows.train_median_max_nt < df[NT] - BAND
    )
    rows["deficit_group"] = np.select(
        [df.status.eq("failure"), df[NT].eq(0), df.ceiling_short, df.gate_under],
        ["failure", "zero", "ceiling_short", "gate_under"],
        default="other_positive",
    )
    check(
        rows.required_extra_samples.gt(0).equals(df.ceiling_short),
        "duration deficit disagrees with ceiling",
    )
    return rows


def duration_summary(df):
    """Report evidence coverage so unknown boundaries cannot become negative flags."""
    return dict(
        n=len(df),
        failures=df.status.eq("failure").sum(),
        no_platform=(~df.has_platform).sum(),
        still_short_at_train_median=df.still_short_at_train_median.sum(),
        median_frames=df.valid_frames.median(),
        median_s_used=df.s_used.median(),
        median_candidate_ms=df.candidate_ms.median(),
        median_effective_ms=df.effective_ms.median(),
        median_required_extra_ms=df.required_extra_ms.median(),
        median_left_gap_samples=df.left_gap_samples.median(),
        median_right_gap_samples=df.right_gap_samples.median(),
        median_internal_gap_samples=df.internal_gap_samples.median(),
        median_coverage=df.platform_coverage.median(),
        **{
            key + suffix: value
            for key in (
                "right_edge_unknown",
                "cross_head_platform",
                "uncertain_boundary",
                "internal_interruption",
                "multiple_platforms",
                "move_anomaly",
            )
            for suffix, value in [
                ("_yes", df[key].eq(1).sum()),
                ("_missing", df[key].isna().sum()),
            ]
        },
    )


def duration(df, config, out):
    """Export separate timing/edge evidence and keep missing indicators visible."""
    rows = duration_table(df, config)
    save_table(rows, out / "p2_reads.tsv")
    keys = ["model", "deficit_group"]
    for suffix, fields in (
        ("summary", []),
        ("by_length", [NT]),
        ("by_endpoint", ["endpoint"]),
        ("by_speed", ["speed_reliability"]),
    ):
        save_table(
            summarize(rows, keys + fields, duration_summary), out / f"p2_{suffix}.tsv"
        )


def effect_summary(df):
    """Compare the observed Gate to one explicit reference, including overshoots."""
    valid = df.status.ne("failure")
    return dict(
        **compare(df),
        better_gt1=(valid & df.ae_gain_nt.gt(1)).sum(),
        worse_gt1=(valid & df.ae_gain_nt.lt(-1)).sum(),
        median_suppression_nt=df.suppression_nt[valid].median(),
        over_to_under=(df.reference_band.eq("over") & df.band.eq("under")).sum(),
        within_to_under=(df.reference_band.eq("within") & df.band.eq("under")).sum(),
        over_to_within=(df.reference_band.eq("over") & df.band.eq("within")).sum(),
    )


def gate_effects(df, out):
    """P5. Keep C5's phase template distinct from its all-open upper bound."""
    parts = []
    for name, rows, reference in (
        ("all_open", df, "maximum_nt"),
        ("odd_template", df[df.model.eq("c5")], "template_nt"),
    ):
        if rows.empty:
            continue
        ref = rows[reference]
        pred = rows.predicted_nt
        parts.append(
            rows[
                [
                    *KEYS,
                    "cohort",
                    "band",
                    "valid_frames",
                    "s_used",
                    "ceiling_short",
                    "speed_reliability",
                    "endpoint",
                ]
            ].assign(
                reference=name,
                reference_nt=ref,
                output_nt=pred,
                reference_band=band(ref, rows[NT], rows.status),
                suppression_nt=ref - pred,
                ae_gain_nt=((ref - rows[NT]).abs() - (pred - rows[NT]).abs()).mask(
                    rows.status.eq("failure")
                ),
            )
        )
    table = pd.concat(parts, ignore_index=True)
    keys = ["model", "reference"]
    save_table(table, out / "p5_reads.tsv")
    for suffix, fields in (
        ("summary", ["cohort"]),
        ("by_length", [NT]),
        ("by_tier", [NT, "quality_tier"]),
    ):
        save_table(
            summarize(table, keys + fields, effect_summary), out / f"p5_{suffix}.tsv"
        )
    counts = (
        table.groupby(keys + [NT, "reference_band", "band"])
        .size()
        .reset_index(name="n")
    )
    save_table(counts, out / "p5_transitions.tsv")

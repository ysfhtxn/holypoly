"""Frozen prediction versus fixed duration rules on identical validation reads."""

import numpy as np
import pandas as pd
from cohort import NT, check
from curves import bands, summarize

FRAME_EDGES = [0, 300, 350, 400, 500, np.inf]
KEYS = [
    "read_id",
    NT,
    "label_source",
    "quality_tier",
    "valid_frames",
    "s_local",
    "half_match",
    "model",
    "predicted_nt",
    "shared_status",
    "label_status",
    "failure_reason",
    "failure",
    "zero",
]


def compare(scores, proxy, name):
    """Measure signed improvement against nominal weak labels, with paired failures."""
    df = scores[KEYS].copy()
    check(
        proxy.index.equals(df.index) and np.isfinite(proxy).all(),
        "invalid duration proxy",
    )
    df["baseline"] = name
    df["baseline_nt"] = proxy
    df["suppression_nt"] = proxy - df.predicted_nt
    df["band"] = bands(df.valid_frames, FRAME_EDGES)
    valid = ~df.failure
    df["status_ok"] = df.shared_status.eq(df.label_status)
    a = (df.predicted_nt - df[NT]).where(valid)
    b = (proxy - df[NT]).where(valid)
    df["model_bias_nt"], df["baseline_bias_nt"] = a, b
    df["model_abs_nt"], df["baseline_abs_nt"] = a.abs(), b.abs()
    df["gain_nt"] = b.abs() - a.abs()
    for k in (1, 5, 10):
        df[f"model_within{k}"] = a.abs().le(k)
        df[f"baseline_within{k}"] = b.abs().le(k)
    df["rescued10"] = df.model_within10 & ~df.baseline_within10
    df["lost10"] = ~df.model_within10 & df.baseline_within10
    df["joint10"] = df.status_ok & df.model_within10
    df["baseline_joint10"] = df.status_ok & df.baseline_within10
    return df


def report(df, keys):
    """Separate paired error changes, hit counts and shared status errors."""
    fields = [
        "model_bias_nt",
        "baseline_bias_nt",
        "model_abs_nt",
        "baseline_abs_nt",
        "gain_nt",
        "suppression_nt",
        "joint10",
        "baseline_joint10",
        "status_ok",
    ]
    fields += [f"{k}_within{n}" for k in ("model", "baseline") for n in (1, 5, 10)]
    groups = df.groupby(keys, observed=True, sort=False)
    totals = groups.agg(
        failures=("failure", "sum"),
        zero_calls=("zero", "sum"),
        rescued10=("rescued10", "sum"),
        lost10=("lost10", "sum"),
        median_gain_nt=("gain_nt", "median"),
        median_model_abs_nt=("model_abs_nt", "median"),
        median_baseline_abs_nt=("baseline_abs_nt", "median"),
    )
    return summarize(df, keys, fields).join(totals, on=keys, validate="one_to_one")


def benefits(scores):
    """C5 only. Contrast a fully open odd phase against the archived integration."""
    c5 = scores.loc[scores.model.eq("c5")]
    check(c5.rate_correction_nt.abs().le(1e-6).all(), "expected global-only C5")
    df = compare(c5, c5.floor_nt, "odd_open")
    df["effect"] = np.select(
        [df.failure, df.half_match, df.gain_nt.gt(0), df.gain_nt.lt(0)],
        ["failure", "matched", "improved", "worsened"],
        default="tie",
    )
    return dict(
        p4_reads=df,
        p4_summary=report(df, [NT]),
        p4_by_match=report(df, [NT, "half_match"]),
        p4_by_frames=report(df, [NT, "band"]),
        p4_by_quality=report(df, [NT, "quality_tier"]),
    )


def panel_effects(tables, benefits_df):
    """Link gains to measured odd-frame closure, support and boundary risk."""
    cols = {
        "p0": ["closed_left", "closed_right", "internal", "deficit_nt"],
        "p1": [
            "supported",
            "inside_deficit_nt",
            "outside_deficit_nt",
            "closed_minus_open_platform",
        ],
        "p2": ["paired", "left_inside_ms", "right_inside_ms", "right_edge_unknown"],
    }
    matched = benefits_df.set_index("read_id")
    panel = matched.loc[tables["p0_reads"].read_id].copy()
    for key, fields in cols.items():
        data = tables[key + "_reads"].set_index("read_id")
        check(data.index.equals(panel.index), "misaligned panel effects")
        panel = panel.join(data[fields], validate="one_to_one")
    values = [
        "gain_nt",
        "rescued10",
        "lost10",
        *(k for keys in cols.values() for k in keys),
    ]
    return dict(
        p4_panel=panel.reset_index(),
        p4_by_effect=summarize(panel, [NT, "effect"], values),
    )


def baselines(scores):
    """Use raw sample count, no phase or rounding, and no validation-fitted scale."""
    fixed = scores[scores.model.eq("c2")].alpha.unique()
    check(len(fixed) == 1, "missing constant C2 scale")
    raw = scores.raw_duration_nt
    effective = scores.alpha.where(scores.model.ne("c5"), scores.alpha / 2)
    df = pd.concat(
        [
            compare(scores, raw, "raw"),
            compare(scores, raw * fixed[0], "shared_c2_alpha"),
            compare(scores, raw * effective, "own_scale"),
        ],
        ignore_index=True,
    )
    keys = ["model", "baseline"]
    return dict(
        p5_reads=df,
        p5_summary=report(df, keys),
        p5_by_length=report(df, [*keys, NT]),
        p5_by_quality=report(df, [*keys, "quality_tier"]),
    )

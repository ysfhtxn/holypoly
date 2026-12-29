"""V5-F archival comparisons. Nominal lengths are weak labels throughout."""

import numpy as np
import pandas as pd
from cohort import FILE, NT, check
from phase_metrics import means, units
from timing import METHODS

ID = "read_id"


def cohorts(data):
    """Keep the two historical focus strata fixed without using new predictions."""
    focus = data.focus
    sensitive = focus & data.varies_with_speed
    limited = focus & data.all_usable_limited
    check(
        data.index.is_unique
        and data[NT].eq(150).all()
        and data.model.eq("d4").all()
        and (sensitive ^ limited).equals(focus)
        and data.loc[focus, "usable_methods"].eq(len(METHODS)).all()
        and data.loc[sensitive, "hits"].gt(0).all()
        and data.loc[limited, "hits"].eq(0).all(),
        "ambiguous V5-E timing strata",
    )
    return data.assign(
        group=np.select(
            [sensitive, limited],
            ["timing_sensitive", "limited_all"],
            default="other_150",
        )
    )


def timing(job):
    """Compare duration, speed, edge and fallback evidence across the 999 reads."""
    cases = job.cases.copy()
    times = job.times
    check(
        set(times.method) == set(METHODS)
        and set(times.read_id) == set(cases.index)
        and len(times) == len(cases) * len(METHODS)
        and not times.duplicated([ID, "method"]).any(),
        "incomplete timing grid",
    )
    counts = (
        times[times.usable]
        .groupby(ID)[["limited", "within10"]]
        .sum()
        .reindex(cases.index)
    )
    check(
        counts.limited.eq(cases.limited_methods).all()
        and counts.within10.eq(cases.hits).all(),
        "timing consensus mismatch",
    )
    times = times.join(cases.group, on=ID, validate="many_to_one")
    cases["gate_fraction"] = cases.gate_sum / cases.valid_frames
    cases["gap_nt"] = (140 - cases.native_open_nt).clip(lower=0)
    cases["missing_ms"] = (
        cases.gap_nt
        * cases.s_local.clip(*job.head["s_local_clamp"])
        / cases.alpha
        * 1000
        / cases.sample_rate_hz
    )
    cases["nearest2_ratio"] = cases.s_nearest2 / cases.s_local
    cases["duration_bin_ms"] = (cases.raw_duration_ms // 30) * 30
    cases["any_hit"] = cases.hits.gt(0)
    cols = [
        "predicted_nt",
        "native_open_nt",
        "gate_fraction",
        "raw_duration_ms",
        "missing_ms",
        "gap_nt",
        "s_local",
        "nearest2_ratio",
        "speed_log_sd",
        "platform_coverage",
        "platform_gap_ms",
        "right_edge_unknown",
        "at_read_end",
        "uncertain_boundary",
        "internal_interruption",
        "move_anomaly",
        "any_hit",
        "zero",
        "failure",
    ]
    rows = cases.reset_index()
    summary = means(rows, ["group"], cols)
    med = (
        cases.groupby("group")[
            ["raw_duration_ms", "s_local", "missing_ms", "platform_coverage"]
        ]
        .median()
        .add_prefix("median_")
    )
    return dict(
        p4_reads=rows,
        p4_summary=summary.join(med, on="group"),
        p4_by_duration=means(rows, ["group", "duration_bin_ms"], cols),
        p4_by_quality=means(rows, ["group", "quality_tier"], cols),
        p4_by_file=means(rows, ["group", FILE], cols),
        p4_methods=times.groupby(["group", "method"])
        .agg(
            n=(ID, "size"),
            usable=("usable", "sum"),
            fallback=("fallback", "sum"),
            limited=("limited", "sum"),
            within10=("within10", "sum"),
            gained=("gained10", "sum"),
            lost=("lost10", "sum"),
            median_nt=("estimate_nt", "median"),
        )
        .reset_index(),
    )


def matched(frame):
    """Match D4 reads by equal valid-frame count and at most 2% speed ratio."""
    parts = []
    fields = [ID, "valid_frames", "s_used", "predicted_nt", "open_nt", "gate_fraction"]
    good = frame[~frame.failure & frame.model.eq("d4")]
    for low, high in [(0, 20), (0, 40), (0, 60), (80, 100), (100, 150)]:
        a, b = [good.loc[good[NT].eq(k), fields] for k in (low, high)]
        pairs = a.merge(b, on="valid_frames", suffixes=("_low", "_high"))
        diff = np.abs(np.log(pairs.s_used_low / pairs.s_used_high))
        pairs = pairs.assign(log_speed_gap=diff)[diff <= np.log(1.02)]
        pairs = pairs.sort_values(["log_speed_gap", "read_id_low", "read_id_high"])
        # Greedy one-to-one pairing per contrast, independent of model outputs.
        used = set()
        chosen = []
        for row in pairs.itertuples():
            if row.read_id_low not in used and row.read_id_high not in used:
                chosen.append(row.Index)
                used.update((row.read_id_low, row.read_id_high))
        if chosen:
            p = pairs.loc[chosen]
            parts.append(
                p.assign(
                    low_nt=low,
                    high_nt=high,
                    prediction_gap_nt=p.predicted_nt_high - p.predicted_nt_low,
                    open_gap_nt=p.open_nt_high - p.open_nt_low,
                    gate_gap=p.gate_fraction_high - p.gate_fraction_low,
                )
            )
    check(parts, "no duration-matched pairs")
    return pd.concat(parts, ignore_index=True)


def controls(job):
    """Compare raw outputs with fixed duration formulas, without fitting a scale."""
    df = job.scores.copy()
    u = units(df, job.head)
    df["s_used"] = df.s_local.clip(*job.head["s_local_clamp"])
    df["duration_nt"] = df.valid_frames * u
    df["open_nt"] = df.duration_nt * df.alpha
    df["floor_half_nt"] = (df.valid_frames // 2) * u * df.alpha
    df["train_speed_nt"] = (
        df.valid_frames * job.head["poly_stride"] / job.plan["train_median"]
    )
    df["gate_loss_nt"] = df.open_nt - df.predicted_nt
    check(
        np.allclose(df.gate_sum * u * df.alpha, df.predicted_nt, rtol=0, atol=0.01),
        "raw length does not match the archived Gate integral",
    )
    fields = [
        "predicted_nt",
        "duration_nt",
        "open_nt",
        "floor_half_nt",
        "train_speed_nt",
        "gate_fraction",
        "gate_loss_nt",
        "failure",
        "zero",
    ]
    for model in ("predicted", "duration", "open", "floor_half", "train_speed"):
        y = df[model + "_nt"].mask(df.failure)
        error = (y - df[NT]).abs()
        df[model + "_abs_nt"] = error
        df[model + "_hit10"] = error.le(10)
        df[model + "_to_model_nt"] = (y - df.predicted_nt).abs()
        fields.extend([model + "_abs_nt", model + "_hit10", model + "_to_model_nt"])
    pairs = matched(df)
    return dict(
        p5_reads=df,
        p5_summary=means(df, ["model", NT], fields),
        p5_by_quality=means(df, ["model", NT, "quality_tier"], fields),
        p5_by_focus=means(df[df[NT].eq(150)], ["model", "focus"], fields),
        p5_pairs=pairs,
        p5_pair_summary=means(
            pairs,
            ["low_nt", "high_nt"],
            ["log_speed_gap", "prediction_gap_nt", "open_gap_nt", "gate_gap"],
        ),
    )

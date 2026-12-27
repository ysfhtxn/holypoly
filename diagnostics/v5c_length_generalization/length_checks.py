"""Stage X. Frozen-gradient sensitivity and a signed 150 nt decomposition."""

import numpy as np
import pandas as pd
from ceiling_metrics import band, compare, summarize
from cohort import FILE, NT, check
from measures import save_table

WEIGHTS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)


def balance(group):
    """Compute the local zero-weight crossover with the positive group held fixed."""
    z = group[NT].eq(0)
    zero = group.unit_gradient[z].sum()
    positive = group.unit_gradient[~z].sum()
    total = group.weighted_gradient.sum()
    return dict(
        n=len(group),
        zero_n=z.sum(),
        positive_n=(~z).sum(),
        failures=group.status.eq("failure").sum(),
        zero_sum=group.weighted_gradient[z].sum(),
        positive_sum=positive,
        net_sum=total,
        net_mean=total / len(group),
        descent_alpha="down" if total > 0 else "up" if total < 0 else "flat",
        balance_weight=-positive / zero if zero > 0 and positive <= 0 else np.nan,
    )


def weight_scan(rows, loss, out):
    """P4. Reweight archived derivatives analytically, leaving training unchanged."""
    base = loss["zero_nt_length_weight"]
    check(base > 0, "need positive archived zero length weight")
    zero = rows[NT].eq(0)
    unit = rows.d_loss_d_log_alpha / np.where(zero, base, 1.0)
    columns = [NT, FILE, "status", "predicted_nt", "d_loss_d_log_alpha"]
    parts = []
    for weight in sorted({*WEIGHTS, base}):
        parts.append(
            rows[columns].assign(
                zero_weight=weight,
                archived_weight=base,
                unit_gradient=unit,
                weighted_gradient=unit * np.where(zero, weight, 1.0),
            )
        )
    data = pd.concat(parts).reset_index()
    save_table(data, out / "p4_reads.tsv")
    for suffix, extra in (("summary", []), ("by_file", [FILE])):
        result = summarize(data, ["zero_weight", *extra], balance)
        save_table(result, out / f"p4_{suffix}.tsv")


def breakdown(rows):
    """Split signed error at fixed alpha into duration, speed and Gate increments."""
    data = rows.loc[rows[NT].eq(150)].drop(
        columns=["ix_signal", "ix_duration"], errors="ignore"
    )
    check(len(data), "no 150 nt cases")
    valid = data.status.ne("failure")
    data["duration_nt"] = (data.train_median_max_nt - data[NT]).where(valid)
    data["speed_nt"] = (data.maximum_nt - data.train_median_max_nt).where(valid)
    data["gate_nt"] = (data.predicted_nt - data.maximum_nt).where(valid)
    data["residual_nt"] = (data.predicted_nt - data[NT]).where(valid)
    data["median_band"] = band(data.train_median_max_nt, data[NT], data.status)
    data["reliable_band"] = band(data.reliable_nt, data[NT], data.status)
    data["mechanism"] = np.select(
        [
            ~valid,
            data.gate_under,
            data.ceiling_short & data.median_band.ne("under"),
            data.ceiling_short,
        ],
        ["failure", "gate_under", "speed_sensitive", "short_at_both_speeds"],
        default="not_under",
    )
    check(
        np.allclose(
            data.duration_nt + data.speed_nt + data.gate_nt,
            data.residual_nt,
            equal_nan=True,
        ),
        "150 nt residual mismatch",
    )
    return data


def long_summary(group):
    """Report paired effects and incomplete edge annotations separately."""
    valid = group.status.ne("failure")
    return dict(
        n=len(group),
        failures=(~valid).sum(),
        under=group.band.eq("under").sum(),
        within=group.band.eq("within").sum(),
        over=group.band.eq("over").sum(),
        mean_duration_nt=group.duration_nt.mean(),
        mean_speed_nt=group.speed_nt.mean(),
        mean_gate_nt=group.gate_nt.mean(),
        nominal_bias=group.residual_nt.mean(),
        median_extra_ms=group.required_extra_ms[valid].median(),
        median_frames=group.valid_frames[valid].median(),
        median_speed=group.s_used[valid].median(),
        median_coverage=group.platform_coverage[valid].median(),
        unknown_right=group.right_edge_unknown.eq(1).sum(),
        missing_right_flag=group.right_edge_unknown.isna().sum(),
        interrupted=group.internal_interruption.eq(1).sum(),
        missing_interruption=group.internal_interruption.isna().sum(),
        under_to_hit=(group.band.eq("under") & group.reliable_band.eq("within")).sum(),
        over_to_under=(group.open_band.eq("over") & group.band.eq("under")).sum(),
        within_to_under=(group.open_band.eq("within") & group.band.eq("under")).sum(),
    )


def long_reads(rows, out):
    """P5. Audit the four fixed counterfactuals on all nominal 150 nt reads."""
    df = breakdown(rows)
    save_table(df.reset_index(), out / "p5_reads.tsv")
    for suffix, keys in (
        ("summary", ["mechanism"]),
        ("by_speed", ["mechanism", "speed_reliability"]),
        ("by_tier", ["mechanism", "quality_tier"]),
    ):
        save_table(summarize(df, keys, long_summary), out / f"p5_{suffix}.tsv")
    parts = []
    for method in ("train_median_max_nt", "maximum_nt", "predicted_nt", "reliable_nt"):
        part = df.assign(reference_nt=df.predicted_nt, output_nt=df[method])
        parts.append(dict(method=method, **compare(part)))
    save_table(pd.DataFrame(parts), out / "p5_methods.tsv")
    transitions = df.groupby(["median_band", "open_band", "band", "reliable_band"])
    save_table(transitions.size().reset_index(name="n"), out / "p5_transitions.tsv")

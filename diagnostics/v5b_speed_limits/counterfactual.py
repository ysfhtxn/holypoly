"""Offline validation probes for speed, bounded Rate and partial Gate opening."""

import numpy as np
import pandas as pd
from cohort import NT, check
from measures import save_table

GRID = tuple(i / 10 for i in range(11))
BAND = 10
META = [
    NT,
    "label_source",
    "label_status",
    "shared_status",
    "quality_tier",
    "speed_reliability",
]


def components(rows, plan):
    """Verify the archived integral and recover its sufficient statistics in nt."""
    cfg = plan["model_config"]
    stride = cfg["poly_stride"]
    beta = cfg["rate_beta"]
    data = rows.copy()
    samples = data.chunk_end_sample - data.chunk_start_sample
    check(
        (samples > 0).all()
        and ((samples + stride - 1) // stride).equals(data.valid_frames)
        and data.alpha.nunique() == 1
        and data.alpha.iloc[0] > 0
        and (data.s_local > 0).all(),
        "inconsistent frame count, alpha or s_local",
    )
    data["duration_ms"] = (
        samples * 1000 / plan["settings"]["calibration"]["sample_rate_hz"]
    )
    data["s_used"] = data.s_local.clip(*cfg["s_local_clamp"])
    unit = stride / data.s_used
    data["duration_nt"] = unit * data.valid_frames
    data["gated_nt"] = unit * data.gate_sum
    data["gate_mean"] = data.gate_sum / data.valid_frames
    data["rate_max"] = data.alpha * (1 + beta)
    data["cap_nt"] = data.duration_nt * data.rate_max
    data["gate_cap_nt"] = data.gated_nt * data.rate_max
    data["all_open_rate"] = data.gate_all_open_nt / data.duration_nt
    data["effective_rate"] = data.prediction_nt / data.gated_nt.where(data.gated_nt > 0)
    check(
        data.gate_mean.between(0, 1 + 1e-6).all()
        and (data.prediction_nt >= 0).all()
        and (data.prediction_nt <= data.gate_all_open_nt + 1e-5).all()
        and (data.prediction_nt <= data.gate_cap_nt + 0.01).all()
        and (data.gate_all_open_nt <= data.cap_nt + 0.01).all()
        and (data.all_open_rate >= data.alpha * (1 - beta) - 1e-5).all()
        and np.allclose(data.prediction_nt, data.predicted_nt, rtol=0, atol=0.01)
        and np.allclose(
            data.prediction_nt,
            data.gated_nt * data.alpha + data.rate_correction_nt,
            rtol=0,
            atol=0.01,
        ),
        "Gate/Rate integral or archived prediction mismatch",
    )
    return data


def policies(data, plan, ramp):
    """Return median weights from inference-time timing evidence only."""
    sd = data.speed_log_sd
    check(
        np.isfinite(sd).all()
        and (sd >= 0).all()
        and data.speed_reliability.isin(["stable", "variable"]).all(),
        "missing timing evidence",
    )
    limit = plan["settings"]["rules"]["speed_log_sd_limit"]
    reliability = 1 / (1 + (sd / limit) ** 2)
    check(np.allclose(reliability, data.reliability_weight), "timing weights changed")
    variable = data.speed_reliability.eq("variable").astype(float)
    lo, hi = ramp
    check(0 <= lo < hi, "invalid duration ramp")
    duration = ((data.duration_ms - lo) / (hi - lo)).clip(0, 1)
    return dict(
        local=duration * 0,
        dispersion=1 - reliability,
        variable_only=variable,
        variable_dispersion=variable * (1 - reliability),
        duration=duration,
        duration_dispersion=duration * (1 - reliability),
        duration_variable=duration * variable,
    )


def denominator(local, weight, plan):
    """Geometric interpolation in samples/nt with the original model clamp."""
    check(np.all((weight >= 0) & (weight <= 1)), "invalid median weight")
    return (local ** (1 - weight) * plan["train_median"] ** weight).clip(
        *plan["model_config"]["s_local_clamp"]
    )


def intervention(data, speed, opening, rate_mix):
    """Integrate Gate toward one and Rate toward one, including the cross term."""
    for amount in (opening, rate_mix):
        check(np.all((amount >= 0) & (amount <= 1)), "invalid interpolation")
    original = (1 - opening) * data.prediction_nt + opening * data.gate_all_open_nt
    unit = (1 - opening) * data.gated_nt + opening * data.duration_nt
    return ((1 - rate_mix) * original + rate_mix * unit) * (data.s_used / speed)


def arms(stage, data, plan, args):
    """Prespecify arms. Nominal length is never used to choose a correction."""
    weights = policies(data, plan, args.ramp_ms)
    if stage == "p0":
        for weight in GRID:
            yield f"median_{round(weight * 100):03d}", weight, 0.0, 0.0
    elif stage == "p1":
        for key, weight in weights.items():
            yield key, weight, 0.0, 0.0
    else:
        check(stage == "p5", "unknown counterfactual")
        for key in ("local", "duration", "duration_dispersion", "duration_variable"):
            for gate in (0, 1):
                for rate in (0, 1):
                    yield (
                        f"{key}_g{gate}_r{rate}",
                        weights[key],
                        weights["duration"] * (gate * args.gate_mix),
                        weights["duration"] * (rate * args.rate_mix),
                    )


def strata(data):
    """Keep all denominators and expose the short-length and speed trade-offs."""
    yield "all", "all", data
    for name in (NT, "quality_tier", "speed_reliability", "label_status"):
        for value, part in data.groupby(name, dropna=False):
            yield name, str(value), part
    for (nt, reliability), part in data.groupby([NT, "speed_reliability"]):
        yield "length_speed", f"{nt}_{reliability}", part
    for value, mask in [
        ("positive", data[NT] > 0),
        ("20-100", data[NT].between(20, 100)),
    ]:
        if mask.any():
            yield "range", value, data[mask]


def score(data, out, stage, plan, args):
    """Assess paired changes against nominal weak references. Status is frozen."""
    values = {}
    for key, weight, gate, rate in arms(stage, data, plan, args):
        speed = denominator(data.s_local, weight, plan)
        values[key] = intervention(data, speed, gate, rate)
    predicted = pd.DataFrame(values, index=data.index)
    check(
        np.isfinite(predicted).all().all()
        and (predicted >= 0).all().all()
        and np.allclose(predicted.iloc[:, 0], data.prediction_nt),
        "invalid intervention baseline",
    )
    meta = data[
        META
        + [
            "prediction_nt",
            "duration_ms",
            "s_local",
            "speed_log_sd",
            "reliability_weight",
        ]
    ]
    save_table(
        meta.join(predicted.add_prefix("nt_")).reset_index(), out / f"{stage}_reads.tsv"
    )
    results = []
    for group, value, part in strata(data):
        diff = predicted.loc[part.index].sub(part[NT], axis=0)
        ae = diff.abs()
        good = ae <= BAND
        base = (part.prediction_nt - part[NT]).abs()
        originally = (base <= BAND).to_numpy()[:, None]
        stats = pd.DataFrame(
            dict(
                group=group,
                value=value,
                n=len(part),
                status_zero=part.shared_status.eq("zero_nt").sum(),
                failure=part.shared_status.eq("failure").sum(),
                bias_nt=diff.mean(),
                abs_error_nt=ae.mean(),
                median_ae_nt=ae.median(),
                p95_ae_nt=ae.quantile(0.95),
                within1=(ae <= 1).mean(),
                within5=(ae <= 5).mean(),
                within10=good.mean(),
                gained10=(good & ~originally).sum(),
                lost10=(~good & originally).sum(),
                ae_gain_nt=base.mean() - ae.mean(),
                under10=(diff < -BAND).sum(),
                over10=(diff > BAND).sum(),
            )
        )
        results.append(stats.rename_axis("arm").reset_index())
    summary = pd.concat(results, ignore_index=True)
    save_table(summary, out / f"{stage}_summary.tsv")
    # Display both length ranges alongside the overall result, never select a winner.
    view = summary[summary.value.isin(["all", "20-100", "150"])].pivot(
        index="arm", columns="value", values=["within10", "abs_error_nt"]
    )
    print(stage, view.round(4).to_string())


def capacity(data, out):
    """Partition underestimates by attainable upper bounds at fixed local speed."""
    columns = META + [
        "s_used",
        "valid_frames",
        "duration_ms",
        "alpha",
        "rate_max",
        "duration_nt",
        "gate_mean",
        "gated_nt",
        "effective_rate",
        "all_open_rate",
        "rate_correction_nt",
        "prediction_nt",
        "gate_all_open_nt",
        "gate_cap_nt",
        "cap_nt",
    ]
    df = data[columns].copy()
    lower, upper = df[NT] - BAND, df[NT] + BAND
    df["under10"] = df.prediction_nt < lower
    df["required_rate"] = lower.clip(lower=0) / df.duration_nt
    df["native_gate_unreachable"] = df.gate_cap_nt < lower
    df["joint_unreachable"] = df.cap_nt < lower
    df["case"] = np.select(
        [
            ~df.under10,
            df.joint_unreachable,
            df.gate_all_open_nt < lower,
            df.gate_all_open_nt <= upper,
        ],
        ["not_under", "below_even_at_cap", "below_at_current_rate", "in_band_if_open"],
        default="overshoot_if_open",
    )
    save_table(df.reset_index(), out / "p2_reads.tsv")
    rows = []
    for key, value, part in strata(df):
        counts = part.case.value_counts()
        stats = {
            name: int(counts.get(name, 0))
            for name in (
                "below_even_at_cap",
                "below_at_current_rate",
                "in_band_if_open",
                "overshoot_if_open",
            )
        }
        check(sum(stats.values()) == part.under10.sum(), "capacity partition mismatch")
        rows.append(
            dict(
                group=key,
                value=value,
                n=len(part),
                under10=part.under10.sum(),
                **stats,
                native_gate_unreachable=part.native_gate_unreachable.sum(),
                median_rate=part.effective_rate.median(),
                median_cap_nt=part.cap_nt.median(),
            )
        )
    summary = pd.DataFrame(rows)
    save_table(summary, out / "p2_summary.tsv")
    print(
        "p2", summary[summary.group.isin(["all", NT])].round(4).to_string(index=False)
    )

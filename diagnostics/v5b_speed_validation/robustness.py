"""Stress tests using only saved candidate lengths and original timing estimates."""

import numpy as np
import pandas as pd
from cohort import CLASSES, NT, check
from measures import save_table
from speed_grid import METHODS, metrics, multiplier, predict, weights


def anchors(frame, rows, panel, plan, stage):
    """Verify paired original predictions, coordinates, duration and status."""
    check(
        set(frame.read_id) == set(panel)
        and frame.stage.eq(stage).all()
        and frame.reason.fillna("").eq("").all(),
        "unsupported or missing panel read",
    )
    src = rows.loc[frame.read_id].reset_index(drop=True)
    hz = plan["settings"]["calibration"]["sample_rate_hz"]
    samples = np.rint(src.duration_ms * hz / 1000).astype(int)
    if stage == "p2":
        samples = samples - frame.shift_samples
        check(
            np.array_equal(frame.shift_samples, np.rint(frame.shift_ms * hz / 1000)),
            "bad shift",
        )
    else:
        samples = samples + frame.prefix_samples.where(frame.kind.eq("history_full"), 0)
    check(
        np.array_equal(src[NT], frame[NT])
        and np.array_equal(src.shared_status, frame.original_status)
        and frame.shared_status.isin(CLASSES).all()
        and np.array_equal(samples, frame.valid_samples)
        and (samples > 0).all()
        and np.allclose(src.prediction_nt, frame.original_nt, rtol=0, atol=0.01)
        and np.allclose(
            frame.prediction_nt - frame.original_nt, frame.delta_nt, rtol=0, atol=0.0001
        ),
        "unmatched perturbation, prediction or status",
    )


def load_stress(speed, transfer, rows, panel, plan, prior):
    """Accept complete shift and context pairs and the saved ten long-platform cases."""
    shifts = pd.read_csv(
        speed, sep="\t", float_precision="round_trip", dtype={"read_id": str}
    )
    context = pd.read_csv(
        transfer, sep="\t", float_precision="round_trip", dtype={"read_id": str}
    )
    anchors(shifts, rows, panel, plan, "p2")
    anchors(context, rows, panel, plan, "p5")
    check(
        set(shifts.shift_ms) == set(prior["shift_ms"])
        and set(context.width_samples) == set(prior["widths_samples"])
        and set(context.kind)
        == {"padding", "zero_crop", "history_crop", "history_full"},
        "changed perturbation grid",
    )
    shifts["condition"] = "shift_ms_" + shifts.shift_ms.astype(str)
    context["condition"] = (
        context.kind
        + "_"
        + context.width_samples.astype(str)
        + "_"
        + context.prefix_samples.astype(str)
    )
    cols = [
        "read_id",
        NT,
        "condition",
        "original_nt",
        "prediction_nt",
        "valid_samples",
        "original_status",
        "shared_status",
    ]
    obs = pd.concat([part[cols] for part in (shifts, context)], ignore_index=True)
    check(
        not obs.duplicated(["condition", "read_id"]).any()
        and obs.groupby("condition").size().eq(len(panel)).all(),
        "incomplete or duplicate contrasts",
    )
    return obs


def stress(rows, obs, extreme, plan, params, out):
    """Evaluate the native extreme reads and compare moving vs locked time weights."""
    pred = predict(rows.loc[extreme.index], plan, params, ("local", *METHODS))
    report = extreme.join(pred.add_prefix("nt_"))
    for arm in ("local", *METHODS):
        report["ae_" + arm] = (pred[arm] - extreme[NT]).abs()
    save_table(report.reset_index(), out / "p5_extremes.tsv")
    save_table(
        pd.DataFrame(
            [
                dict(arm=arm, **metrics(extreme[NT], pred.local, pred[arm]))
                for arm in pred
            ]
        ),
        out / "p5_extreme_summary.tsv",
    )
    src = rows.loc[obs.read_id].reset_index(drop=True)
    duration = (
        obs.valid_samples * 1000 / plan["settings"]["calibration"]["sample_rate_hz"]
    )
    old = weights(src.duration_ms, src.speed_log_sd, params)
    new = weights(duration, src.speed_log_sd, params)
    details = []
    for arm in ("local", *METHODS):
        orig = multiplier(src.s_local, old[arm], plan)
        updated = multiplier(src.s_local, new[arm], plan)
        baseline = obs.original_nt * orig
        locked = obs.prediction_nt * orig - baseline
        changed = obs.prediction_nt * updated - baseline
        initial = obs.prediction_nt - obs.original_nt
        details.append(
            obs.assign(
                arm=arm,
                extreme=obs.read_id.isin(extreme.index),
                baseline_nt=baseline,
                adjusted_nt=obs.prediction_nt * updated,
                delta_nt=changed,
                abs_delta_nt=changed.abs(),
                locked_delta_nt=locked,
                abs_locked_delta_nt=locked.abs(),
                weight_shift_nt=changed - locked,
                abs_shift_gain_nt=initial.abs() - changed.abs(),
                worsened_gt5=(changed.abs() > initial.abs() + 5).astype(int),
                gt10=(changed.abs() > 10).astype(int),
                status_changed=obs.shared_status.ne(obs.original_status).astype(int),
            )
        )
    result = pd.concat(details, ignore_index=True)
    check(np.isfinite(result.delta_nt).all(), "invalid stress predictions")
    save_table(result, out / "p5_reads.tsv")
    parts = []
    for label, frame in [
        ("all", result),
        ("extremes", result[result.extreme]),
        *result.groupby(NT),
    ]:
        if frame.empty:
            continue
        agg = frame.groupby(["condition", "arm"]).agg(
            n=("read_id", "size"),
            mean_delta_nt=("delta_nt", "mean"),
            abs_delta_nt=("abs_delta_nt", "mean"),
            abs_locked_delta_nt=("abs_locked_delta_nt", "mean"),
            abs_shift_gain_nt=("abs_shift_gain_nt", "mean"),
            worsened_gt5=("worsened_gt5", "sum"),
            gt10=("gt10", "sum"),
            status_changed=("status_changed", "sum"),
            p95_abs_delta_nt=("abs_delta_nt", lambda values: values.quantile(0.95)),
        )
        parts.append(agg.reset_index().assign(group=label))
    save_table(pd.concat(parts, ignore_index=True), out / "p5_summary.tsv")
    print(
        "P5 panel",
        obs.read_id.nunique(),
        "extremes",
        len(extreme),
        "conditions",
        obs.condition.nunique(),
    )

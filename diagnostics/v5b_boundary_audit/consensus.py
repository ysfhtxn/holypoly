"""Archived multi-boundary consistency, fixed Max and paired median comparisons."""

import numpy as np
import pandas as pd
from cohort import CLASSES, NT, check
from measures import save_table
from speed_grid import metrics, multiplier, weights

STEPS = (5, 10, 20, 40, 80)
METHODS = ("local", "max")


def validate_panel(obs, rows, plan, params):
    """Anchor both archived speed methods to the same read and exact shifts."""
    df = obs.loc[
        obs.condition.str.startswith("shift_ms_") & obs.arm.isin(METHODS)
    ].copy()
    df["shift_ms"] = df.condition.str.removeprefix("shift_ms_").astype(int)
    expected = {sign * k for k in STEPS for sign in (-1, 1)}
    check(
        df.read_id.isin(rows.index).all()
        and set(df.shift_ms) == expected
        and set(df.arm) == set(METHODS)
        and df.shared_status.isin(CLASSES).all()
        and not df.duplicated(["read_id", "arm", "shift_ms"]).any()
        and df.groupby("read_id").size().eq(len(expected) * 2).all(),
        "incomplete boundary panel",
    )
    for arm, part in df.groupby("arm"):
        src = rows.loc[part.read_id].reset_index(drop=True)
        z = part.reset_index(drop=True)
        ms = z.valid_samples * 1000 / plan["settings"]["calibration"]["sample_rate_hz"]
        factor = multiplier(
            src.s_local, weights(ms, src.speed_log_sd, params)[arm], plan
        )
        check(
            np.array_equal(z[NT], src[NT])
            and np.array_equal(z.original_status, src.shared_status)
            and np.allclose(ms, src.duration_ms - z.shift_ms, atol=1e-6, rtol=0)
            and np.allclose(z.original_nt, src.prediction_nt, atol=0.01, rtol=0)
            and np.allclose(z.baseline_nt, src["nt_" + arm], atol=0.01, rtol=0)
            and np.allclose(
                z.adjusted_nt, z.prediction_nt * factor, atol=0.0001, rtol=0
            ),
            "boundary identities or speed correction drift",
        )
    return df


def pools(df):
    """Report the actual length strata present on the panel."""
    yield "all", df
    yield from df.groupby(NT)


def matrix(obs, panel, arm):
    """Columns are signed boundary offsets in ms, zero is the untouched read."""
    data = obs[obs.arm.eq(arm)]
    values = data.pivot(index="read_id", columns="shift_ms", values="adjusted_nt").loc[
        panel.index
    ]
    values[0] = panel["nt_" + arm]
    check(np.isfinite(values).all().all(), "invalid shifted prediction")
    return values.sort_index(axis=1)


def consistency(obs, panel, out):
    """Measure agreement without filtering or silently discarding status changes."""
    lengths = matrix(obs, panel, "local")
    part = obs[obs.arm.eq("local")]
    calls = part.pivot(index="read_id", columns="shift_ms", values="shared_status").loc[
        panel.index
    ]
    calls[0] = panel.shared_status
    details = []
    for radius in STEPS:
        cols = [i for i in lengths if abs(i) <= radius]
        vals = lengths[cols]
        center = vals.median(axis=1)
        df = panel[[NT, "label_source", "shared_status"]].copy()
        df["radius_ms"] = radius
        df["n_boundaries"] = len(cols)
        df["median_nt"] = center
        df["mad_nt"] = vals.sub(center, axis=0).abs().median(axis=1)
        df["range_nt"] = vals.max(axis=1) - vals.min(axis=1)
        df["status_disagreement"] = calls[cols].nunique(axis=1) > 1
        df["any_failure"] = calls[cols].eq("failure").any(axis=1)
        df["original_ae_nt"] = (lengths[0] - panel[NT]).abs()
        df["median_ae_nt"] = (center - panel[NT]).abs()
        df["outside10"] = df.original_ae_nt > 10
        details.append(df)
    data = pd.concat(details).reset_index()
    save_table(data, out / "p4_reads.tsv")
    reports = []
    for nt, group in pools(data):
        for radius, block in group.groupby("radius_ms"):
            corr = (
                block.mad_nt.rank().corr(block.original_ae_nt.rank())
                if (block.mad_nt.nunique() > 1 and block.original_ae_nt.nunique() > 1)
                else np.nan
            )
            for level, mask in [
                ("all", block.mad_nt >= 0),
                ("mad_le_5", block.mad_nt <= 5),
                ("mad_gt_5", block.mad_nt > 5),
            ]:
                z = block[mask]
                reports.append(
                    dict(
                        group=nt,
                        radius_ms=radius,
                        level=level,
                        n=len(z),
                        median_mad_nt=z.mad_nt.median(),
                        mean_range_nt=z.range_nt.mean(),
                        original_abs_error_nt=z.original_ae_nt.mean(),
                        median_abs_error_nt=z.median_ae_nt.mean(),
                        outside10=z.outside10.mean(),
                        status_disagreement=z.status_disagreement.mean(),
                        any_failure=z.any_failure.sum(),
                        spearman_mad_ae=corr if level == "all" else np.nan,
                    )
                )
    save_table(pd.DataFrame(reports), out / "p4_summary.tsv")


def ensemble(obs, panel, out):
    """Apply each speed rule before aggregation. Always retain native status."""
    records = []
    summaries = []
    shifts = []
    for arm in METHODS:
        values = matrix(obs, panel, arm)
        strategies = {"native": values[0]}
        for radius in (5, 10, 20):
            strategies[f"median_{radius}ms"] = values.loc[
                :, abs(values.columns) <= radius
            ].median(axis=1)
        for strategy, pred in strategies.items():
            df = panel[
                [NT, "label_source", "shared_status", "nt_local", "nt_max"]
            ].copy()
            df = df.assign(
                arm=arm,
                strategy=strategy,
                estimate_nt=pred,
                abs_error_nt=(pred - panel[NT]).abs(),
                change_nt=pred - values[0],
            )
            records.append(df.reset_index())
            for nt, z in pools(df):
                summaries.append(
                    dict(
                        group=nt,
                        arm=arm,
                        strategy=strategy,
                        ae_gain_same_speed_nt=(
                            (z["nt_" + arm] - z[NT]).abs() - z.abs_error_nt
                        ).mean(),
                        status_zero=z.shared_status.eq("zero_nt").sum(),
                        status_failure=z.shared_status.eq("failure").sum(),
                        **metrics(z[NT], z.nt_local, z.estimate_nt),
                    )
                )
        # Compare identical three-start windows around a moved vs original center.
        for step in (5, 10, 20, 40):
            native = values[[-step, 0, step]].median(axis=1)
            for center in (-step, step):
                moved = values[[center - step, center, center + step]].median(axis=1)
                base = (values[center] - values[0]).abs()
                for nt, z in pools(panel):
                    ids = z.index
                    diff = (moved[ids] - native[ids]).abs()
                    shifts.append(
                        dict(
                            group=nt,
                            arm=arm,
                            center_ms=center,
                            n=len(z),
                            single_abs_delta_nt=base[ids].mean(),
                            median_abs_delta_nt=diff.mean(),
                            single_gt10=(base[ids] > 10).sum(),
                            median_gt10=(diff > 10).sum(),
                            moved_single_ae_nt=(values.loc[ids, center] - z[NT])
                            .abs()
                            .mean(),
                            moved_median_ae_nt=(moved[ids] - z[NT]).abs().mean(),
                        )
                    )
    result = pd.DataFrame(summaries)
    save_table(pd.concat(records), out / "p5_reads.tsv")
    save_table(result, out / "p5_summary.tsv")
    save_table(pd.DataFrame(shifts), out / "p5_stability.tsv")
    print(
        "P5",
        result[result.group == "all"][
            [
                "arm",
                "strategy",
                "n",
                "within10",
                "abs_error_nt",
                "ae_gain_same_speed_nt",
            ]
        ]
        .round(4)
        .to_string(index=False),
    )

"""Duration-response ceiling fits and end alignment for archived edited signals."""

import numpy as np
import pandas as pd
from cohort import NT, check
from duration_tables import MODELS
from measures import save_table
from transition_replay import TARGETS
from window_metrics import ID


def fit_windows(grid):
    """Fit clipped template mass on alternate doses, score the interleaved doses."""
    candidates = np.arange(1, max(TARGETS) + 1)
    reports, fits = [], []
    for model, group in grid.groupby("model"):
        df = group.sort_values([ID, "target"]).copy()
        n = df[ID].nunique()
        check(
            not df.duplicated([ID, "target"]).any()
            and set(df.target) == set(TARGETS)
            and len(df) == n * len(TARGETS)
            and (df.target - df.valid_frames).isin([0, 1]).all()
            and df.gate_mean.between(0, 1).all(),
            "incomplete duration sweep",
        )
        # C5's odd-frame template contributes one unit per two frames.
        period = 1 if model == "c2" else 2
        x = period * (df.valid_frames.to_numpy() // period)
        y = df.gate_mean.to_numpy() * df.valid_frames.to_numpy() * period
        train = df.target.isin(TARGETS[::2]).to_numpy()
        per_frame = df.template_nt.to_numpy() / x
        check(
            np.allclose(y * per_frame, df.prediction_nt, rtol=0, atol=0.01),
            "inconsistent stage V Gate mass",
        )
        # Grid search in physical frames, with no free gain or intercept.
        costs = (np.minimum(x[train, None], candidates) - y[train, None]) ** 2
        costs = costs.reshape(n, -1, len(candidates)).mean(1)
        widths = candidates[costs.argmin(1)]
        common = int(candidates[costs.mean(0).argmin()])
        individual = np.repeat(widths, len(TARGETS))
        df["fit_target"] = train
        df["effective_frames"] = y
        df["template_frames"] = x
        df["common_width_frames"] = common
        df["read_width_frames"] = individual
        df["common_nt"] = np.minimum(x, common) * per_frame
        df["read_fit_nt"] = np.minimum(x, individual) * per_frame
        fits.append(df)
        valid = df.loc[~train]
        reports.append(
            dict(
                model=model,
                n=n,
                fit_doses=sum(train) // n,
                held_doses=sum(~train) // n,
                common_width_frames=common,
                width_p10=np.quantile(widths, 0.1),
                width_median=np.median(widths),
                width_p90=np.quantile(widths, 0.9),
                no_clipping_reads=(widths >= x.reshape(n, -1).max(1)).sum(),
                **{
                    f"{label}_held_abs_nt": (valid[column] - valid.prediction_nt)
                    .abs()
                    .mean()
                    for label, column in [
                        ("template", "template_nt"),
                        ("common", "common_nt"),
                        ("per_read", "read_fit_nt"),
                    ]
                },
            )
        )
    return pd.concat(fits, ignore_index=True), pd.DataFrame(reports)


def alignment(frames, sweep):
    """Validate the missing insertion explicitly. Compare only recorded frames."""
    keys = ["model", ID]
    expected = sweep[sweep.target.eq(400)].set_index(keys).sort_index()
    long = sweep[sweep.target.eq(500)].set_index(keys).sort_index()
    groups = frames.groupby(keys)
    counts = groups.size()
    check(
        counts.equals(expected.valid_frames)
        and long.valid_frames.eq(counts + 100).all()
        and groups[NT].first().equals(expected[NT])
        and groups.cut_frame.nunique().eq(1).all()
        and not frames.duplicated([*keys, "frame"]).any()
        and groups.frame.min().eq(0).all()
        and groups.frame.max().eq(counts - 1).all()
        and frames.long_frame.eq(
            frames.frame + 100 * (frames.frame >= frames.cut_frame)
        ).all()
        and frames.from_long_end.eq(
            groups.frame.transform("size") + 99 - frames.long_frame
        ).all()
        and frames.phase.eq(frames.frame % 2).all()
        and np.allclose(
            groups.short_gate.mean(), expected.gate_mean, rtol=0, atol=1e-5
        ),
        "unaligned 400/500 retained frames",
    )
    df = frames.assign(
        loss_nt=(-frames.delta_nt).clip(lower=0),
        distance_bin=frames.from_long_end // 20 * 20,
    )
    per_read = df.groupby(keys).agg(
        n_frames=("frame", "size"),
        start_gap=("abs_start_gap", "mean"),
        end_gap=("abs_end_gap", "mean"),
        retained_loss_nt=("loss_nt", "sum"),
        net_delta_nt=("delta_nt", "sum"),
    )
    per_read["end_better"] = per_read.end_gap < per_read.start_gap
    per_read["end_advantage"] = per_read.start_gap - per_read.end_gap
    for t in (150, 200):
        part = df.loss_nt.where(df.frame.lt(t), 0).groupby([df.model, df[ID]]).sum()
        per_read[f"loss_first_{t}_nt"] = part
    summary = per_read.groupby("model").agg(
        end_better_n=("end_better", "sum"),
        mean_end_advantage=("end_advantage", "mean"),
        mean_start_gap=("start_gap", "mean"),
        mean_end_gap=("end_gap", "mean"),
        mean_retained_loss_nt=("retained_loss_nt", "mean"),
    )
    total = per_read.groupby("model").sum()
    for t in (150, 200):
        summary[f"loss_first_{t}_share"] = total[
            f"loss_first_{t}_nt"
        ] / total.retained_loss_nt.replace(0, np.nan)
    by_bin = df.groupby(["model", "distance_bin", "phase"], as_index=False).agg(
        reads=(ID, "nunique"),
        frames=("frame", "size"),
        short_gate=("short_gate", "mean"),
        long_gate=("long_gate", "mean"),
        mean_drop=("gate_drop", "mean"),
        loss_nt=("loss_nt", "sum"),
    )
    return per_read.reset_index(), by_bin, summary.reset_index()


def analyze(job):
    """P4. Fit descriptive windows and measure start vs end alignment by read."""
    check(
        set(job.grid.model) == set(job.frames.model) == set(MODELS)
        and job.grid.groupby("model")[ID].nunique().eq(job.grid[ID].nunique()).all(),
        "missing duration endpoint",
    )
    sweep, fits = fit_windows(job.grid)
    rows, bins, summary = alignment(job.frames, sweep)
    save_table(sweep, job.out / "p4_sweep.tsv")
    save_table(rows, job.out / "p4_reads.tsv")
    save_table(bins, job.out / "p4_by_end.tsv")
    save_table(
        fits.merge(summary, on="model", validate="one_to_one"),
        job.out / "p4_summary.tsv",
    )

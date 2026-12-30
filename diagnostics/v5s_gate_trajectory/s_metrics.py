"""V5-S. Predeclared trajectories and same-read, same-step structure contrasts."""

import numpy as np
import pandas as pd
from audit import intact
from cohort import NT, check
from d_metrics import describe
from measures import save_table
from r_metrics import arms as r_arms
from r_metrics import mechanism, regression
from tracking import STEPS

BASES = ("d10", "d4")
PAIRS = {
    "p0": [("d10", "d10")],
    "p1": [("d10_pair", "d10")],
    "p2": [("d4_pair", "d4")],
    "p3": [(b + "_pair_nearest", b + "_pair") for b in BASES],
}
PREFIX = 512


def design(stages, smoke, steps):
    """Restore R endpoints, initializing the new Pair + Nearest arms at step zero."""
    old = r_arms(("p1",))
    specs = {tag: old[tag] for b in BASES for tag in (b, b + "_pair")}
    for b in BASES:
        specs[b + "_pair_nearest"] = dict(
            old[b + "_pair"], mode="local_nearest", rate_beta=0.10
        )
    selected = {
        tag for stage in stages for pair in PAIRS.get(stage, []) for tag in pair
    }
    if "p4" in stages or "p5" in stages:
        selected.update(specs)
    arms = {tag: spec for tag, spec in specs.items() if tag in selected}
    windows = {}
    for tag in arms:
        start = PREFIX if tag in old else 0
        end = start + 2 if smoke else steps
        windows[tag] = dict(
            start=start,
            end=end,
            observations=[start, end]
            if smoke
            else [step for step in STEPS if PREFIX <= step <= end],
        )
    return arms, windows


def select_panel(frame, batch, smoke):
    """Retain every 150 nt read and two spread-out native batches per other length."""
    if smoke:
        return frame
    ids = frame.index[frame[NT].eq(150)]
    for _, part in frame.loc[frame[NT].ne(150)].groupby(NT):
        ids = ids.union(part.index[[len(part) // 3, 2 * len(part) // 3]], sort=False)
    return intact(frame, ids, batch)


def audit_pair(rows, ref):
    """Separate Gate, global alpha and local Rate changes on paired valid grids."""
    check(
        rows.index.equals(ref.index)
        and rows[NT].equals(ref[NT])
        and rows.valid_frames.equals(ref.valid_frames)
        and rows.early_status.equals(ref.early_status),
        "different read grids or calls",
    )
    out = regression(rows, ref)
    return out.assign(
        reference_step=ref.step.iloc[0],
        opened_flips=rows.frequent_flips & ~ref.frequent_flips,
        stopped_flips=~rows.frequent_flips & ref.frequent_flips,
        max_open_nt=rows.duration_equiv_nt * rows.alpha * (1 + rows.rate_beta),
    )


def summarize(rows, ref, stage, scope, smoke):
    """Report tolerance, background and paired changes on the appropriate cohort."""
    data = audit_pair(rows, ref)
    scores = describe(rows, ref).merge(
        mechanism(data), on="group", validate="many_to_one"
    )
    scores = scores.assign(
        stage=stage,
        scope=scope,
        smoke=smoke,
        model=rows.model.iloc[0],
        step=rows.step.iloc[0],
        reference=ref.model.iloc[0],
        reference_step=ref.step.iloc[0],
        cap_nt=rows.cap_nt.iloc[0],
        hits10=np.rint(scores.n * scores.within10).astype(int),
        net10=scores.gained10 - scores.lost10,
    )
    return data, scores


def first_flips(history):
    """Find the first observed frequent flip without interpolating."""
    long = history[history[NT].eq(150)]
    keys = ["model", "read_id"]
    totals = long.groupby(keys, sort=False).agg(
        first_observation=("step", "min"),
        last_observation=("step", "max"),
        observations=("step", "size"),
        max_flip1=("flip1", "max"),
        frequent_steps=("frequent_flips", "sum"),
        focus=("focus", "first"),
    )
    first = long[long.frequent_flips].groupby(keys).step.min()
    return totals.join(first.rename("first_frequent_step")).reset_index()


def endpoint_drift(history, endpoints):
    """Measure divergence from historical D endpoints without assuming determinism."""
    records = []
    for tag, old in endpoints.items():
        rows = history[tag][2048]
        check(
            rows.index.equals(old.index) and rows[NT].equals(old[NT]),
            "unpaired historical endpoint",
        )
        for group, keep in (
            ("all", rows[NT].ge(0)),
            ("nt_150", rows[NT].eq(150)),
            ("prior_short", rows.focus),
        ):
            new, prior = rows.loc[keep], old.loc[keep]
            gap = (new.predicted_nt - prior.predicted_nt).abs()
            records.append(
                dict(
                    model=tag,
                    group=group,
                    n=len(gap),
                    max_abs_nt=gap.max(),
                    mean_abs_nt=gap.mean(),
                    above_001_nt=gap.gt(0.01).sum(),
                    status_changed=new.shared_status.ne(prior.shared_status).sum(),
                    historical_hits10=(prior.combined_nt - prior[NT])
                    .abs()
                    .le(10)
                    .sum(),
                    current_hits10=(new.combined_nt - new[NT]).abs().le(10).sum(),
                )
            )
    return pd.DataFrame(records)


def publish(job, history):
    """Keep intermediate native panels separate from full endpoint comparisons."""
    overviews = []
    if job.endpoints:
        save_table(
            endpoint_drift(history, job.endpoints), job.out / "baseline_drift.tsv"
        )
    for stage in job.stages:
        reads, summaries = [], []
        if stage == "p4":
            pairs = [(tag, tag) for tag in job.arms]
        elif stage == "p5":
            pairs = [(tag, spec["base"]) for tag, spec in job.arms.items()]
        else:
            pairs = PAIRS[stage]
        for tag, control in pairs:
            series = history[tag]
            if job.smoke and job.budgets[tag]["end"] != job.budgets[control]["end"]:
                # A two-step fresh arm cannot be compared with a 514-step resume.
                control = tag
            final = job.budgets[tag]["end"]
            if stage == "p5":
                points = [(final, "endpoint")]
            else:
                points = [(step, "panel") for step in series]
                if stage != "p4":
                    points.append((final, "endpoint"))
            for step, scope in points:
                temporal = stage in ("p0", "p4") and scope == "panel"
                reference_step = min(series) if temporal else step
                rows, ref = series[step], history[control][reference_step]
                if scope == "panel":
                    rows, ref = rows.loc[job.panel.index], ref.loc[job.panel.index]
                data, scores = summarize(rows, ref, stage, scope, job.smoke)
                if scope == "panel":
                    scores = scores[
                        scores.group.isin(
                            [
                                "nt_0",
                                "nt_20",
                                "nt_40",
                                "nt_60",
                                "nt_80",
                                "nt_100",
                                "nt_150",
                                "prior_short",
                            ]
                        )
                    ]
                reads.append(data.assign(scope=scope))
                summaries.append(scores)
        summary = pd.concat(summaries, ignore_index=True)
        frame = pd.concat(reads).reset_index()
        if stage == "p0":
            save_table(
                first_flips(frame[frame.scope.eq("panel")]), job.out / "p0_onset.tsv"
            )
        if stage == "p5":
            hard = frame[frame.focus].copy()
            hard["below_140_even_at_max"] = hard.max_open_nt.lt(140)
            save_table(hard, job.out / "p5_focus.tsv")
        save_table(frame, job.out / f"{stage}_reads.tsv")
        save_table(summary, job.out / f"{stage}_summary.tsv")
        selected = summary[
            summary.group.isin(
                ["all", "positive", "nt_0", "nt_100", "nt_150", "prior_short"]
            )
        ]
        overviews.append(selected)
        print(
            stage,
            selected.loc[
                selected.group.eq("nt_150")
                & selected["mode"].eq("early_zero")
                & selected.scope.eq("panel" if stage == "p4" else "endpoint"),
                [
                    "model",
                    "step",
                    "reference",
                    "reference_step",
                    "n",
                    "hits10",
                    "net10",
                    "nominal_mae",
                    "frequent_flips",
                    "gate_coverage",
                ],
            ]
            .round(3)
            .to_string(index=False),
        )
    save_table(pd.concat(overviews, ignore_index=True), job.out / "overview.tsv")

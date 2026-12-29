"""Out-of-file adaptive Gate calibration and post-Gate Rate interventions."""

import numpy as np
import pandas as pd
from ceiling_metrics import BAND
from cohort import FILE, NT, check
from measures import save_table
from p_metrics import CAP, GRID, calibrate, fixed, intervention, report

PHASE = ("signed_gap", "gate_coverage")
TIMING = ("log_frames", "log_speed")
INPUTS = {"phase": PHASE, "timing": TIMING, "joint": PHASE + TIMING}
NEIGHBORS = 128


def choose_local(frame, method, count):
    """Choose k from eligible neighbors, never using the held file's labels."""
    cols = list(INPUTS[method])
    check(
        count > 0
        and frame.index.is_unique
        and frame[FILE].notna().all()
        and np.isfinite(frame[cols].to_numpy()).all(),
        "invalid neighbor inputs",
    )
    grid = np.asarray(GRID)
    trials = []
    for file_id in sorted(frame[FILE].unique()):
        held = frame[FILE].eq(file_id)
        train = frame.loc[
            ~held & frame[NT].between(1, CAP) & frame.shared_status.ne("failure")
        ]
        check(
            len(train) > 0
            and train[NT].max() <= CAP
            and not train[FILE].eq(file_id).any(),
            "no eligible out-of-file calibration reads",
        )
        width = min(count, len(train))
        features = train[cols].to_numpy(float)
        center = features.mean(axis=0)
        scale = features.std(axis=0)
        scale[scale == 0] = 1
        base = (features - center) / scale
        # Per-candidate absolute deviations on the 1..100 nt reference fold only.
        err = np.abs(
            (train.predicted_nt - train[NT]).to_numpy()[:, None]
            + train.constant_gain_nt.to_numpy()[:, None] * grid
        )
        check(np.isfinite(err).all(), "nonfinite calibration matrix")
        query = frame.loc[held, cols]
        # Small blocks bound memory. Equal distances inherit V5-P validation order.
        for start in range(0, len(query), 128):
            block = query.iloc[start : start + 128]
            x = (block.to_numpy(float) - center) / scale
            distance = np.zeros((len(block), len(base)))
            for j in range(len(cols)):
                distance += (x[:, j, None] - base[None, :, j]) ** 2
            idx = np.argsort(distance, axis=1, kind="stable")[:, :width]
            errors = err[idx]
            hits = (errors <= BAND).sum(axis=1)
            mean = errors.mean(axis=1)
            # Highest hit count, then smallest nominal MAE, then smallest k.
            winner = np.argmin(
                np.where(hits == hits.max(axis=1, keepdims=True), mean, np.inf), axis=1
            )
            pick = np.arange(len(block)), winner
            trials.append(
                pd.DataFrame(
                    dict(
                        method=method,
                        held_file=file_id,
                        n_fit=len(train),
                        fit_max_nt=train[NT].max(),
                        neighbors=width,
                        fraction=grid[winner],
                        local_hits10=hits[pick],
                        local_nominal_mae=mean[pick],
                        radius=np.sqrt(
                            np.take_along_axis(distance, idx[:, -1:], axis=1)[:, 0]
                        ),
                        outside_range=(
                            (x < base.min(axis=0)) | (x > base.max(axis=0))
                        ).any(axis=1),
                    ),
                    index=block.index,
                )
            )
    choices = pd.concat(trials, verify_integrity=True).loc[frame.index]
    check(
        choices.held_file.equals(frame[FILE]) and choices.fraction.isin(GRID).all(),
        "unpaired calibration decisions",
    )
    return choices


def gate_models(job, frame):
    """Keep uniform and adaptive coefficients comparable in each standalone stage."""
    fractions, trace = calibrate(frame, frame.constant_gain_nt)
    if not job.smoke:
        check(
            np.array_equal(fractions, frame.previous_k),
            "V5-P uniform calibration drift",
        )
    save_table(trace, job.out / "uniform_calibration.tsv")
    choices = []
    methods = ["phase"] if job.stages == ("p2",) else list(INPUTS)
    models = {"d10": frame.assign(model="d10", fraction=0.0)}
    for name, k in [("uniform", fractions), ("full", 1.0)]:
        models[name] = fixed(
            frame, name, frame.gate_sum + k * frame.add_odd, job.stride, k
        )
    for method in methods:
        local = choose_local(frame, method, job.neighbors)
        choices.append(local)
        k = local.fraction
        models[method] = fixed(
            frame, method, frame.gate_sum + k * frame.add_odd, job.stride, k
        )
    trace = pd.concat(choices)
    save_table(trace.reset_index(), job.out / "local_calibration.tsv")
    distribution = trace.assign(nominal_length_nt=frame.loc[trace.index, NT].to_numpy())
    stats = distribution.groupby(["method", NT, "fraction"]).agg(
        n=("fraction", "size"),
        outside_range=("outside_range", "sum"),
        median_radius=("radius", "median"),
    )
    save_table(stats.reset_index(), job.out / "fraction_by_length.tsv")
    contrasts = [
        ("d10", "d10"),
        ("uniform", "d10"),
        ("full", "d10"),
        ("phase", "d10"),
        ("phase", "uniform"),
    ]
    if "p2" in job.stages:
        report(
            job,
            "p2",
            {k: models[k] for k in ("d10", "uniform", "full", "phase")},
            contrasts,
        )
    if "p3" in job.stages:
        report(
            job,
            "p3",
            models,
            contrasts
            + [
                ("timing", "d10"),
                ("joint", "d10"),
                ("joint", "phase"),
                ("joint", "timing"),
                ("joint", "uniform"),
            ],
        )
    return models


def rate_controls(job, frame, models):
    """Intervene only on the negative part of the read-level nearest Rate effect."""
    arms = {tag: models[tag] for tag in ("d10", "uniform", "joint")}

    def with_rate(name, gate, delta):
        """Hold the corrected Gate, status and selected coefficient fixed."""
        arms[name] = intervention(
            frame, name, gate.gate_sum, gate.predicted_nt + delta, gate.fraction
        )

    uniform = arms["uniform"]
    with_rate(
        "uniform_nearest",
        uniform,
        frame.nearest_nt
        + uniform.fraction * frame.nearest_gain_nt
        - uniform.predicted_nt,
    )
    joint = arms["joint"]
    effect = (
        frame.nearest_nt + joint.fraction * frame.nearest_gain_nt - joint.predicted_nt
    )
    negative = effect.clip(upper=0)
    frequent = frame.flip1.ge(0.5)
    with_rate("joint_nearest", joint, effect)
    with_rate("half_negative", joint, effect - 0.5 * negative)
    with_rate("no_negative", joint, effect - negative)
    with_rate("protect_flips", joint, effect - negative.where(frequent, 0.0))
    comparisons = [(tag, "d10") for tag in arms]
    comparisons.extend(
        (tag, "joint")
        for tag in ("joint_nearest", "half_negative", "no_negative", "protect_flips")
    )
    comparisons.extend(
        (tag, "joint_nearest")
        for tag in ("half_negative", "no_negative", "protect_flips")
    )
    comparisons.append(("joint_nearest", "uniform_nearest"))
    report(job, "p4", arms, comparisons)
    details = frame[
        [
            NT,
            FILE,
            "quality_tier",
            "speed_reliability",
            "frame_bin_start",
            "focus",
            "label_source",
            "status",
            "failure_reason",
        ]
    ].assign(frequent_flips=frequent, rate_delta_nt=effect, negative=effect.lt(0))
    baseline = (joint.combined_nt - frame[NT]).abs().le(BAND)
    parts = []
    for tag in ("joint_nearest", "half_negative", "no_negative", "protect_flips"):
        rows = arms[tag]
        error = rows.combined_nt - frame[NT]
        ok = error.abs().le(BAND)
        parts.append(
            details.assign(
                model=tag,
                applied_nt=rows.predicted_nt - joint.predicted_nt,
                hit=ok,
                gained=ok & ~baseline,
                lost=baseline & ~ok,
                lost_low=baseline & error.lt(-BAND),
                lost_high=baseline & error.gt(BAND),
                failure=rows.status.eq("failure"),
            )
        )
    changes = pd.concat(parts)
    save_table(changes.reset_index(), job.out / "p4_changes.tsv")
    for key in ("frequent_flips", "frame_bin_start", "speed_reliability"):
        stats = changes.groupby(["model", NT, key, "negative"], dropna=False).agg(
            n=("hit", "size"),
            failures=("failure", "sum"),
            hits10=("hit", "sum"),
            gained10=("gained", "sum"),
            lost10=("lost", "sum"),
            lost_low=("lost_low", "sum"),
            lost_high=("lost_high", "sum"),
            mean_applied_nt=("applied_nt", "mean"),
        )
        save_table(stats.reset_index(), job.out / f"p4_by_{key}.tsv")

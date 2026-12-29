"""Duration-matched validation contrasts using only archived weak labels."""

import numpy as np
import pandas as pd
from cohort import FILE, NT, check
from g_metrics import GRID, ID

LENGTHS = (100, 150)
FRAME = "valid_frames"
RISK = (
    "s_original",
    "s_used",
    "speed_log_sd",
    "reliability_weight",
    "s_nearest2",
    "s_head_median",
    "s_whole_read",
    "head_fallback",
    "move_anomaly",
    "move_anomaly_fraction",
    "internal_interruption",
    "platform_stability",
    "platform_coverage",
    "platform_gap_ms",
    "unstable_ms",
    "uncertain_boundary",
)


def match(rows, seed):
    """Pair within file and frame count, preferring equal raw lengths, without reuse."""
    data = rows.loc[
        rows[NT].isin(LENGTHS),
        [
            NT,
            FILE,
            FRAME,
            "chunk_start_sample",
            "chunk_end_sample",
            "sample_rate_hz",
            "quality_tier",
            "speed_reliability",
            "failure",
            "failure_reason",
        ],
    ].copy()
    data["samples"] = data.chunk_end_sample - data.chunk_start_sample
    check(
        data.index.is_unique
        and data[FILE].notna().all()
        and data.sample_rate_hz.gt(0).all()
        and data.samples.gt(0).all()
        and data[FRAME].eq((data.samples + GRID - 1) // GRID).all(),
        "invalid candidate sample grid",
    )
    rng = np.random.default_rng(seed)
    links = []
    for (name, hz, n), group in data.groupby([FILE, "sample_rate_hz", FRAME]):
        left, right = (group[group[NT].eq(nt)] for nt in LENGTHS)
        if left.empty or right.empty:
            continue
        # [100 nt read, 150 nt read] signed raw sample difference.
        gap = right.samples.to_numpy()[None, :] - left.samples.to_numpy()[:, None]
        order = np.lexsort((rng.random(gap.size), np.abs(gap).ravel()))
        used_left, used_right = set(), set()
        for k in order:
            i, j = np.unravel_index(k, gap.shape)
            if i in used_left or j in used_right:
                continue
            links.append(
                dict(
                    pair_id=len(links),
                    pod5_file_id=name,
                    valid_frames=n,
                    id100=left.index[i],
                    id150=right.index[j],
                    sample_rate_hz=hz,
                    gap_samples=gap[i, j],
                    gap_ms=1000 * gap[i, j] / hz,
                    exact_raw=gap[i, j] == 0,
                    failed_pair=left.failure.iat[i] or right.failure.iat[j],
                )
            )
            used_left.add(i)
            used_right.add(j)
            if len(used_left) == min(len(left), len(right)):
                break
    check(links, "no matched pairs at identical file and frame count")
    pairs = pd.DataFrame(links)
    members = pd.concat(
        [pairs.set_index(key)[["pair_id", "exact_raw"]] for key in ("id100", "id150")],
        verify_integrity=True,
    )
    members.index.name = ID
    data = data.join(members, validate="one_to_one")
    data["matched"] = data.pair_id.notna()
    data["equal_samples"] = data.exact_raw.eq(True)
    data["selection_reason"] = np.where(data.matched, "paired", "no_unused_counterpart")
    check(
        data.matched.sum() == 2 * len(pairs) and pairs.gap_samples.abs().lt(GRID).all(),
        "invalid duration pairing",
    )
    return data, pairs


def coverage(data, pairs):
    """Report denominators for both lengths, including unpaired reads and failures."""

    def counts(keys):
        """Describe the matched subset among candidate windows."""
        return (
            data.groupby(keys)
            .agg(
                n=("matched", "size"),
                matched=("matched", "sum"),
                exact_raw=("equal_samples", "sum"),
                failure=("failure", "sum"),
            )
            .reset_index()
        )

    return dict(
        p0_reads=data.reset_index(),
        p0_pairs=pairs,
        p0_summary=counts([NT]),
        p0_by_file=counts([FILE, NT]),
        p0_by_quality=counts(["quality_tier", NT]),
    )


def sides(frame, pairs):
    """Return aligned 100 nt and 150 nt rows in pair order."""
    return tuple(
        frame.loc[pairs[key]].set_axis(pairs.index) for key in ("id100", "id150")
    )


def strata(frame):
    """Return all pairs and the nested zero-sample-gap subset."""
    return pd.concat(
        [
            frame.assign(cohort="same_frame"),
            frame[frame.exact_raw].assign(cohort="same_samples"),
        ],
        ignore_index=True,
    )


def contrasts(pairs, frame, fields, model):
    """Keep both endpoints and signed 150 minus 100 differences for each measure."""
    a, b = sides(frame, pairs)
    result = []
    for metric in fields:
        x, y = a[metric].astype(float), b[metric].astype(float)
        valid = np.isfinite(x) & np.isfinite(y) & ~pairs.failed_pair
        delta = (y - x).where(valid)
        result.append(
            pairs.assign(
                model=model,
                metric=metric,
                value100=x,
                value150=y,
                usable=valid,
                delta=delta,
                larger=delta.gt(0),
                smaller=delta.lt(0),
                tied=delta.eq(0),
                used100=x.where(valid),
                used150=y.where(valid),
            )
        )
    return pd.concat(result, ignore_index=True)


def summarize(frame, extra=()):
    """Preserve paired denominators when a diagnostic flag is unavailable."""
    keys = ["model", "metric", "cohort", *extra]
    return (
        strata(frame)
        .groupby(keys)
        .agg(
            n=("pair_id", "size"),
            used=("usable", "sum"),
            mean100=("used100", "mean"),
            mean150=("used150", "mean"),
            mean_delta=("delta", "mean"),
            median100=("used100", "median"),
            median150=("used150", "median"),
            median_delta=("delta", "median"),
            larger=("larger", "sum"),
            smaller=("smaller", "sum"),
            tied=("tied", "sum"),
        )
        .reset_index()
    )


def gate_tables(job):
    """Compare native Gate and length gaps with fixed-speed and open-Gate controls."""
    parts = []
    median = job.plan["train_median"]
    for model, frame in job.refs.items():
        rows = frame.assign(
            gate_fraction=frame.gate_sum / frame.valid_frames,
            gate_at_median_nt=frame.gate_sum * GRID * frame.alpha / median,
            open_gate_nt=frame.valid_frames * frame.alpha * frame.nt_per_unit,
        )
        fields = [
            "gate_fraction",
            "gate_sum",
            "gate_at_median_nt",
            "open_gate_nt",
            "predicted_nt",
        ]
        pairs = job.pairs.copy()
        a, b = sides(rows, pairs)
        pairs["failed_pair"] = a.failure | b.failure
        parts.append(contrasts(pairs, rows, fields, model))
    data = pd.concat(parts, ignore_index=True)
    return dict(
        p1_reads=data, p1_summary=summarize(data), p1_by_file=summarize(data, [FILE])
    )


def speed_tables(job):
    """Audit local speed, move gap proxies and interruption evidence on P0 pairs."""
    frame = job.evidence.assign(s_used=job.refs["d4"].s_used)
    data = contrasts(job.pairs, frame, RISK, "d4")
    a, b = sides(frame, job.pairs)
    data["speed_pair"] = data.pair_id.map(
        pd.Series(
            (a.speed_reliability + "/" + b.speed_reliability).to_numpy(),
            index=job.pairs.pair_id,
        )
    )
    return dict(
        p2_reads=data,
        p2_summary=summarize(data),
        p2_by_file=summarize(data, [FILE]),
        p2_by_speed=summarize(data, ["speed_pair"]),
    )

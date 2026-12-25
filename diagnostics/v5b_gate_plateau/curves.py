"""Gate duration, position relative to the candidate end, and paired current QC."""

import numpy as np
import pandas as pd
from cohort import NT, check
from matched import paired_table
from measures import save_table

TIME_EDGES = [0, 300, 350, 400, 450, 500, 600, np.inf]
SPEED_EDGES = [0, 10, 12, 14, 16, 18, np.inf]
BIN_MS = 25


def bands(values, edges):
    """Return explicit right-closed intervals for positive observations."""
    check(np.isfinite(values).all() and (values > 0).all(), "invalid duration or speed")
    labels = [f"({a},{b}]" for a, b in zip(edges[:-1], edges[1:], strict=True)]
    return pd.cut(values, edges, labels=labels).astype(str)


def frame_ms(plan):
    """Convert the verified model stride to milliseconds."""
    return (
        1000
        * plan["model_config"]["poly_stride"]
        / plan["settings"]["calibration"]["sample_rate_hz"]
    )


def summarize(df, keys, fields):
    """Mean over reads with optional missing measurements, plus the read count."""
    grouped = df.groupby(keys, observed=True, dropna=False, sort=False)
    return grouped[fields].mean().join(grouped.size().rename("n")).reset_index()


def curves(rows, plan, out):
    """Contrast observed speed strata with a constant length denominator."""
    df = rows[
        [
            NT,
            "label_source",
            "shared_status",
            "duration_ms",
            "s_local",
            "duration_band",
            "speed_band",
            "valid_frames",
            "gate_sum",
            "gate_mean",
            "effective_rate",
            "prediction_nt",
            "right_edge_unknown",
        ]
    ].copy()
    df["effective_ms"] = df.gate_sum * frame_ms(plan)
    df["unused_ms"] = (df.valid_frames - df.gate_sum) * frame_ms(plan)
    df["fixed_speed_nt"] = (
        df.prediction_nt
        * df.s_local.clip(*plan["model_config"]["s_local_clamp"])
        / np.clip(plan["train_median"], *plan["model_config"]["s_local_clamp"])
    )
    fields = [
        "duration_ms",
        "s_local",
        "gate_mean",
        "effective_ms",
        "unused_ms",
        "effective_rate",
        "prediction_nt",
        "fixed_speed_nt",
        "right_edge_unknown",
    ]

    def aggregate(data):
        """Show the support for each observed interval, including sparse strata."""
        keys = [NT, "speed_band", "duration_band"]
        return summarize(data, keys, fields).merge(
            data.groupby(keys, sort=False)
            .effective_ms.median()
            .rename("median_effective_ms")
            .reset_index(),
            on=keys,
            validate="one_to_one",
        )

    summary = pd.concat([aggregate(df.assign(speed_band="all")), aggregate(df)])
    save_table(df.reset_index(), out / "p0_reads.tsv")
    save_table(summary, out / "p0_summary.tsv")
    print(
        "P0",
        summary[(summary[NT] == 150) & summary.speed_band.eq("all")]
        .round(3)
        .to_string(index=False),
    )


def gate_position(row, gate, plan):
    """Use exact raw frame starts, including a potentially short terminal frame."""
    stride = plan["model_config"]["poly_stride"]
    ms = 1000 / plan["settings"]["calibration"]["sample_rate_hz"]
    n = row.chunk_end_sample - row.chunk_start_sample
    starts = np.arange(0, n, stride)
    check(
        len(gate) == len(starts)
        and np.isfinite(gate).all()
        and np.all((gate >= 0) & (gate <= 1)),
        "invalid Gate frames",
    )
    opened = gate >= plan["gate_cut"]
    which = np.flatnonzero(opened)
    total = gate.sum()
    onset = np.searchsorted(np.cumsum(gate), 0.05 * total) if total > 0 else None
    first = (n - starts[which[0]]) * ms if len(which) else np.nan
    last = max(0, n - starts[which[-1]] - stride) * ms if len(which) else np.nan
    info = dict(
        read_id=row.Index,
        nominal_length_nt=row.nominal_length_nt,
        duration_band=row.duration_band,
        speed_band=row.speed_band,
        duration_ms=row.duration_ms,
        s_local=row.s_local,
        label_source=row.label_source,
        shared_status=row.shared_status,
        right_edge_unknown=row.right_edge_unknown,
        effective_ms=total * frame_ms(plan),
        no_open=not len(which),
        reason="" if len(which) else "no_frame_at_cut",
        first_to_end_ms=first,
        last_to_end_ms=last,
        mass05_to_end_ms=(n - starts[onset]) * ms if onset is not None else np.nan,
        open_runs=int(opened[0]) + np.sum(~opened[:-1] & opened[1:]),
    )
    # Profile uses actual raw-sample width, unlike the full-frame length integral.
    width = round(BIN_MS / ms)
    check(width > 0 and np.isclose(width * ms, BIN_MS), "unaligned right-edge bin")
    samples = np.repeat(gate, stride)[:n][::-1]
    edges = np.arange(0, n, width)
    counts = np.minimum(width, n - edges)
    means = np.add.reduceat(samples, edges) / counts
    bins = [
        dict(
            read_id=row.Index,
            nominal_length_nt=row.nominal_length_nt,
            duration_band=row.duration_band,
            from_end_ms=j * BIN_MS,
            gate=value,
            full_bin=counts[j] == width,
        )
        for j, value in enumerate(means)
    ]
    return info, bins


def positions(records, bins, out):
    """Separate complete-bin profiles from onset metrics and unsupported reads."""
    data = pd.DataFrame(records)
    save_table(data, out / "p1_reads.tsv")
    keys = [NT, "duration_band"]
    fields = [
        "duration_ms",
        "s_local",
        "effective_ms",
        "first_to_end_ms",
        "mass05_to_end_ms",
        "last_to_end_ms",
        "open_runs",
        "no_open",
        "right_edge_unknown",
    ]
    summary = summarize(data, keys, fields)
    extra = data.groupby(keys).agg(
        open_n=("first_to_end_ms", "count"),
        median_first_to_end_ms=("first_to_end_ms", "median"),
        median_mass05_to_end_ms=("mass05_to_end_ms", "median"),
    )
    save_table(summary.join(extra, on=keys), out / "p1_summary.tsv")
    df = pd.DataFrame(bins)
    save_table(df, out / "p1_bins.tsv")
    save_table(
        summarize(df[df.full_bin], keys + ["from_end_ms"], ["gate"]),
        out / "p1_profile.tsv",
    )


def current_features(x, hz):
    """Compute temporal current features on unpadded float64 pA samples."""
    width = round(hz * 0.005)
    check(width > 0 and len(x) >= 4 * width and np.isfinite(x).all(), "short current")
    blocks = x[: len(x) // width * width].reshape(-1, width)
    means = blocks.mean(1)
    steps = np.abs(np.diff(means))
    mid = x[len(x) // 5 : 4 * len(x) // 5]
    out = dict(
        mean_pa=x.mean(),
        iqr_pa=np.ptp(np.percentile(x, [25, 75])),
        inner_iqr_pa=np.ptp(np.percentile(mid, [25, 75])),
        abs_diff_pa=np.abs(np.diff(x)).mean(),
        block_sd_pa=means.std(),
        step_p95_pa=np.quantile(steps, 0.95),
        within_sd_pa=blocks.std(1).mean(),
        end_minus_start_pa=means[-4:].mean() - means[:4].mean(),
    )
    for lag in (1, width):
        left = x[:-lag] - x[:-lag].mean()
        right = x[lag:] - x[lag:].mean()
        den = np.linalg.norm(left) * np.linalg.norm(right)
        out["corr_lag1" if lag == 1 else "corr_5ms"] = (
            left @ right / den if den > 0 else np.nan
        )
    return out


def paired_signal(group, rows, raw, plan, out):
    """Re-use the exact P0 pairs, converting archived standardized currents to pA."""
    cfg = plan["standardisation"]
    check(cfg["standardise"] and cfg["stdev"] > 0, "unexpected normalization")
    measurements = []
    for row in group.itertuples():
        i = rows.index.get_loc(row.Index)
        n = row.chunk_end_sample - row.chunk_start_sample
        x = raw[i, :n].astype(float) * cfg["stdev"] + cfg["mean"]
        measurements.append(
            current_features(x, plan["settings"]["calibration"]["sample_rate_hz"])
        )
    df = pd.DataFrame(measurements, index=group.index)
    fields = list(df.columns)
    df = group[
        [
            NT,
            "pair",
            "label_source",
            "shared_status",
            "duration_ms",
            "s_local",
            "internal_interruption",
            "right_edge_unknown",
        ]
    ].join(df)
    save_table(df.reset_index(), out / "p5_reads.tsv")
    summary = paired_table(
        df, ["duration_ms", "s_local", "internal_interruption", *fields], "p5", out
    )
    save_table(summary, out / "p5_summary.tsv")
    print("P5", summary.round(4).to_string(index=False))

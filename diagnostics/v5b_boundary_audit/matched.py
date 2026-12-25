"""Match on duration and speed only. Map Gate onto archived move evidence."""

import json

import numpy as np
import pandas as pd
from cohort import NT, check
from measures import save_table
from natural import expand


def match(rows, low, ms, speed):
    """Greedy closest-first matching without replacement, deterministic on ties."""
    group = rows.loc[(rows.duration_ms > low) & rows[NT].isin([100, 150])].copy()
    left, right = [group.loc[group[NT] == k] for k in (100, 150)]

    def distance(key, tolerance):
        """Absolute difference in units of the chosen matching caliper."""
        return np.abs(left[key].to_numpy()[:, None] - right[key].to_numpy()) / tolerance

    time = distance("duration_ms", ms)
    rate = distance("s_local", speed)
    a, b = np.nonzero((time <= 1) & (rate <= 1))
    order = np.argsort(time[a, b] ** 2 + rate[a, b] ** 2, kind="stable")
    ids = {}
    for k in order:
        x, y = left.index[a[k]], right.index[b[k]]
        if x not in ids and y not in ids:
            ids[x] = ids[y] = len(ids) // 2 + 1
    group["pair"] = pd.Series(ids, dtype="Int64").reindex(group.index)
    group["reason"] = np.where(group.pair.isna(), "no_unused_match", "")
    check(len(ids) > 0, "no matched reads for these calipers")
    return group


def paired_table(df, fields, stage, out):
    """Use complete pairs per feature. Positive differences mean 150 minus 100."""
    parts = [
        df[(df[NT] == k) & df.pair.notna()].reset_index().set_index("pair").sort_index()
        for k in (100, 150)
    ]
    a, b = parts
    check(
        a.index.is_unique and a.index.equals(b.index) and len(a) > 0, "broken matching"
    )
    joined = pd.DataFrame({"read_100": a.read_id, "read_150": b.read_id})
    results = []
    for col in fields:
        u, v = a[col].astype(float), b[col].astype(float)
        keep = u.notna() & v.notna()
        delta = v[keep] - u[keep]
        joined[col + "_100"] = u
        joined[col + "_150"] = v
        results.append(
            dict(
                feature=col,
                pairs=len(a),
                supported=len(delta),
                mean_100=u[keep].mean(),
                mean_150=v[keep].mean(),
                mean_diff=delta.mean(),
                median_diff=delta.median(),
                mean_abs_diff=delta.abs().mean(),
                fraction_150_larger=(delta > 0).mean(),
            )
        )
    save_table(joined.reset_index(), out / f"{stage}_pairs.tsv")
    return pd.DataFrame(results)


def signals(group, out):
    """Compare candidate QC, current, move and model summaries on matched reads."""
    cols = [
        "duration_ms",
        "s_local",
        "speed_log_sd",
        "signal_mad_pa",
        "platform_coverage",
        "platform_stability",
        "head_gap_ms",
        "tail_gap_ms",
        "move_anomaly",
        "move_anomaly_fraction",
        "internal_interruption",
        "uncertain_boundary",
        "right_edge_unknown",
        "gate_mean",
        "effective_rate",
        "prediction_nt",
        "nt_max",
        "ae_gain_max_nt",
    ]
    rows = group[
        [
            NT,
            "pair",
            "reason",
            "label_source",
            "shared_status",
            "speed_reliability",
            *cols,
        ]
    ]
    save_table(rows.reset_index(), out / "p0_reads.tsv")
    summary = paired_table(rows, cols, "p0", out)
    save_table(summary, out / "p0_summary.tsv")
    print("P0", summary.round(4).to_string(index=False))


def spatial(row, frames, plan):
    """Expand to actual sample widths, retaining fractional terminal-frame mass."""
    start = row.chunk_start_sample
    stride = plan["model_config"]["poly_stride"]
    gate, scale, platform = expand(row, frames, stride)
    known = pd.notna(row.move_anomaly_spans)
    risk = np.zeros(len(gate), bool)
    if known:
        for left, right in json.loads(row.move_anomaly_spans):
            a, b = max(left - start, 0), min(right - start, len(gate))
            if a < b:
                risk[a:b] = True
    risk &= platform
    control = platform & ~risk
    position = np.arange(len(gate)) * 10 // len(gate)
    detail = []

    def avg(data, mask):
        """Missing evidence stays unknown."""
        return data[mask].mean() if mask.any() else np.nan

    for k in range(10):
        section = position == k
        detail.append(
            dict(
                read_id=row.Index,
                nominal_length_nt=row.nominal_length_nt,
                bin=k + 1,
                gate=avg(gate, section),
                risk_fraction=avg(risk, section) if known else np.nan,
                contribution_nt=np.dot(gate[section], scale[section]),
            )
        )
    reason = ""
    if not known:
        reason = "missing_move_evidence"
    elif not platform.any():
        reason = "missing_platform"
    elif not risk.any():
        reason = "no_anomaly_on_platform"
    elif not control.any():
        reason = "no_comparison_region"
    affected = avg(gate, risk)
    unaffected = avg(gate, control) if known else np.nan
    obs = dict(
        read_id=row.Index,
        nominal_length_nt=row.nominal_length_nt,
        reason=reason,
        move_anomaly=row.move_anomaly,
        risk_samples=risk.sum() if known else np.nan,
        risk_gate=affected,
        control_gate=unaffected,
        gate_drop=unaffected - affected,
        risk_suppressed_nt=np.dot(1 - gate[risk], scale[risk])
        if risk.any()
        else np.nan,
        low_gate_fraction=avg(gate < plan["gate_cut"], risk),
        early_gate=avg(gate, position < 3),
        late_gate=avg(gate, position >= 7),
    )
    return obs, detail


def spatial_tables(records, bins, group, out):
    """Report evidence availability and equal-read paired regional Gate effects."""
    df = (
        pd.DataFrame(records)
        .set_index("read_id")
        .join(group[["pair", "shared_status", "label_source"]])
    )
    check(set(df.index) == set(group.index) and df.index.is_unique, "P1 reads changed")
    save_table(df.reset_index(), out / "p1_reads.tsv")
    fields = [
        "risk_gate",
        "control_gate",
        "gate_drop",
        "low_gate_fraction",
        "risk_suppressed_nt",
        "early_gate",
        "late_gate",
    ]
    pairs = paired_table(df, fields, "p1", out)
    save_table(pairs, out / "p1_pair_summary.tsv")
    report = []
    for nt, part in df.groupby(NT):
        valid = part[part.reason.eq("")]
        report.append(
            dict(
                nominal_length_nt=nt,
                n=len(part),
                within_read_n=len(valid),
                matched_n=part.pair.notna().sum(),
                missing_moves=(part.reason == "missing_move_evidence").sum(),
                fraction_drop=(valid.gate_drop > 0).mean(),
                **valid[fields].mean().to_dict(),
            )
        )
    summary = pd.DataFrame(report)
    save_table(summary, out / "p1_summary.tsv")
    data = pd.DataFrame(bins)
    save_table(data, out / "p1_bins.tsv")
    g = data.groupby([NT, "bin"])
    save_table(
        g[["gate", "risk_fraction", "contribution_nt"]]
        .mean()
        .join(g.risk_fraction.count().rename("risk_n"))
        .reset_index(),
        out / "p1_profile.tsv",
    )
    print("P1", summary.round(4).to_string(index=False))

"""Map frame contributions onto original raw [start,end) intervals for one read."""

import json

import numpy as np
from cohort import check

from holypoly.datasets.platform_quality_v2 import _stats
from holypoly.datasets.strict_poly_candidates import StrictPolyConfig

NA = float("nan")


def runs(mask):
    """Return disjoint half-open true runs in a one-dimensional boolean mask."""
    edges = np.diff(np.r_[False, mask, False].astype(int))
    return list(
        zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True)
    )


def signal_breaks(signal, spans, fs, calibration):
    """Recreate V5-A internal unstable hops with coordinates centered on each window."""
    det = StrictPolyConfig()
    width = round(calibration["window_ms"] * fs / 1000)
    step = round(calibration["hop_ms"] * fs / 1000)
    scale = max(
        float(np.ptp(np.quantile(signal, [0.25, 0.75])) / 1.349),
        det.normalization_floor,
    )
    intervals = []
    for left, right in spans:
        part = signal[left:right]
        if len(part) < width:
            continue
        windows = np.lib.stride_tricks.sliding_window_view(part, width)[::step]
        level, mad, drift = _stats(windows)
        stable = (
            (mad <= det.extend_s_max * scale)
            & (drift <= det.extend_d_max * scale)
            & (np.abs(level - np.median(part)) <= det.level_tolerance * scale)
        )
        for i, j in runs(~stable):
            if i and j < len(stable):
                start = left + i * step + (width - step) // 2
                intervals.append((start, start + (j - i) * step))
    return intervals


def mean(values):
    """Keep missing regional evidence distinct from a zero contribution."""
    return float(np.mean(values)) if len(values) else NA


def intervals(row, signal, gate, spans, plan):
    """Keep signal, gate and move evidence separate, plus a non-overlapping union."""
    start = row.chunk_start_sample
    fs = row.sample_rate_hz
    settings = plan["settings"]
    threshold = round(settings["rules"]["interruption_ms"] * fs / 1000)
    dips = [
        (start + i, start + j)
        for i, j in runs(gate < plan["gate_cut"])
        if i > 0 and j < len(gate)
    ]
    unstable = (
        signal_breaks(signal, spans, fs, settings["calibration"])
        if row.unstable_runs_ms
        else []
    )
    archived = json.loads(row.unstable_runs_ms or "[]")
    durations = [(j - i) * 1000 / fs for i, j in unstable]
    check(
        len(durations) == len(archived) and np.allclose(durations, archived),
        "unstable window replay differs from the V5-A audit",
    )
    gaps = [(a[1], b[0]) for a, b in zip(spans, spans[1:], strict=False)]
    sources = dict(
        platform_gap=gaps,
        unstable=unstable,
        gate_dip=dips,
        move=json.loads(row.move_anomaly_spans or "[]"),
    )
    union = np.zeros(len(gate), dtype=bool)
    parts = []
    for kind, regions in sources.items():
        for left, right in regions:
            i, j = max(left - start, 0), min(right - start, len(gate))
            if j <= i:
                continue
            parts.append((kind, i, j))
            if kind != "move" and j - i >= threshold:
                union[i:j] = True
    parts.extend(("union", i, j) for i, j in runs(union))
    return parts, threshold


def gap_effects(uid, parts, origin, fs, gate, rate, mass, scale, threshold, plan):
    """Replace each gap by adjacent observed flanks. Do not bridge censored edges."""
    events = []
    unions = [(i, j) for kind, i, j in parts if kind == "union"]
    for kind, i, j in parts:
        prior = max((b for _, b in unions if b <= i), default=0)
        following = min((a for a, _ in unions if a >= j), default=len(gate))
        for width in plan["windows_ms"]:
            k = max(1, round(width * fs / 1000))
            idx = np.r_[max(prior, i - k) : i, j : min(following, j + k)]
            valid = i > prior and j < following
            ref_g = mean(gate[idx]) if valid else NA
            ref_r = mean(rate[idx]) if valid else NA
            # Conserve the full model weight of a partial final frame.
            gain_g = np.sum(scale[i:j] * (ref_g - gate[i:j]) * rate[i:j])
            gain_r = np.sum(scale[i:j] * gate[i:j] * (ref_r - rate[i:j]))
            gain_both = np.sum(scale[i:j] * ref_g * ref_r - mass[i:j])
            recovery = np.flatnonzero(gate[j:following] >= plan["gate_cut"])
            events.append(
                dict(
                    read_id=uid,
                    kind=kind,
                    start_sample=origin + i,
                    end_sample=origin + j,
                    gap_samples=j - i,
                    gap_duration_ms=1000 * (j - i) / fs,
                    meets_min_duration=j - i >= threshold,
                    flank_ms=width,
                    flank_samples=len(idx),
                    two_sided=valid,
                    gap_gate_mean=mean(gate[i:j]),
                    gap_rate_mean=mean(rate[i:j]),
                    gap_contribution_nt=mass[i:j].sum(),
                    flank_gate=ref_g,
                    flank_rate=ref_r,
                    replace_gate_delta_nt=gain_g,
                    replace_rate_delta_nt=gain_r,
                    gap_deficit_nt=gain_both,
                    gate_recovery_ms=1000 * recovery[0] / fs if len(recovery) else NA,
                    recovery_censored=not len(recovery),
                )
            )
    return events


def inspect(uid, row, signal, gates, rates, alpha, plan):
    """Expand to true sample widths only for attribution, never change the integral."""
    stride = plan["model_config"]["poly_stride"]
    start, end = row.chunk_start_sample, row.chunk_end_sample
    fs = row.sample_rate_hz
    check(fs > 0 and len(signal) == end and start >= 0, "wrong full current trace")
    widths = np.diff(np.r_[np.arange(start, end, stride, dtype=int), end])
    check(len(widths) == len(gates) == len(rates), "wrong encoder frame count")
    gate = np.repeat(gates, widths)
    rate = np.repeat(rates, widths)
    scale = np.repeat(row.nt_per_unit / widths, widths)
    mass = scale * gate * rate
    spans = json.loads(row.matching_spans)
    inside = np.zeros(end - start, dtype=bool)
    last = start
    for left, right in spans:
        check(last <= left < right <= end, "overlapping or out-of-range platform")
        inside[left - start : right - start] = True
        last = right
    mask = ~inside
    stats = dict(
        raw_duration_ms=len(gate) * 1000 / fs,
        gate_duration_ms=gate.sum() * 1000 / fs,
        gate_sum=gates.sum(),
        effective_samples=stride * gates.sum(),
        last_frame_samples=widths[-1],
        platform_samples=int(inside.sum()),
        has_platform=bool(spans),
        gate_inside_platform=mean(gate[inside]),
        gate_outside_platform=mean(gate[mask]) if spans else NA,
        platform_gate_coverage=mean(gate[inside] >= plan["gate_cut"]),
        inside_contribution_nt=mass[inside].sum() if spans else NA,
        outside_contribution_nt=mass[mask].sum() if spans else NA,
        platform_gate_deficit_nt=np.sum((scale * (1 - gate) * rate)[inside])
        if spans
        else NA,
        gate_all_open_nt=np.sum(scale * rate),
        weighted_rate=np.dot(gates, rates) / gates.sum() if gates.sum() else NA,
        rate_inside_platform=mean(rate[inside]),
        rate_outside_platform=mean(rate[mask]) if spans else NA,
        first_gate=gates[0],
        last_gate=gates[-1],
        last_frame_nt=gates[-1] * rates[-1] * row.nt_per_unit,
        signal_mad_pa=float(_stats(signal[start:end])[1]) if end - start > 1 else NA,
    )
    for label, idx in zip(
        ("early", "mid", "late"), np.array_split(np.flatnonzero(inside), 3), strict=True
    ):
        stats[label + "_rate"] = mean(rate[idx])
        stats[label + "_gate"] = mean(gate[idx])
        stats[label + "_nt"] = mass[idx].sum() if len(idx) else NA
    check(
        np.isclose(mass.sum(), row.predicted_nt, atol=0.001, rtol=1.0e-5),
        "regional mass mismatch",
    )
    high = np.flatnonzero(gate >= plan["gate_cut"])
    stats.update(
        first_high_sample=start + high[0] if len(high) else NA,
        last_high_end_sample=start + high[-1] + 1 if len(high) else NA,
        gate_delay_ms=1000 * high[0] / fs if len(high) else NA,
        gate_tail_gap_ms=1000 * (len(gate) - high[-1] - 1) / fs if len(high) else NA,
        gate_never_high=not len(high),
        left_platform_delay_ms=NA,
        right_platform_gap_ms=NA,
    )
    if spans:
        active = np.flatnonzero(inside & (gate >= plan["gate_cut"]))
        stats["left_platform_delay_ms"] = (
            1000 * (start + active[0] - spans[0][0]) / fs if len(active) else NA
        )
        stats["right_platform_gap_ms"] = (
            1000 * (spans[-1][1] - start - active[-1] - 1) / fs if len(active) else NA
        )
    boundaries = []
    for width in plan["windows_ms"]:
        k = min(len(gate), max(1, round(width * fs / 1000)))
        for side, sl in (("left", slice(0, k)), ("right", slice(-k, None))):
            values = gate[sl]
            half = k // 2
            boundaries.append(
                dict(
                    read_id=uid,
                    side=side,
                    window_ms=width,
                    samples=k,
                    observed_ms=k * 1000 / fs,
                    gate_mean=mean(values),
                    gate_change=mean(values[half:]) - mean(values[:half])
                    if half
                    else NA,
                    rate_mean=mean(rate[sl]),
                    contribution_nt=mass[sl].sum(),
                    slope_nt_ms=mass[sl].sum() * fs / (k * 1000),
                    platform_fraction=mean(inside[sl]) if spans else NA,
                    gate_deficit_nt=(scale[sl] * (1 - values) * rate[sl]).sum(),
                )
            )
    for edge in boundaries:
        if edge["window_ms"] == plan["primary_ms"]:
            for key in (
                "gate_mean",
                "gate_change",
                "slope_nt_ms",
                "gate_deficit_nt",
                "platform_fraction",
            ):
                stats[edge["side"] + "_" + key] = edge[key]
    stats["right_active"] = stats["right_gate_mean"] >= plan["gate_cut"]
    stats["left_active"] = stats["left_gate_mean"] >= plan["gate_cut"]
    parts, threshold = intervals(row, signal, gate, spans, plan)
    events = gap_effects(
        uid, parts, start, fs, gate, rate, mass, scale, threshold, plan
    )
    for kind in ("platform_gap", "unstable", "gate_dip", "union"):
        found = [(i, j) for t, i, j in parts if t == kind and j - i >= threshold]
        known = (bool(spans) or kind in ("gate_dip", "union")) and (
            kind != "unstable" or bool(row.unstable_runs_ms)
        )
        stats[kind + "_count"] = len(found) if known else NA
        stats[kind + "_ms"] = sum(j - i for i, j in found) * 1000 / fs if known else NA
    for width in plan["windows_ms"]:
        subset = [v for v in events if v["kind"] == "union" and v["flank_ms"] == width]
        for field, prefix in [
            ("gap_deficit_nt", "both"),
            ("replace_gate_delta_nt", "gate"),
            ("replace_rate_delta_nt", "rate"),
        ]:
            gain = sum(v[field] for v in subset)
            stats[f"fill_{prefix}_{width:g}ms_nt"] = row.predicted_nt + gain
            if width == plan["primary_ms"]:
                stats["fill_" + prefix + "_nt"] = row.predicted_nt + gain
    return stats, events, boundaries

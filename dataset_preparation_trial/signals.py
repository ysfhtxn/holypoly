"""Signal heuristics retained from the previous local audit; no certification.

Source SHA256: 6ec0e9ef9d93662a840bab88e8eb3f735e3aeaadb060d505237931cdee6a053b
"""

from __future__ import annotations

import numpy as np


def profile(signal: np.ndarray, start: int, end: int, bins: int = 500) -> dict:
    """Export display envelopes, not full signal, in absolute sample coordinates."""
    edges = np.unique(np.linspace(start, end, min(bins, end - start) + 1, dtype=int))
    pairs = list(zip(edges[:-1], edges[1:], strict=True))
    return {
        "sample": [float((a + b - 1) / 2) for a, b in pairs],
        "min_pa": [float(signal[a:b].min()) for a, b in pairs],
        "max_pa": [float(signal[a:b].max()) for a, b in pairs],
        "median_pa": [float(np.median(signal[a:b])) for a, b in pairs],
    }


def signal_metrics(
    adc: np.ndarray, signal: np.ndarray, start: int, end: int, cfg: dict
) -> tuple[dict, list[dict]]:
    """Measure pA anomalies with transparent heuristics, without a low-variance veto.

    ADC is original int16 [raw_samples]; calibrated signal is float64 pA in
    acquisition order. Suspected intervals are not Poly/adapter truth labels.
    """
    if not 0 <= start < end <= len(signal) or len(adc) != len(signal):
        raise ValueError("invalid signal/candidate coordinates")
    if not np.isfinite(signal).all():
        raise ValueError("nonfinite calibrated signal")
    candidate = signal[start:end]
    differences = np.diff(candidate)
    difference_center = float(np.median(differences)) if len(differences) else 0.0
    difference_mad = (
        float(np.median(np.abs(differences - difference_center)))
        if len(differences)
        else 0.0
    )
    spike_threshold = max(
        cfg["spike_absolute_pa"], cfg["spike_mad_multiplier"] * 1.4826 * difference_mad
    )
    spike_indices = (
        np.flatnonzero(np.abs(differences - difference_center) > spike_threshold)
        + start
    )
    bounds = np.iinfo(adc.dtype)
    adc_limits = (adc[start:end] == bounds.min) | (adc[start:end] == bounds.max)
    width = cfg["block_samples"]
    blocks = [(offset, min(end, offset + width)) for offset in range(start, end, width)]
    block_medians = np.asarray([np.median(signal[a:b]) for a, b in blocks])
    robust_sd = 1.4826 * float(np.median(np.abs(candidate - np.median(candidate))))
    edge_width = max(1, len(candidate) // 5)
    drift = float(
        np.median(candidate[-edge_width:]) - np.median(candidate[:edge_width])
    )
    within_block_sd = float(
        np.median(
            [
                1.4826 * np.median(np.abs(signal[a:b] - np.median(signal[a:b])))
                for a, b in blocks
            ]
        )
    )
    drift_flag = abs(drift) > max(
        cfg["drift_absolute_pa"], cfg["drift_robust_scale_multiplier"] * within_block_sd
    )
    shift_indices = np.flatnonzero(
        np.abs(np.diff(block_medians)) > cfg["level_shift_pa"]
    )
    intervals = [
        {
            "start_sample": int(i),
            "end_sample": int(i + 2),
            "kind": "large_adjacent_jump",
            "biological_identity": "unknown",
        }
        for i in spike_indices
    ]
    intervals += [
        {
            "start_sample": blocks[int(i)][0],
            "end_sample": blocks[int(i + 1)][1],
            "kind": "block_level_shift_possible_non_target",
            "biological_identity": "unknown",
        }
        for i in shift_indices
    ]
    if drift_flag:
        intervals.append(
            {
                "start_sample": start,
                "end_sample": end,
                "kind": "end_to_end_level_difference",
                "biological_identity": "unknown",
            }
        )
    flags = []
    spike_fraction = len(spike_indices) / max(1, len(differences))
    if spike_fraction > cfg["spike_fraction"]:
        flags.append("frequent_large_jumps")
    if float(adc_limits.mean()) > cfg["adc_limit_fraction"]:
        flags.append("adc_numeric_limit_samples")
    if drift_flag:
        flags.append("large_end_to_end_level_difference")
    if len(candidate) < cfg["minimum_candidate_samples"]:
        flags.append("candidate_below_technical_floor")
    return {
        "candidate_samples": len(candidate),
        "candidate_median_pa": float(np.median(candidate)),
        "candidate_p01_pa": float(np.quantile(candidate, 0.01)),
        "candidate_p99_pa": float(np.quantile(candidate, 0.99)),
        "candidate_robust_sd_pa": robust_sd,
        "within_block_robust_sd_pa": within_block_sd,
        "candidate_std_pa": float(candidate.std()),
        "adjacent_jump_threshold_pa": spike_threshold,
        "adjacent_jump_count": len(spike_indices),
        "adjacent_jump_fraction": spike_fraction,
        "adc_limit_fraction": float(adc_limits.mean()),
        "end_to_end_level_difference_pa": drift,
        "block_level_shift_count": len(shift_indices),
        "signal_flags": ";".join(flags),
        "low_variance_rejected": False,
        "edge_median_pa": float(np.median(candidate[-min(64, len(candidate)) :])),
    }, intervals


def supplementary_span(
    cigar: list, reverse: bool, primary_reverse: bool, primary_length: int
) -> tuple[int, int] | None:
    """Project hard/soft clips to primary SEQ; incompatible lengths stay unknown."""
    if not cigar:
        return None
    total = sum(count for op, count in cigar if op in {0, 1, 4, 5, 7, 8})
    if total != primary_length:
        return None
    left = right = 0
    for op, count in cigar:
        if op not in {4, 5}:
            break
        left += count
    for op, count in reversed(cigar):
        if op not in {4, 5}:
            break
        right += count
    start, end = left, total - right
    if reverse != primary_reverse:
        start, end = total - end, total - start
    return (start, end) if 0 <= start < end <= total else None

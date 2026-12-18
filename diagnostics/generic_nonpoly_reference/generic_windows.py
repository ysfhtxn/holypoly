"""Reference-free timing windows from called sequence and provisional moves.

No construct, label, reference alignment or known head coordinates enter this API.
Coordinates follow acquisition-oriented sequence and raw samples [start, end).
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from itertools import groupby
from statistics import mean, median, pstdev

from holypoly.inference.candidates import candidate_signal_bounds, terminal_candidates


@dataclass(frozen=True)
class WindowConfig:
    """Prespecified window QC; does not redefine training labels or candidates."""

    window_bases: int = 96
    window_count: int = 4
    gap_bases: int = 24
    min_valid_windows: int = 2
    min_mean_q: float = 15
    max_homopolymer_bases: int = 6
    max_base_fraction: float = 0.7
    min_entropy_bits: float = 1.2
    min_target_bases: int = 10
    max_interruption_bases: int = 2
    min_target_fraction: float = 0.8
    end_margin_bases: int = 100

    def __post_init__(self) -> None:
        """Reject invalid settings before any BAM scan begins."""
        if not 1 <= self.min_valid_windows <= self.window_count <= 16:
            raise ValueError("invalid window count")
        if self.window_bases < 8 or self.gap_bases < 0:
            raise ValueError("invalid window geometry")
        if not math.isfinite(self.min_mean_q) or self.min_mean_q < 0:
            raise ValueError("invalid quality threshold")
        if not 0 < self.max_base_fraction <= 1 or self.max_homopolymer_bases < 1:
            raise ValueError("invalid complexity thresholds")
        if not 0 <= self.min_entropy_bits <= 2:
            raise ValueError("invalid entropy threshold")
        terminal_candidates(
            "",
            min_target_bases=self.min_target_bases,
            max_interruption_bases=self.max_interruption_bases,
            min_target_fraction=self.min_target_fraction,
            end_margin_bases=self.end_margin_bases,
        )


def missing_features(reason: str) -> dict:
    """Keep failure/absence separate from zero-nt and measured timing values."""
    return {
        "reference_status": reason,
        "observed_poly_type": "",
        "detected_start_base": "",
        "detected_end_base": "",
        "detected_start_sample": "",
        "detected_end_sample": "",
        "window_attempt_count": 0,
        "window_valid_count": 0,
        "window_mean_q": "",
        "reference_available": 0,
        "reference_samples_per_base": "",
        "reference_log_rate_sd": "",
    }


def complexity_reason(sequence: str, config: WindowConfig) -> str:
    """Flag low-complexity called windows; this is QC, not biological truth."""
    counts = Counter(sequence)
    if set(counts) - set("ACGT"):
        return "ambiguous_bases"
    fractions = [count / len(sequence) for count in counts.values()]
    if max(fractions) > config.max_base_fraction:
        return "dominant_base"
    if (
        max(len(list(run)) for _, run in groupby(sequence))
        > config.max_homopolymer_bases
    ):
        return "homopolymer"
    entropy = -sum(fraction * math.log2(fraction) for fraction in fractions)
    return "low_entropy" if entropy < config.min_entropy_bits else ""


def extract_windows(
    sequence: str,
    qualities: list[int] | None,
    moves: list[int],
    *,
    trim_samples: int,
    raw_samples: int,
    config: WindowConfig,
) -> tuple[dict, list[dict]]:
    """Extract generic timing predictors using deployable basecall evidence only.

    Windows lie toward the read interior, away from the uniquely detected terminal
    candidate. Both A/T and both sequence ends use identical rules. No alternative
    windows are searched when a prespecified window fails QC.
    """
    sequence = sequence.upper()
    result = missing_features("no_candidate")
    candidates = terminal_candidates(
        sequence,
        min_target_bases=config.min_target_bases,
        max_interruption_bases=config.max_interruption_bases,
        min_target_fraction=config.min_target_fraction,
        end_margin_bases=config.end_margin_bases,
    )
    if not candidates:
        return result, []
    if len(candidates) != 1:
        result["reference_status"] = "ambiguous_candidate"
        return result, []
    candidate = candidates[0]
    result.update(
        observed_poly_type=candidate.poly_type,
        detected_start_base=candidate.start_base,
        detected_end_base=candidate.end_base,
    )
    try:
        start, end = candidate_signal_bounds(
            moves,
            trim_samples=trim_samples,
            raw_samples=raw_samples,
            sequence_length=len(sequence),
            start_base=candidate.start_base,
            end_base=candidate.end_base,
        )
    except ValueError as error:
        result["reference_status"] = str(error)
        return result, []
    result.update(detected_start_sample=start, detected_end_sample=end)
    if qualities is None or len(qualities) != len(sequence):
        result["reference_status"] = "missing_or_mismatched_qualities"
        return result, []
    near_left = candidate.start_base < len(sequence) - candidate.end_base
    windows = []
    for index in range(config.window_count):
        offset = config.gap_bases + index * config.window_bases
        if near_left:
            base_start = candidate.end_base + offset
            base_end = base_start + config.window_bases
        else:
            base_end = candidate.start_base - offset
            base_start = base_end - config.window_bases
        row = {
            "window_index": index,
            "start_base": base_start,
            "end_base": base_end,
            "start_sample": "",
            "end_sample": "",
            "mean_q": "",
            "samples_per_base": "",
            "status": "outside_sequence",
        }
        if 0 <= base_start < base_end <= len(sequence):
            window = sequence[base_start:base_end]
            row["mean_q"] = mean(qualities[base_start:base_end])
            reason = complexity_reason(window, config)
            if row["mean_q"] < config.min_mean_q:
                reason = "low_quality"
            if not reason:
                try:
                    start, end = candidate_signal_bounds(
                        moves,
                        trim_samples=trim_samples,
                        raw_samples=raw_samples,
                        sequence_length=len(sequence),
                        start_base=base_start,
                        end_base=base_end,
                    )
                    row.update(
                        start_sample=start,
                        end_sample=end,
                        samples_per_base=(end - start) / config.window_bases,
                    )
                except ValueError as error:
                    reason = str(error)
            row["status"] = reason or "ok"
        windows.append(row)
    valid = [row for row in windows if row["status"] == "ok"]
    result.update(window_attempt_count=len(windows), window_valid_count=len(valid))
    if valid:
        result["window_mean_q"] = mean(row["mean_q"] for row in valid)
    if len(valid) >= config.min_valid_windows:
        rates = [row["samples_per_base"] for row in valid]
        result.update(
            reference_status="ok",
            reference_available=1,
            reference_samples_per_base=median(rates),
            reference_log_rate_sd=pstdev(math.log(rate) for rate in rates),
        )
    else:
        result["reference_status"] = "insufficient_valid_windows"
    return result, windows

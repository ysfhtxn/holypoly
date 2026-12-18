"""Position interventions on normalized candidate copies, preserving frame phase."""

import numpy as np
from holdout import LOCK

OFFSETS = (0, 80, 160)
ARMS = ("end", "front", "replace", "extend")


def eligible(row, stride, width):
    """Use one common subset for both perturbation sizes and controls."""
    largest = max(LOCK["shift_frames"])
    span = LOCK["buffer_frames"] + LOCK["bin_frames"]
    return (
        row.timing == "ok"
        and row.support_count == 1
        and row.tail_gap_ms <= 5
        and row.raw_samples + largest * stride <= width
        and row.raw_samples // stride >= 2 * largest + span
        and (row.end - row.left) // stride >= largest + span + 1
    )


def perturb(raw, shift, stride):
    """Create 1-D float copies. Shift by a whole number of encoder frames."""
    delta = shift * stride
    if len(raw) <= 2 * delta or not delta:
        raise ValueError("insufficient context")
    return {
        "end": raw[:-delta],
        "front": raw[delta:],
        "replace": np.r_[raw[:-delta], raw[-2 * delta : -delta][::-1]],
        "extend": np.r_[raw, raw[-delta:][::-1]],
    }


def windows(row, stride, shift, offset):
    """Use identical physical samples in each paired comparison."""
    end = row.raw_samples // stride - LOCK["buffer_frames"] - offset
    left = end - LOCK["bin_frames"]
    if (
        left - 2 * shift < 0
        or row.start + (left - shift) * stride < row.left
        or row.start + end * stride > row.right
    ):
        return None
    return {
        key: slice(left - k, end - k)
        for key, k in {
            "reference": shift,
            "end": shift,
            "front": 2 * shift,
            "replace": shift,
            "at_edge": 0,
            "extend": 0,
        }.items()
    }


def compare(row, base, alternative, stride, shift):
    """Summarize gate, unweighted rate and integrated nt on observed common frames."""
    result = []
    for offset in OFFSETS:
        coords = windows(row, stride, shift, offset)
        if coords is None:
            continue
        item = dict(read_id=row.read_id, shift=shift, offset=offset)
        for name, region in coords.items():
            pred = base if name in ("reference", "at_edge") else alternative[name]
            g, r = [v[region].astype(float) for v in pred[2:]]
            assert len(g) == len(r) == LOCK["bin_frames"]
            item[name + "_gate"] = g.mean()
            item[name + "_rate"] = r.mean()
            item[name + "_nt"] = stride * (g * r).sum() / np.clip(row.s_local, 4, 60)
        result.append(item)
    assert result and result[0]["offset"] == 0
    return result

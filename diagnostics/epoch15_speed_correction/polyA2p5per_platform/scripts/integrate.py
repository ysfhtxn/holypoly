"""Audit frozen integrals without altering model input, boundaries or labels."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from collect import ARCHIVE, SETTINGS, check_output, now, write
from locked import digest, read


def union_weights(left, right, intervals):
    """Fractional overlap of [left,right) frames with the union of raw spans."""
    merged = []
    for start, end in sorted(intervals):
        if not start < end:
            raise ValueError("invalid raw interval")
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    total = np.zeros(len(left), dtype=float)
    for start, end in merged:
        total += np.maximum(0, np.minimum(end, right) - np.maximum(start, left))
    if not ((right > left).all() and (total <= right - left).all()):
        raise ValueError("invalid frame weights")
    return total / (right - left)


def attribute(row, gate, rate, stride, clamp):
    """Return integrated nt at each diagnostic boundary, excluding padding."""
    left = row.start + np.arange(len(gate)) * stride
    right = np.minimum(left + stride, row.end)
    speed = float(np.clip(row.s_local, *clamp))
    values = gate * rate * stride / speed
    total = values.sum()
    error = abs(row.predicted_length_nt - total)
    assert error < 1e-3 and 0 < right[-1] - left[-1] <= stride
    active = np.flatnonzero(gate >= 0.5)
    out = dict(
        reconstruction_error=error,
        gate_mean=gate.mean(),
        rate_mean=rate.mean(),
        raw_over_speed=row.raw_samples / speed,
        gate_runs=int(
            np.count_nonzero(np.diff(np.r_[0, (gate >= 0.5).astype(int)]) == 1)
        ),
    )
    if len(active):
        out.update(gate_left=left[active[0]], gate_right=right[active[-1]])
    if row.grade == "failure":
        return out
    intervals = json.loads(row.intervals)
    crossings = json.loads(row.crossings)
    if crossings:
        out["cross_depth_ms"] = min(
            (row.start - x[0]) * 1000 / row.fs for x in crossings
        )
        out["cross_signal_nt"] = np.dot(values, union_weights(left, right, crossings))
        if len(crossings) == 1:
            out["cross_excluded_over_speed"] = (row.start - crossings[0][0]) / speed
    if not intervals:
        return out
    out["in_union"] = np.dot(values, union_weights(left, right, intervals))
    out["outside_union"] = total - out["in_union"]
    if len(intervals) != 1:
        return out
    a, b = intervals[0]
    assert row.start <= a < b <= row.end
    before = values @ np.clip((a - left) / (right - left), 0, 1)
    after = values @ np.clip((right - b) / (right - left), 0, 1)
    assert abs(before + after + out["in_union"] - total) < 1e-7
    out.update(
        before_nt=before,
        after_nt=after,
        outside_nt=before + after,
        inside_nt=out["in_union"],
        platform_over_speed=(b - a) / speed,
        platform_ms=(b - a) * 1000 / row.fs,
        platform_fraction=(b - a) / row.raw_samples,
    )
    if len(active):
        out.update(
            gate_left_delta_ms=(out["gate_left"] - a) * 1000 / row.fs,
            gate_right_delta_ms=(out["gate_right"] - b) * 1000 / row.fs,
        )
    for ms in SETTINGS["guard_ms"]:
        pad = round(ms * row.fs / 1000)
        inside = np.dot(values, union_weights(left, right, [(a - pad, b + pad)]))
        out[f"keep_{ms}ms"] = inside
        out[f"far_{ms}ms"] = total - inside
    for name in ("tight", "loose"):
        if getattr(row, name + "_count") == 1:
            low, high = getattr(row, name + "_left"), getattr(row, name + "_right")
            out[name + "_nt"] = np.dot(
                values, union_weights(left, right, [(low, high)])
            )
    return out


def main():
    """Join nominal lengths only after signal review, prediction and integration."""
    out = check_output(Path(sys.argv[1]))
    started = now()
    c = read(out / "collection.json")
    p = read(out / "forward.json")
    prov = read(ARCHIVE / "provenance.json")
    head = prov["head"]
    for name, sha in [
        ("evidence.tsv", c["evidence"]),
        ("predictions.tsv", p["predictions"]),
        ("labels.tsv", c["labels"]),
        ("frames.npz", p["frames"]),
    ]:
        assert digest(out / name) == sha
    data = pd.read_csv(out / "evidence.tsv", sep="\t", float_precision="round_trip")
    pred = pd.read_csv(out / "predictions.tsv", sep="\t", float_precision="round_trip")
    assert data.read_id.equals(pred.read_id)
    data = data.merge(pred, on="read_id", validate="1:1")
    ok = data.prediction_status.eq("ok")
    assert data.loc[~ok, "failure_reason"].notna().all()
    with np.load(out / "frames.npz", allow_pickle=False) as f:
        offsets = np.r_[0, np.cumsum(f["counts"])]
        ids = f["ids"]
        assert np.array_equal(data.loc[ok, "read_id"].to_numpy(), ids)
        gate, rate = f["gate"].astype(float), f["rate"].astype(float)
        assert offsets[-1] == len(gate) == len(rate)
    results = []
    for i, row in enumerate(data[ok].itertuples()):
        seg = slice(offsets[i], offsets[i + 1])
        results.append(
            dict(
                read_id=row.read_id,
                **attribute(
                    row,
                    gate[seg],
                    rate[seg],
                    head["poly_stride"],
                    head["s_local_clamp"],
                ),
            )
        )
    data = data.merge(pd.DataFrame(results), on="read_id", how="left", validate="1:1")
    reference = data.loc[
        data.file.eq(SETTINGS["calibration"]), "platform_over_speed"
    ].dropna()
    threshold = float(reference.quantile(SETTINGS["long_quantile"]))
    data["long_platform"] = data.platform_over_speed.ge(threshold).where(
        data.platform_over_speed.notna()
    )
    labels = pd.read_csv(out / "labels.tsv", sep="\t")
    assert set(labels.read_id) == set(data.read_id)
    data = data.merge(labels, on="read_id", validate="1:1")
    data["bias"] = data.predicted_length_nt - data.nominal_length_nt
    data["legacy_ratio"] = data.platform_samples / (
        data.nominal_length_nt.replace(0, np.nan) * data.legacy_speed
    )
    data["legacy_prior"] = data.legacy_ratio.between(0.5, 2).where(
        data.nominal_length_nt.gt(0)
    )
    write(out / "integrals.tsv", data)
    info = dict(
        start=started,
        end=now(),
        script=digest(__file__),
        command=sys.argv,
        threshold=threshold,
        calibration_n=len(reference),
        frames_max_error=data.reconstruction_error.max(),
        integrals=digest(out / "integrals.tsv"),
    )
    with (out / "integrals.json").open("x") as stream:
        json.dump(info, stream, indent=2)
    print(info)


if __name__ == "__main__":
    main()

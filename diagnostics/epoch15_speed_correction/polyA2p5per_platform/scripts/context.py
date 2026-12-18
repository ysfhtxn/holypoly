"""Characterize distal signal without asserting whether it is tail or background."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pod5
from collect import ARCHIVE, RULES, SETTINGS, check_output, source_dirs, write
from integrate import union_weights
from locked import digest, read
from stats import NT, PRED


def audit_current(signal, row, g, r, head, settings):
    """Compute local waveform agreement in 5-ms windows and distal nt mass."""
    stride = head["poly_stride"]
    s = np.clip(row.s_local, *head["s_local_clamp"])
    values = g * r * stride / s
    left = row.start + np.arange(len(values)) * stride
    right = np.minimum(row.end, left + stride)
    pad = round(0.010 * row.fs)
    a, b = int(row.left), int(row.right)
    all_spans = [(a - pad, b + pad)] + [
        (lo - pad, hi + pad) for lo, hi in json.loads(row.crossings)
    ]
    far = values * (1 - union_weights(left, right, all_spans))
    width = round(0.005 * row.fs)
    level = np.median(signal[a:b])
    scale = max(
        np.ptp(np.quantile(signal, [0.25, 0.75])) / 1.349,
        settings["normalization_floor"],
    )
    centers = (left + right) // 2
    idx = centers - width // 2
    valid = (idx >= row.start) & (idx + width <= row.end) & (far > 0)
    windows = np.lib.stride_tricks.sliding_window_view(signal, width)[idx[valid]]
    like = 0.0
    if len(windows):
        med = np.median(windows, axis=1)
        sd = np.median(np.abs(windows - med[:, None]), axis=1) * 1.4826
        drift = np.abs(
            np.median(windows[:, : width // 2], axis=1)
            - np.median(windows[:, width // 2 :], axis=1)
        )
        ok = (
            (np.abs(med - level) <= settings["level_tolerance"] * scale)
            & (sd <= settings["extend_s_max"] * scale)
            & (drift <= settings["extend_d_max"] * scale)
        )
        like = far[valid][ok].sum()
    interior = union_weights(left, right, [(a, b)])
    active_fraction = interior @ (g >= 0.5) / interior.sum()
    assert 0 <= like <= far[valid].sum() + 1e-6
    return dict(
        far=far.sum(),
        assessable=far[valid].sum(),
        like=like,
        platform_pa=level,
        active_fraction=active_fraction,
        rate_gate_weighted=np.dot(interior * g, r) / np.dot(interior, g)
        if np.dot(interior, g) > 0
        else np.nan,
    )


def main():
    """Report only aggregates, with no stored currents or new read-level export."""
    out = check_output(Path(sys.argv[1]))
    dest = Path(sys.argv[2])
    _, _, pod, _ = source_dirs()
    head = read(ARCHIVE / "provenance.json")["head"]
    settings = read(RULES)
    assert digest(out / "frames.npz") == read(out / "forward.json")["frames"]
    data = pd.read_csv(out / "integrals.tsv", sep="\t")
    d = data[
        data.file.ne(SETTINGS["calibration"])
        & data.support_count.eq(1)
        & data[NT].gt(0)
        & data[PRED].notna()
    ]
    with np.load(out / "frames.npz", allow_pickle=False) as f:
        cuts = np.r_[0, np.cumsum(f["counts"])]
        slices = {uid: slice(cuts[i], cuts[i + 1]) for i, uid in enumerate(f["ids"])}
        g, r = f["gate"].astype(float), f["rate"].astype(float)
    results = []
    for filename, sub in d.groupby("pod5_file"):
        path = (pod / filename).resolve(strict=True)
        assert path.parent == pod
        rows = {row.read_id: row for row in sub.itertuples()}
        with pod5.Reader(path) as reader:
            for rec in reader.reads(selection=list(rows), missing_ok=False):
                uid = str(rec.read_id)
                row = rows[uid]
                seg = slices[uid]
                assert rec.num_samples == row.end
                res = audit_current(rec.signal_pa, row, g[seg], r[seg], head, settings)
                results.append(dict(read_id=uid, **res))
    assert len(results) == len(d)
    d = d.merge(pd.DataFrame(results), on="read_id", validate="1:1")
    tables = []
    for group, sub in [("positive", d), *d.groupby(NT)]:
        for name, mask in dict(
            total=sub.file.notna(),
            far10=sub.far.gt(10),
            long=sub.long_platform.eq(True),
            shorter=sub.long_platform.eq(False),
            high=sub.bias.gt(10),
            low=sub.bias.lt(-10),
            within=sub.bias.abs().le(10),
        ).items():
            v = sub[mask]
            if v.empty:
                continue
            frac = v.like / v.assessable.replace(0, np.nan)
            tables.append(
                dict(
                    group=group,
                    tier=name,
                    n=len(v),
                    far_mass=v.far.sum(),
                    assessable=v.assessable.sum(),
                    like_mass=v.like.sum(),
                    like_ratio=v.like.sum() / v.assessable.sum()
                    if v.assessable.sum() > 0
                    else np.nan,
                    majority_like=frac.gt(0.5).sum(),
                    median_like=frac.median(),
                    over=v.bias.gt(10).sum(),
                    within=v.bias.abs().le(10).sum(),
                    under=v.bias.lt(-10).sum(),
                    platform_pa=v.platform_pa.median(),
                    active_fraction=v.active_fraction.median(),
                    rate=v.rate_gate_weighted.median(),
                    platform_ms=v.platform_ms.median(),
                    predicted=v[PRED].median(),
                    median_speed=v.s_local.median(),
                )
            )
    write(dest / "context.tsv", tables)
    print("additional current audit", len(d))


if __name__ == "__main__":
    main()

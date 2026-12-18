"""Separate competing signal from integral outside all detected support."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from collect import ARCHIVE, SETTINGS, check_output, write
from integrate import union_weights
from locked import digest, read
from stats import NT, PRED, levels, metrics


def outside(record, g, r, stride, clamp, pad_ms):
    """NT remaining after masking all support, including head-crossing spans."""
    left = record.start + np.arange(len(g)) * stride
    right = np.minimum(left + stride, record.end)
    pad = round(record.fs * pad_ms / 1000)
    regions = json.loads(record.intervals) + json.loads(record.crossings)
    assert regions
    spans = [(a - pad, b + pad) for a, b in regions]
    values = stride * g * r / np.clip(record.s_local, *clamp)
    return np.dot(values, 1 - union_weights(left, right, spans))


def main():
    """Describe contamination proxies and end-sensitive edge ablations."""
    out = check_output(Path(sys.argv[1]))
    folder = Path(sys.argv[2])
    head = read(ARCHIVE / "provenance.json")["head"]
    assert digest(out / "frames.npz") == read(out / "forward.json")["frames"]
    data = pd.read_csv(out / "integrals.tsv", sep="\t", float_precision="round_trip")
    d = data.loc[data.file.ne(SETTINGS["calibration"]) & data[PRED].notna()].copy()
    masks = levels(d)
    d["near"] = masks["cross5"]
    d["extended"] = masks["extended5"]
    with np.load(out / "frames.npz", allow_pickle=False) as f:
        idx = np.r_[0, np.cumsum(f["counts"])]
        segments = {key: slice(idx[i], idx[i + 1]) for i, key in enumerate(f["ids"])}
        gate, rate = f["gate"].astype(float), f["rate"].astype(float)
    rows = []
    for row in d.itertuples():
        if row.support_count + row.crossing_count <= 0 or row.grade == "failure":
            continue
        region = segments[row.read_id]
        values = [
            outside(
                row,
                gate[region],
                rate[region],
                head["poly_stride"],
                head["s_local_clamp"],
                ms,
            )
            for ms in [0, 5, 10]
        ]
        assert values[0] >= values[1] - 1e-6 >= values[2] - 2e-6
        rows.append(
            dict(read_id=row.read_id, resid=values[0], far5=values[1], far10=values[2])
        )
    d = d.merge(pd.DataFrame(rows), on="read_id", how="left", validate="1:1")
    d["remove_far10"] = d[PRED] - d.far10
    d["remove_far5"] = d[PRED] - d.far5
    d["remove_resid"] = d[PRED] - d.resid
    single = d.support_count.eq(1)
    tables = []
    for group, mask in dict(
        any_support=d.resid.notna(),
        unique=single,
        strict=d.accepted,
        near=d.near,
        expanded=d.extended,
        competing=single & d.crossing_count.gt(0),
        isolated=single & d.crossing_count.eq(0),
        multiple=d.support_count.gt(1),
        cross_only=d.grade.eq("cross_head"),
        outside10=single & d.outside_nt.gt(10),
    ).items():
        for n in ["positive", *SETTINGS["lengths"]]:
            g = d[mask & (d[NT].gt(0) if n == "positive" else d[NT].eq(n))]
            if not len(g):
                continue
            for method in [PRED, "remove_resid", "remove_far5", "remove_far10"]:
                e = g[method] - g[NT]
                tables.append(
                    dict(
                        group=n,
                        tier=group,
                        method=method,
                        any_gt10=g.resid.gt(10).sum(),
                        far5_gt10=g.far5.gt(10).sum(),
                        far10_gt10=g.far10.gt(10).sum(),
                        far10_p95=g.far10.quantile(0.95),
                        resid_median=g.resid.median(),
                        over_far10=(g.bias.gt(10) & g.far10.gt(10)).sum(),
                        within_to_low=(g.bias.abs().le(10) & e.lt(-10)).sum(),
                        high_to_within=(g.bias.gt(10) & e.abs().le(10)).sum(),
                        **metrics(g, method),
                    )
                )
    write(folder / "residual.tsv", tables)
    print("support-union checks complete", len(rows))


if __name__ == "__main__":
    main()

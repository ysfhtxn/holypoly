"""Pair the three paths by original sample coordinates before aggregating."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from collect import check_output, now, write
from locked import digest, read
from position_stats import model_frame, subsets
from summaries import interval, strata_indices


def report(df, cols, group):
    """Bootstrap read-weighted differences, stratified by file and nominal group."""
    idx = strata_indices(df)
    for col in cols:
        x = df[col]
        avg, lo, hi = interval(x, idx)
        yield dict(
            **group,
            n=len(df),
            field=col,
            mean=avg,
            lo=lo,
            hi=hi,
            median=x.median(),
            abs_mean=x.abs().mean(),
            abs_max=x.abs().max(),
        )


def main():
    """Report preplanned intervals and the distance-matched paired subset."""
    start = now()
    src, path = [check_output(Path(p)) for p in sys.argv[1:3]]
    dest = Path(__file__).resolve().parent / "tables"
    info = read(path / "head.json")
    assert info["prior"] == digest(src / "02.json")
    for key in ["zones", "mass"]:
        assert digest(path / (key + ".tsv")) == info[key]
    d = model_frame(src)
    zones = pd.read_csv(path / "zones.tsv", sep="\t")
    mass = pd.read_csv(path / "mass.tsv", sep="\t").merge(
        d, on="read_id", validate="m:1"
    )
    assert np.allclose(mass.common_change, mass.head_change + mass.reencode_change)
    assert np.allclose(mass.net, mass.common_change - mass.removed)
    assert not mass.duplicated(["read_id", "shift", "side"]).any()
    assert len(mass) == 4 * info["n"]
    assert np.allclose(mass.original, mass.predicted_length_nt, atol=0.001)
    totals = []
    for (step, side), part in mass.groupby(["shift", "side"]):
        for label, v in subsets(part):
            if not len(v):
                continue
            totals.extend(
                report(
                    v,
                    [
                        "original",
                        "removed",
                        "head_change",
                        "reencode_change",
                        "common_change",
                        "net",
                    ],
                    dict(shift=step, side=side, group=label),
                )
            )
    write(dest / "mass.tsv", totals)
    near = zones[~zones.zone.str.startswith("w")].merge(d, on="read_id", validate="m:1")
    curves = []
    for (step, side, zone), part in near.groupby(["shift", "side", "zone"]):
        for label, v in [
            ("all", part),
            ("long", part[part.is_long.eq(True)]),
            ("short", part[part.is_long.eq(False)]),
        ]:
            cols = [
                "head_gate_max",
                "head_rate_max",
                "full_gate_max",
                "full_rate_max",
                "head_gate_abs",
                "full_gate_abs",
                "cosine_loss",
            ]
            curves.append(
                dict(
                    shift=step,
                    side=side,
                    zone=zone,
                    group=label,
                    n=len(v),
                    **{
                        c: v[c].max() if c.endswith("max") else v[c].mean()
                        for c in cols
                    },
                    gate_changed=v.head_gate_max.gt(1e-6).sum(),
                    rate_changed=v.head_rate_max.gt(1e-6).sum(),
                )
            )
    write(dest / "locality.tsv", curves)
    rows = []
    panel = zones[zones.zone.str.startswith("w")]
    for step, part in panel.groupby("shift"):
        counts = part.groupby("read_id").size()
        common = part[part.read_id.isin(counts[counts.eq(6)].index)]
        for zone, frame in common.groupby("zone"):
            pair = (
                frame[frame.side.eq("end")]
                .merge(
                    frame[frame.side.eq("front")],
                    on="read_id",
                    validate="1:1",
                    suffixes=("_end", "_front"),
                )
                .merge(d, on="read_id", validate="1:1")
            )
            cols = []
            for field in ["gate", "rate", "nt"]:
                ref = pair[f"base_{field}_end"]
                assert np.allclose(ref, pair[f"base_{field}_front"])
                for method in ["head", "full"]:
                    for side in ["end", "front"]:
                        col = f"{method}_{field}_{side}"
                        pair[col] = pair[col] - ref
                        cols.append(col)
                    col = f"{method}_{field}_contrast"
                    pair[col] = (
                        pair[f"{method}_{field}_end"] - pair[f"{method}_{field}_front"]
                    )
                    cols.append(col)
                pair["extra_" + field] = (
                    pair[f"full_{field}_contrast"] - pair[f"head_{field}_contrast"]
                )
                cols.append("extra_" + field)
            for label, v in subsets(pair):
                if not len(v):
                    continue
                rows.extend(report(v, cols, dict(shift=step, zone=zone, group=label)))
    write(dest / "windows.tsv", rows)
    with (dest / "head_summary.json").open("x") as f:
        json.dump(
            dict(
                start=start,
                end=now(),
                source=digest(path / "head.json"),
                script=digest(__file__),
                tables={p.name: digest(p) for p in dest.glob("*.tsv")},
            ),
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()

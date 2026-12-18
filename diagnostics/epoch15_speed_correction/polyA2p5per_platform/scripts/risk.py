"""Exploratory separation of a timing alert from signal evidence quality."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from collect import SETTINGS, check_output, write
from locked import digest, read
from stats import NT, PRED, levels, metrics


def normalized_span(row, near):
    """Use the full detected interval even when it just crosses the head."""
    if not np.isfinite(row.s_local) or row.s_local <= 0:
        return np.nan
    if near:
        a, b = json.loads(row.crossings)[0]
        return (b - a) / row.s_local
    if row.support_count == 1:
        return row.platform_samples / row.s_local
    return np.nan


def main():
    """Compute post-hoc duration sensitivity with a pre-existing calibration cutoff."""
    out = check_output(Path(sys.argv[1]))
    folder = Path(sys.argv[2])
    info = read(out / "integrals.json")
    assert info["integrals"] == digest(out / "integrals.tsv")
    data = pd.read_csv(out / "integrals.tsv", sep="\t")
    d = data.loc[data.file.ne(SETTINGS["calibration"])].copy()
    m = levels(d)
    spans = pd.Series(
        [
            normalized_span(row, near)
            for row, near in zip(d.itertuples(), m["cross5"], strict=True)
        ],
        index=d.index,
    )
    long = spans.ge(info["threshold"])
    known = spans.notna()
    assert long.loc[m["unique"]].equals(d.long_platform.eq(True).loc[m["unique"]])
    candidates = dict(primary=d.accepted, expanded=m["extended5"], unique=m["unique"])
    rows = []
    for tier, mask in candidates.items():
        for group, part in [("positive", d[d[NT].gt(0)]), *d.groupby(NT)]:
            for name, keep in [
                ("all", mask),
                ("timing_alert", mask & long),
                ("no_alert", mask & known & ~long),
                ("unknown", mask & ~known),
            ]:
                g = part[keep.loc[part.index]]
                rows.append(
                    dict(
                        tier=tier,
                        group=group,
                        stage=name,
                        coverage=len(g) / len(part),
                        **metrics(g),
                    )
                )
        for name, keep in [("all", mask), ("no_alert", mask & known & ~long)]:
            g = d[keep & d[NT].gt(0) & d[PRED].notna()]
            means = [metrics(z) for _, z in g.groupby(NT)]
            assert len(means) == 6
            rows.append(
                dict(
                    tier=tier,
                    group="macro",
                    stage=name,
                    valid=len(g),
                    mae=np.mean([x["mae"] for x in means]),
                    bias=np.mean([x["bias"] for x in means]),
                    within10=np.mean([x["within10"] for x in means]),
                )
            )
    write(folder / "timing_sensitivity.tsv", rows)


if __name__ == "__main__":
    main()

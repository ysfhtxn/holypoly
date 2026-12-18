"""Exploratory left-layout audit using sensitivity defined on other positions only."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from collect import check_output, now, write
from dispersion import load, ratio
from locked import digest, read
from stats import NT, PRED
from summaries import strata_indices


def fraction(left, sensitive, idx=None):
    """Share of original centered sum of squares, recentering in each bootstrap."""
    if idx is not None:
        left, sensitive = left[idx], sensitive[idx]
    ss = (left - left.mean(axis=-1, keepdims=True)) ** 2
    return ratio((ss * sensitive).sum(-1), ss.sum(-1))


def audit(g, columns, threshold, idx):
    """Label sensitivity without accessing left-layout predictions."""
    moved = g[columns].to_numpy()
    sensitive = np.ptp(moved, axis=1) > threshold
    left = g.left.to_numpy()
    nominal = g[NT].to_numpy()
    draws = fraction(left, sensitive, idx)
    lo, hi = np.nanquantile(draws, [0.025, 0.975])
    return dict(
        n=len(g),
        sensitive=sensitive.sum(),
        rate=sensitive.mean(),
        left_ss_share=fraction(left, sensitive),
        lo=lo,
        hi=hi,
        raw_median_sensitive=g.raw_samples[sensitive].median(),
        raw_median_other=g.raw_samples[~sensitive].median(),
        left_above=(left > nominal + 10).sum(),
        left_above_sensitive=(sensitive & (left > nominal + 10)).sum(),
        left_below=(left < nominal - 10).sum(),
        left_below_sensitive=(sensitive & (left < nominal - 10)).sum(),
        left_far=(np.abs(left - nominal) > 10).sum(),
        left_far_sensitive=(sensitive & (np.abs(left - nominal) > 10)).sum(),
    )


def mask_response(folder, d):
    """Inspect absolute output levels alongside changes in position sensitivity."""
    controls, _ = load(folder, "padding")
    panel = controls["panel"].merge(d[["read_id", NT]], on="read_id", validate="1:1")
    joined = controls["controls"].merge(panel, on="read_id", validate="m:1")
    for key, mask in [
        ("random", joined.random_panel),
        ("long", joined.is_long.eq(True) & joined[NT].gt(0)),
    ]:
        for arm, x in joined[mask].groupby("arm"):
            yield dict(
                group=key,
                arm=arm,
                n=len(x),
                gate=x.gate.mean(),
                rate=x.rate.mean(),
                mean_nt=x[PRED].mean(),
                median_nt=x[PRED].median(),
                under_1nt=x[PRED].lt(1).sum(),
            )


def main():
    """Compare the four non-left placements, then the three interior placements."""
    start = now()
    folder = check_output(Path(sys.argv[1]) / "analysis")
    path = folder / "per_read.tsv"
    assert digest(path) == read(folder / "analysis.json")["output"][path.name]
    d = pd.read_csv(path, sep="\t", float_precision="round_trip")
    assert len(d) == 2096 and d.read_id.is_unique
    results = []
    for group, g in d.groupby(NT):
        idx = strata_indices(g)
        for name, columns in [
            ("nonleft", ["q1", "center", "q3", "right"]),
            ("interior", ["q1", "center", "q3"]),
        ]:
            for threshold in (5, 10, 20):
                results.append(
                    dict(
                        group=group,
                        grid=name,
                        threshold=threshold,
                        **audit(g, columns, threshold, idx),
                    )
                )
    output = folder / "fixed_spread.tsv"
    mask_table = folder / "mask_levels.tsv"
    masks = list(mask_response(folder.parent / "controls", d))
    write(mask_table, masks)
    write(output, results)
    with (folder / "fixed_spread.json").open("x") as f:
        json.dump(
            dict(
                start=start,
                end=now(),
                script=digest(__file__),
                command=sys.argv,
                table=digest(output),
                source=digest(path),
                mask_table=digest(mask_table),
                controls=digest(folder.parent / "controls/run.json"),
            ),
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()

"""Within-read, observed-window comparisons. No modified length is scored."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from collect import check_output, now, write
from endpoint import OFFSETS, eligible
from holdout import HERE, LOCK
from locked import digest, read
from stats import NT, PRED
from summaries import data, interval, strata_indices


def model_frame(src):
    """Link original natural predictions to evidence, including failures."""
    fw = read(src / "02.json")
    assert fw["epoch"] == 15
    for key in ["predictions.tsv", "frames.npz", "endpoint.tsv"]:
        assert digest(src / key) == fw["hashes"][key]
    d = data(src)
    pred = pd.read_csv(src / "predictions.tsv", sep="\t", float_precision="round_trip")
    assert pred.read_id.equals(d.read_id)
    d = d.merge(pred, on="read_id", validate="1:1")
    assert d[PRED].notna().equals(d.timing.eq("ok"))
    assert d.loc[d[PRED].isna(), "failure_reason"].notna().all()
    return d.assign(bias=d[PRED] - d[NT])


def subsets(df):
    """Separate duration class, fixed nominal length, source file and bias direction."""
    long = df[df.is_long.eq(True)]
    short = df[df.is_long.eq(False)]
    yield "long", long
    yield "short", short
    yield "long150", long[long[NT].eq(150)]
    yield "short150", short[short[NT].eq(150)]
    yield "long_below150", long[long[NT].lt(150)]
    yield "long150_high", long[long[NT].eq(150) & long.bias.gt(10)]
    yield "long150_other", long[long[NT].eq(150) & long.bias.le(10)]
    yield "long_high", long[long.bias.gt(10)]
    yield "long_other", long[long.bias.le(10)]
    for index, part in long.groupby("file"):
        yield f"long_file{index}", part


def effects(df, idx):
    """Effect on observed gate, mean rate and window nt. Keep sign and saturation."""
    for arm, control in [
        ("end", "reference"),
        ("front", "reference"),
        ("replace", "reference"),
        ("extend", "at_edge"),
        ("end", "front"),
        ("end", "replace"),
        ("at_edge", "reference"),
    ]:
        for field in ["gate", "rate", "nt"]:
            baseline = df[control + "_" + field]
            outcome = df[arm + "_" + field]
            diff = outcome - baseline
            avg, lo, hi = interval(diff, idx)
            yield dict(
                arm=arm,
                control=control,
                field=field,
                n=len(df),
                mean_before=baseline.mean(),
                mean_after=outcome.mean(),
                delta=avg,
                median=diff.median(),
                lo=lo,
                hi=hi,
                p10=diff.quantile(0.1),
                p90=diff.quantile(0.9),
                up_01=diff.gt(0.1).sum(),
                down_01=diff.lt(-0.1).sum(),
                ceiling=baseline.ge(0.99).sum() if field == "gate" else np.nan,
            )


def main():
    """Check membership and pair each perturbation with the shared original window."""
    start = now()
    src = check_output(Path(sys.argv[1]))
    dest = Path(sys.argv[2]).resolve()
    assert dest.is_relative_to(HERE) and dest != HERE
    assert digest(dest / "01.json") == read(src / "02.json")["seal"]
    d = model_frame(src)
    panel = pd.read_csv(src / "endpoint.tsv", sep="\t")
    assert not panel.duplicated(["read_id", "shift", "offset"]).any()
    selected = {r.read_id for r in d.itertuples() if eligible(r, 6, 12000)}
    assert set(panel.read_id) == selected
    assert all(
        set(panel.loc[panel["offset"].eq(0) & panel["shift"].eq(k), "read_id"])
        == selected
        for k in LOCK["shift_frames"]
    )
    assert set(panel.offset) == set(OFFSETS)
    frame = panel.merge(d, on="read_id", validate="m:1")
    assert len(frame) == len(panel)
    result = []
    for (shift, offset), part in frame[frame[NT].gt(0)].groupby(["shift", "offset"]):
        for name, subset in subsets(part):
            if not len(subset):
                continue
            idx = strata_indices(subset)
            for row in effects(subset, idx):
                result.append(
                    dict(
                        group=name, shift_ms=shift * 1.2, offset_ms=offset * 1.2, **row
                    )
                )
    write(dest / "02_effects.tsv", result)
    # Compare distances on a common subset so changing eligibility cannot mimic decay.
    paired = []
    for shift, g in frame[frame[NT].gt(0)].groupby("shift"):
        common = g.groupby("read_id").size()
        all_three = g[g.read_id.isin(common[common.eq(len(OFFSETS))].index)]
        for offset, part in all_three.groupby("offset"):
            for name, v in subsets(part):
                if len(v) == 0:
                    continue
                idx = strata_indices(v)
                for row in effects(v, idx):
                    paired.append(
                        dict(
                            group=name,
                            shift_ms=shift * 1.2,
                            offset_ms=offset * 1.2,
                            **row,
                        )
                    )
    write(dest / "02_distance.tsv", paired)
    with (dest / "02_stats.json").open("x") as f:
        json.dump(
            dict(
                start=start,
                end=now(),
                command=[Path(__file__).name, "outputs", dest.name],
                script=digest(__file__),
                n=len(selected),
                source=digest(src / "02.json"),
                tables={p.name: digest(p) for p in dest.glob("02*.tsv")},
            ),
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()

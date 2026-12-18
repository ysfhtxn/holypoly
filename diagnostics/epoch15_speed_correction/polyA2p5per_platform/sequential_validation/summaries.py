"""Aggregate only. Keep read identifiers in the external analysis directory."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from collect import check_output, now, write
from holdout import HERE, LOCK
from locked import digest, read
from stats import NT


def data(src):
    """Prove identity of target and evidence tables before any evaluation."""
    info = read(src / "holdout.json")
    assert info["config"] == LOCK
    frames = []
    for name in ("evidence", "labels"):
        file = src / (name + ".tsv")
        assert digest(file) == info[name]
        frames.append(pd.read_csv(file, sep="\t", float_precision="round_trip"))
    assert frames[0].read_id.equals(frames[1].read_id)
    frame = frames[0].merge(frames[1], on="read_id", validate="1:1")
    assert frame.label_source.eq("construct_nominal_weak_supervision").all()
    assert frame.groupby(["file", NT]).size().eq(100).all() and len(frame) == 2100
    return frame


def strata_indices(d):
    """Same read and stratum sizes on each bootstrap draw."""
    rng = np.random.default_rng(LOCK["seed"])
    return np.hstack(
        [
            rng.choice(idx, size=(LOCK["bootstrap"], len(idx)))
            for idx in d.groupby(["file", NT]).indices.values()
        ]
    )


def interval(change, indices):
    """Paired mean change and a within-file percentile interval."""
    values = np.asarray(change, dtype=float)
    lo, hi = np.quantile(values[indices].mean(1), [0.025, 0.975])
    return float(values.mean()), float(lo), float(hi)


def wilson(k, n):
    """Descriptive binomial interval for selected reads."""
    z = 1.95996398454
    p = k / n
    mid = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n * n)) / (1 + z**2 / n)
    return max(0.0, mid - half), min(1.0, mid + half)


def split(frame):
    """Report each nominal group, zeros, and the pooled positives."""
    yield "positive", frame[frame[NT] > 0]
    for key, g in frame.groupby(NT):
        yield str(int(key)), g


def holdout_tables(frame, dest):
    """Duration-only, recovery-only and level-only controls on the same cohort."""
    records = []
    paired = []
    levels = [
        "original_duration",
        "veto_duration",
        "original_pa",
        "veto_pa",
        "veto_relative",
    ]
    for name, group in split(frame):
        for part, sub in [
            ("all", group),
            *group.groupby("file"),
            ("no_seed", group[group.n_seed.eq(0)]),
            *group.groupby(
                pd.cut(group.mean_q, [0, 30, 40, np.inf], right=False), observed=True
            ),
        ]:
            if sub.empty:
                continue
            for method in levels:
                accepted = sub[method]
                k = int(accepted.sum())
                lo, hi = wilson(k, len(sub))
                records.append(
                    dict(
                        group=name,
                        subset=str(part),
                        method=method,
                        n=len(sub),
                        matches=k,
                        rate=k / len(sub),
                        lo=lo,
                        hi=hi,
                        no_seed=sub.n_seed.eq(0).sum(),
                        search=sub.rescued.sum(),
                        search_match=(accepted & sub.rescued).sum(),
                        lost=(~accepted & sub.original_duration).sum(),
                        new=(accepted & ~sub.original_duration).sum(),
                        no_timing=sub.timing.ne("ok").sum(),
                    )
                )
        idx = strata_indices(group)
        for method, control in [
            ("veto_duration", "original_duration"),
            ("veto_pa", "original_duration"),
            ("veto_pa", "veto_duration"),
            ("veto_pa", "original_pa"),
            ("veto_relative", "veto_pa"),
        ]:
            diff = group[method].astype(int) - group[control].astype(int)
            delta, lo, hi = interval(100 * diff, idx)
            paired.append(
                dict(
                    group=name,
                    method=method,
                    control=control,
                    n=len(group),
                    gains=diff.gt(0).sum(),
                    losses=diff.lt(0).sum(),
                    delta_pp=delta,
                    lo=lo,
                    hi=hi,
                )
            )
    write(dest / "01_coverage.tsv", records)
    write(dest / "01_paired.tsv", paired)


def main():
    """Seal stage one before any model intervention."""
    started = now()
    src = check_output(Path(sys.argv[1]))
    dest = Path(sys.argv[2]).resolve()
    assert dest.is_relative_to(HERE) and dest != HERE
    dest.mkdir(exist_ok=True)
    d = data(src)
    holdout_tables(d, dest)
    print(d.groupby("file")[["original_duration", "veto_duration", "veto_pa"]].sum())
    print(
        d.groupby(NT)[
            ["original_duration", "veto_duration", "original_pa", "veto_pa", "rescued"]
        ].sum()
    )
    print(d.groupby("file").is_long.sum())
    with (dest / "01.json").open("x") as f:
        json.dump(
            dict(
                start=started,
                end=now(),
                script=digest(__file__),
                holdout=digest(src / "holdout.json"),
                tables={p.name: digest(p) for p in dest.glob("01*.tsv")},
            ),
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()

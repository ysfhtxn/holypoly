"""Timing substitution and numerator decomposition with no per-gap correction."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from collect import ARCHIVE, check_output, now, write
from holdout import HERE
from locked import denominators, digest, fixed_config, read
from position_stats import model_frame
from stats import NT, PRED, metrics
from summaries import interval, split, strata_indices

METHODS = [PRED, "half", "reliable", "fixed"]


def numerator(g, r, s, stride, clamp, s0, sd):
    """Recover the frame sum and alter only the common denominator, in samples/base."""
    raw, half, reliable = denominators(s, sd, s0, clamp)
    total = stride * (g @ r)
    return dict(
        frames=len(g),
        gate=g.mean(),
        rate=(g @ r) / g.sum() if g.sum() > 0 else np.nan,
        mass=total,
        raw=total / raw,
        half=total / half,
        reliable=total / reliable,
        fixed=total / np.clip(s0, *clamp),
    )


def retrieve(src, d):
    """Keep every prediction and error state while reconstructing all valid frames."""
    prov, s0, clamp = fixed_config(ARCHIVE)
    stride = prov["head"]["poly_stride"]
    results = []
    with np.load(src / "frames.npz", allow_pickle=False) as f:
        g, r = f["gate"].astype(float), f["rate"].astype(float)
        cuts = np.r_[0, np.cumsum(f["counts"])]
        ids = f["ids"]
    assert d[PRED].count() == len(ids) and len(g) == len(r) == cuts[-1]
    rows = d.set_index("read_id")
    for i, uid in enumerate(ids):
        sub = slice(cuts[i], cuts[i + 1])
        row = rows.loc[uid]
        assert cuts[i + 1] - cuts[i] == (row.raw_samples + stride - 1) // stride
        results.append(
            dict(
                read_id=uid,
                **numerator(g[sub], r[sub], row.s_local, stride, clamp, s0, row.log_sd),
            )
        )
    full = d.merge(pd.DataFrame(results), how="left", on="read_id", validate="1:1")
    assert full.raw.isna().equals(full[PRED].isna())
    error = (full.raw - full[PRED]).abs().max()
    assert error < 0.001
    return full, s0, error


def groups(frame):
    """Subgroups use frozen evidence only, never individual observed errors."""
    for label, v in split(frame):
        yield label, "all", v
        for key, mask in dict(
            long=v.is_long.eq(True),
            shorter=v.is_long.eq(False),
            evidence=v.veto_pa,
            without_evidence=~v.veto_pa,
        ).items():
            if mask.any():
                yield label, key, v[mask]
        if label in ("0", "positive", "60", "80", "150"):
            eligible = v.anchor_fraction.gt(0)
            for key, mask in dict(
                gap=eligible & v.gap_count.gt(0),
                no_gap=eligible & v.gap_count.eq(0),
                unknown=~eligible,
                long_gap=v.is_long.eq(True) & eligible & v.gap_count.gt(0),
                long_no_gap=v.is_long.eq(True) & eligible & v.gap_count.eq(0),
            ).items():
                if mask.any():
                    yield label, key, v[mask]
            for index, g in v.groupby("file"):
                yield label, f"file{index}", g
            for q, g in v.groupby(
                pd.cut(v.mean_q, [0, 30, 40, np.inf], right=False), observed=True
            ):
                yield label, f"Q{q}", g


def performance(d, dest):
    """Report directional effects, spread and paired intervals without test tuning."""
    results = []
    for label, name, v in groups(d):
        ok = v[v[PRED].notna()]
        if not len(ok):
            continue
        idx = strata_indices(ok)
        for method in METHODS:
            e = ok[method] - ok[NT]
            delta, lo, hi = interval(e.abs() - ok.bias.abs(), idx)
            win, wlo, whi = interval(
                100.0 * e.abs().le(10) - 100.0 * ok.bias.abs().le(10), idx
            )
            results.append(
                dict(
                    group=label,
                    subset=name,
                    method=method,
                    **metrics(v, method),
                    mae_delta=delta,
                    mae_lo=lo,
                    mae_hi=hi,
                    within_delta=win,
                    within_lo=wlo,
                    within_hi=whi,
                    sd_delta=e.std(ddof=0) - ok.bias.std(ddof=0),
                    new_under=(e.lt(-10) & ok.bias.ge(-10)).sum(),
                    new_over=(e.gt(10) & ok.bias.le(10)).sum(),
                    rescued=(e.abs().le(10) & ok.bias.abs().gt(10)).sum(),
                    lost=(e.abs().gt(10) & ok.bias.abs().le(10)).sum(),
                )
            )
    write(dest / "03_performance.tsv", results)


def residualize(df):
    """Remove stratum means. No length or label is used by the forward function."""
    values = np.log(df[["s_local", "frames", "gate", "rate", "mass", "raw"]])
    return values - values.groupby([df.file, df[NT]]).transform("mean")


def decomposition(d, dest):
    """Within file × nominal label, split log length elasticity into exact terms."""
    results = []
    for group, subset, v in groups(d):
        if group == "0" or subset not in [
            "all",
            "long",
            "shorter",
            "gap",
            "no_gap",
            "long_gap",
            "long_no_gap",
            "unknown",
            "evidence",
            "without_evidence",
        ]:
            continue
        ok = v[v.gate.gt(0) & v.raw.gt(0) & v.rate.gt(0)]
        if len(ok) < 15:
            continue
        assert ok.s_local.between(4, 60).all()
        x = residualize(ok)
        for control in (False, True):
            speed = x.s_local.to_numpy()
            frames = x.frames.to_numpy()
            if control:
                speed = speed - frames * (speed @ frames) / (frames @ frames)
            den = speed @ speed
            if den < 1e-9:
                continue
            coefs = {col: float((speed @ x[col].to_numpy()) / den) for col in x.columns}
            assert (
                abs(coefs["gate"] + coefs["rate"] + coefs["frames"] - coefs["mass"])
                < 1e-6
            )
            assert abs(coefs["mass"] - 1 - coefs["raw"]) < 1e-6
            results.append(
                dict(
                    group=group,
                    subset=subset,
                    condition_frames=control,
                    n=len(ok),
                    excluded=len(v) - len(ok),
                    **coefs,
                )
            )
    write(dest / "03_elasticity.tsv", results)


def interaction(src, d, dest, s0):
    """Hold observed perturbed gates fixed and change only the denominator."""
    panel = pd.read_csv(src / "endpoint.tsv", sep="\t")
    sub = panel[panel["shift"].eq(96 / 1.2) & panel.offset.eq(160)].merge(
        d, on="read_id", validate="1:1"
    )
    long = sub[sub.is_long.eq(True)]
    results = []
    for label, v in [
        ("long", long),
        ("long150", long[long[NT].eq(150)]),
        ("shorter", sub[sub.is_long.eq(False)]),
    ]:
        for control in ["reference", "front", "replace"]:
            raw = v.end_nt - v[control + "_nt"]
            idx = strata_indices(v)
            for method in METHODS:
                if method == PRED:
                    ratio = np.ones(len(v))
                elif method == "fixed":
                    ratio = v.s_local / s0
                else:
                    i = 1 if method == "half" else 2
                    ratio = np.array(
                        [
                            r.s_local
                            / denominators(r.s_local, r.log_sd, s0, [4, 60])[i]
                            for r in v.itertuples()
                        ]
                    )
                delta, lo, hi = interval(raw * (ratio - 1), idx)
                results.append(
                    dict(
                        group=label,
                        n=len(v),
                        method=method,
                        control=control,
                        gate_delta=(v.end_gate - v[control + "_gate"]).mean(),
                        nt=(raw * ratio).mean(),
                        nt_change=delta,
                        lo=lo,
                        hi=hi,
                    )
                )
    write(dest / "03_interaction.tsv", results)


def main():
    """Only execute after the saved natural, endpoint and speed replay stages."""
    started = now()
    src = check_output(Path(sys.argv[1]))
    dest = Path(sys.argv[2]).resolve()
    assert dest.is_relative_to(HERE) and dest != HERE
    meta = read(src / "03_probe.json")
    assert (
        meta["stage_two"]
        == digest(src / "02.json")
        == read(dest / "02_stats.json")["source"]
    )
    assert meta["probe"] == digest(src / "speed_probe.tsv")
    probe = pd.read_csv(src / "speed_probe.tsv", sep="\t")
    assert len(probe) == 2 * meta["n"] and probe.groupby("read_id").size().eq(2).all()
    write(
        dest / "03_probe.tsv",
        [
            dict(
                scale=k,
                n=len(v),
                gate_max=v.gate_diff.max(),
                rate_max=v.rate_diff.max(),
                status_changes=v.status_diff.sum(),
                formula_deviation=v.length_diff_nt.max(),
            )
            for k, v in probe.groupby("scale")
        ],
    )
    d, s0, error = retrieve(src, model_frame(src))
    performance(d, dest)
    decomposition(d, dest)
    interaction(src, d, dest, s0)
    with (dest / "03.json").open("x") as f:
        json.dump(
            dict(
                start=started,
                end=now(),
                script=digest(__file__),
                command=[Path(__file__).name, "outputs", dest.name],
                s0=s0,
                input_hash=digest(src / "03_probe.json"),
                formula=digest(HERE.parents[1] / "scripts/locked.py"),
                maximum_reconstruction_error=float(error),
                tables={p.name: digest(p) for p in dest.glob("03*.tsv")},
            ),
            f,
            indent=2,
        )
    print("done", len(d), s0, error)


if __name__ == "__main__":
    main()

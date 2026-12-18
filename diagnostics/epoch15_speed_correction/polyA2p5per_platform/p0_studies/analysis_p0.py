"""Join nominal weak labels only after feature extraction. Export aggregates only."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from collect import SETTINGS, check_output, now, write
from locked import digest, read
from stats import NT, PRED, metrics

HERE = Path(__file__).resolve().parent
CFG = read(HERE / "design.json")
CROP = ["original", *[f"grow{ms}" for ms in CFG["bridges_ms"]], "veto"]


def load_data(src, features):
    """Verify exact cohort, feature, frame and calibration provenance."""
    run = read(features / "run.json")
    old = read(src / "integrals.json")
    assert run["settings"] == CFG and run["epoch"] == 15
    for name in ["features", "thirds"]:
        assert digest(features / (name + ".tsv")) == run[name]
    assert digest(src / "integrals.tsv") == old["integrals"]
    for name in ["evidence.tsv", "predictions.tsv", "forward.json", "collection.json"]:
        assert digest(src / name) == run["hashes"][name]
    original = pd.read_csv(
        src / "integrals.tsv", sep="\t", float_precision="round_trip"
    )
    features_df = pd.read_csv(features / "features.tsv", sep="\t").rename(
        columns={"nt": "mass"}
    )
    d = original.drop(columns=["loose_nt"]).merge(
        features_df, on="read_id", validate="1:1"
    )
    assert len(d) == len(original) == len(features_df) == 2800
    assert (d.label_source == "construct_nominal_weak_supervision").all()
    ref = d.loc[d.file.eq(SETTINGS["calibration"]), "platform_over_speed"].dropna()
    assert np.isclose(ref.quantile(SETTINGS["long_quantile"]), old["threshold"])
    assert np.allclose(d.mass, d.inside_nt, equal_nan=True)
    assert (d.n_seed > 0).equals((d.support_count + d.crossing_count) > 0)
    assert not (d.researched & d.n_seed.gt(0)).any()
    assert ((d.veto_count > 0) == (d.n_seed.gt(0) | d.researched)).all()
    thirds = pd.read_csv(features / "thirds.tsv", sep="\t")
    assert thirds.groupby("read_id").size().eq(3).all()
    sums = thirds.groupby("read_id").nt.sum()
    assert np.allclose(sums, d.set_index("read_id").loc[sums.index, "mass"])
    assert len(sums) == d.mass.count()
    for k, v in [
        ("original", "grow3"),
        ("grow3", "grow8"),
        ("grow8", "grow16"),
        ("original", "veto"),
        ("veto", "grow8"),
    ]:
        assert not (d[k + "_nt"] > d[v + "_nt"] + 1e-6).any()
        assert not (d[k + "_far"] < d[v + "_far"] - 1e-6).any()
    for k in CROP:
        valid = d[k + "_count"].gt(0) & d[PRED].notna()
        assert valid.equals(d[k + "_far"].notna()) and valid.equals(
            d[k + "_nt"].notna()
        )
        assert not (d[k + "_nt"] + d[k + "_far"] > d[PRED] + 1e-3).any()
    assert not (d.strict_nt > d.main_nt + 1e-5).any()
    assert not (d.main_nt > d.loose_nt + 1e-5).any()
    assert np.allclose(d.main_nt + d.other_nt, d.anchored_nt, equal_nan=True)
    d = d[d.file.ne(SETTINGS["calibration"])].copy()
    return d, thirds


def strata(d):
    """Keep identical rules for positives, zeros and the post-hoc breakdowns."""
    u = d.support_count.eq(1)
    long = d.long_platform.eq(True)
    for key, group in [("positive", d[d[NT].gt(0)]), *d.groupby(NT)]:
        for subset, mask in dict(
            all=d.file.notna(),
            unique=u,
            long=long,
            shorter=d.long_platform.eq(False),
            seed=d.n_seed.gt(0),
            missing=d.n_seed.eq(0),
            rescued=d.researched,
        ).items():
            part = group[mask.loc[group.index]]
            if len(part):
                yield str(key), subset, part
    p = d[d[NT].gt(0)]
    for subset, mask in dict(
        long_below150=long & d[NT].lt(150),
        cross_only=d.grade.eq("cross_head"),
        multiple=d.grade.eq("multiple"),
        disjoint=d.n_seed.gt(1),
        far151=d.original_far.gt(10),
        far41=u & d.original_far.gt(10),
        strict=d.accepted,
        risk=u & d.main_gaps.gt(0),
        no_risk=u & d.main_gaps.eq(0) & d.coverage.gt(0),
        unanchored=u & d.coverage.eq(0),
    ).items():
        yield "positive", subset, p[mask.loc[p.index]]


def profiles(d, thirds, dest):
    """Use read medians, not pooled samples. Preserve missing denominators."""
    profile, curves, paired, associations = [], [], [], []
    fields = [
        "ms",
        "s_local",
        "pa",
        "mad_pa",
        "mad",
        "drift",
        "diff_pa",
        "lag1",
        "gate",
        "rate",
        "flux",
        "head_rel_density",
        "rel_density",
        "coverage",
        "anchored_density",
        "gap_cv",
        "max_ms",
        "window_cv",
        "empty",
        "main_fraction",
        "main_nt",
        "main_flux",
        "other_flux",
        "unanchored_nt",
        "mass",
        "head_coverage",
        "head_max_ms",
        "head_mad_pa",
    ]
    for key, subset, v in strata(d):
        if subset not in (
            "unique",
            "long",
            "shorter",
            "long_below150",
            "risk",
            "no_risk",
            "unanchored",
        ):
            continue
        region = dict(group=key, subset=subset)
        base = dict(**region, **metrics(v))
        profile.append(
            dict(
                **base,
                **v[fields].median().to_dict(),
                head_n=v.head_risk.count(),
                head_alert=v.head_risk.gt(0).sum(),
                head_paired_alert=(v.main_gaps.gt(0) & v.head_risk.notna()).sum(),
                anchored_n=v.anchors.ge(2).sum(),
                window_n=v.window_cv.count(),
                main_n=v.main_gaps.gt(0).sum(),
                loose_n=v.loose_gaps.gt(0).sum(),
                strict_n=v.strict_gaps.gt(0).sum(),
                mass_sum=v.mass.sum(),
                alert_mass_sum=v.main_nt.sum(),
                eligible_mass_sum=v.anchored_nt.sum(),
                unanchored_mass_sum=v.unanchored_nt.sum(),
            )
        )
        for part, df in thirds[thirds.read_id.isin(v.read_id)].groupby("part"):
            curves.append(
                dict(
                    **region,
                    n=len(df),
                    part=part,
                    **df.drop(columns=["part", "read_id"]).median().to_dict(),
                )
            )
        for field in ["flux", "gate", "rate"]:
            x = v["main_" + field]
            y = v["other_" + field]
            keep = x.notna() & y.notna()
            if keep.sum():
                paired.append(
                    dict(
                        **region,
                        field=field,
                        n=keep.sum(),
                        gap=x[keep].median(),
                        other=y[keep].median(),
                        paired_median=(x - y).median(),
                        paired_mean=(x - y).mean(),
                        positive=(x > y).sum(),
                    )
                )
        if len(v) >= 10:
            for field in fields:
                pair = v[[field, "bias"]].dropna()
                if len(pair) >= 10 and pair[field].nunique() > 1:
                    associations.append(
                        dict(
                            **region,
                            field=field,
                            n=len(pair),
                            spearman_bias=pair.rank().corr().iloc[0, 1],
                        )
                    )
    for name, rows in [
        ("motion", profile),
        ("thirds", curves),
        ("inside_pairs", paired),
        ("correlation", associations),
    ]:
        write(dest / (name + ".tsv"), rows)


def variants(d):
    """Preserve full regression for unavailable masks, including unseeded cases."""
    values = {PRED: d[PRED]}
    for key in CFG["risk"]:
        for factor in CFG["discount"]:
            code = f"{key}_{round(100 * factor)}"
            values[code] = d[PRED] - factor * d[key + "_nt"].fillna(0)
            values["uniform_" + code] = d[PRED] - factor * (
                d.mass * d[key + "_fraction"]
            ).fillna(0)
    for k in CROP:
        values["guard_" + k] = d[PRED] - d[k + "_far"].fillna(0)
        values["only_" + k] = d[k + "_nt"].fillna(d[PRED])
    return d.assign(**values), list(values)


def simulate(d, methods, dest):
    """Record paired movements across tolerance bands and both signs of error."""
    scenarios = []
    recovery = []
    for key, subset, group in strata(d):
        base = dict(group=key, subset=subset)
        for method in methods:
            error = group[method] - group[NT]
            scenarios.append(
                dict(
                    **base,
                    method=method,
                    changed=(group[method] - group[PRED]).abs().gt(0.001).sum(),
                    new_low=(error.lt(-10) & group.bias.ge(-10)).sum(),
                    within_to_low=(error.lt(-10) & group.bias.abs().le(10)).sum(),
                    over_to_within=(group.bias.gt(10) & error.abs().le(10)).sum(),
                    over_to_low=(group.bias.gt(10) & error.lt(-10)).sum(),
                    **metrics(group, method),
                )
            )
        for k in CROP:
            n = group[k + "_count"]
            far = group[k + "_far"]
            extra = group[k + "_ms"] - group.original_ms
            recovery.append(
                dict(
                    **base,
                    method=k,
                    n=len(group),
                    valid=group[PRED].count(),
                    original=group.n_seed.gt(0).sum(),
                    evidence=n.gt(0).sum(),
                    new=(n.gt(0) & group.n_seed.eq(0)).sum(),
                    merged=n.lt(group.n_seed).sum(),
                    added_gt5ms=(extra * group.fs / 1000)
                    .round()
                    .gt(5 * group.fs / 1000)
                    .sum(),
                    added_ms=extra.sum(),
                    far_evaluable=far.count(),
                    far_gt10=far.gt(10).sum(),
                    far_sum=far.sum(min_count=1),
                    original_sum=group.original_far.sum(min_count=1),
                    added_nt=(group[k + "_nt"] - group.original_nt).sum(min_count=1),
                )
            )
    write(dest / "interventions.tsv", scenarios)
    write(dest / "continuity.tsv", recovery)


def draws(v, rng):
    """Return indices for deterministic within-file and length resampling."""
    return np.hstack(
        [
            rng.choice(group, size=(CFG["bootstrap"], len(group)))
            for group in v.groupby(["file", NT]).indices.values()
        ]
    )


def inference(d, dest):
    """Paired differences use the same read in each bootstrap intervention."""
    rng = np.random.default_rng(CFG["seed"])
    ci = []
    comparison = []
    base = [
        "main_25",
        "main_50",
        "main_100",
        "uniform_main_25",
        "loose_25",
        "strict_25",
        "guard_original",
        "guard_veto",
        "guard_grow8",
        "guard_grow16",
        "only_veto",
    ]
    for key, subset, group in strata(d):
        if key not in ["positive", "0", "150", "60", "80"] or len(group) < 5:
            continue
        group = group[group[PRED].notna()]
        take = draws(group, rng)
        for method, control in [
            *((name, PRED) for name in base),
            ("guard_veto", "guard_original"),
            ("main_25", "uniform_main_25"),
            ("main_50", "uniform_main_50"),
        ]:
            a = (group[method] - group[NT]).abs().to_numpy()
            b = (group[control] - group[NT]).abs().to_numpy()
            record = dict(
                group=key, subset=subset, method=method, control=control, n=len(group)
            )
            for name, change in [
                ("mae", a - b),
                ("within10_pp", 100.0 * (a <= 10) - 100.0 * (b <= 10)),
            ]:
                if not change.any():
                    lower = upper = 0.0
                else:
                    boot = change[take].mean(axis=1)
                    lower, upper = np.quantile(boot, [0.025, 0.975])
                record.update(
                    {name: change.mean(), name + "_lo": lower, name + "_hi": upper}
                )
            ci.append(record)
    sub = d[d[NT].eq(150) & d.support_count.eq(1)]
    long = sub[sub.long_platform.eq(True)]
    short = sub[sub.long_platform.eq(False)]
    x, y = draws(long, rng), draws(short, rng)
    for col in [
        "gate",
        "rate",
        "flux",
        "s_local",
        "rel_density",
        "anchored_density",
        "ms",
        "pa",
        "mad_pa",
        "mad",
        "drift",
        "lag1",
        "max_ms",
        "main_fraction",
        "empty",
    ]:
        a, b = long[col].to_numpy(), short[col].to_numpy()
        boot = np.nanmedian(a[x], axis=1) - np.nanmedian(b[y], axis=1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        comparison.append(
            dict(
                field=col,
                n_long=np.isfinite(a).sum(),
                n_short=np.isfinite(b).sum(),
                long=np.nanmedian(a),
                shorter=np.nanmedian(b),
                delta=np.nanmedian(a) - np.nanmedian(b),
                lo=lo,
                hi=hi,
            )
        )
    write(dest / "paired_ci.tsv", ci)
    write(dest / "within150.tsv", comparison)


def checks(d, dest):
    """Summarize stability by file, quality, and synthetic stress on real fragments."""
    trials = []
    stability = []
    for key, v in [("positive", d[d[NT].gt(0)]), ("0", d[d[NT].eq(0)])]:
        for name, subset in [
            ("all", v),
            ("long", v[v.long_platform.eq(True)]),
            ("shorter", v[v.long_platform.eq(False)]),
        ]:
            for k in [*CFG["bridges_ms"], "veto"]:
                for mode in ("clean", "noise", "step", "short_step"):
                    passed = subset[f"{mode}_{k}"].dropna()
                    if len(passed):
                        trials.append(
                            dict(
                                group=key,
                                subset=name,
                                rule=k,
                                mode=mode,
                                n=len(passed),
                                connected=passed.sum(),
                                fraction=passed.mean(),
                                mean_cover=subset[f"{mode}_frac_{k}"].mean(),
                            )
                        )
        for split, groups in [
            ("file", v.groupby("file")),
            (
                "quality",
                v.groupby(
                    pd.cut(v.mean_q, [0, 30, 40, np.inf], right=False), observed=True
                ),
            ),
        ]:
            for level, g in groups:
                unique = g[g.support_count.eq(1)]
                seeded = g[g.n_seed.gt(0)]
                for method in [
                    PRED,
                    "main_25",
                    "uniform_main_25",
                    "guard_original",
                    "guard_veto",
                ]:
                    stability.append(
                        dict(
                            group=key,
                            split=split,
                            level=str(level),
                            method=method,
                            unique=len(unique),
                            long=unique.long_platform.eq(True).sum(),
                            risk=unique.main_gaps.gt(0).sum(),
                            no_seed=g.n_seed.eq(0).sum(),
                            found=g.researched.sum(),
                            far_before=seeded.original_far.gt(10).sum(),
                            far_after=seeded.veto_far.gt(10).sum(),
                            **metrics(g, method),
                        )
                    )
    write(dest / "challenge.tsv", trials)
    write(dest / "subgroups.tsv", stability)


def main():
    """Regenerate anonymous summary tables under the diagnostic study directory."""
    start = now()
    src, features = [check_output(Path(p)) for p in sys.argv[1:3]]
    dest = Path(sys.argv[3]).resolve()
    assert dest.is_relative_to(HERE) and dest != HERE and not any(dest.glob("*.tsv"))
    dest.mkdir(exist_ok=True)
    raw, thirds = load_data(src, features)
    d, methods = variants(raw)
    profiles(d, thirds, dest)
    simulate(d, methods, dest)
    inference(d, dest)
    checks(d, dest)
    with (dest / "aggregate.json").open("x") as stream:
        json.dump(
            dict(
                command=[Path(sys.argv[0]).name, "../outputs", "outputs", dest.name],
                start=start,
                end=now(),
                config=CFG,
                feature_run=digest(features / "run.json"),
                integrals=digest(src / "integrals.json"),
                analysis=digest(__file__),
                tables={f.name: digest(f) for f in sorted(dest.glob("*.tsv"))},
            ),
            stream,
            indent=2,
        )
    print("done", len(raw), now())


if __name__ == "__main__":
    main()

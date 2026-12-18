"""Aggregate signal evidence and counterfactuals by weak length, file and quality."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from collect import HOME, SETTINGS, check_output, now, write
from locked import digest, read

PRED = "predicted_length_nt"
NT = "nominal_length_nt"


def near_cross(crossings, start, end, fs, head_ms, tail_ms=5):
    """Audit a single slightly crossing support interval without changing its edges."""
    return (
        len(crossings) == 1
        and 0 < (start - crossings[0][0]) * 1000 / fs <= head_ms
        and 0 <= (end - crossings[0][1]) * 1000 / fs <= tail_ms
    )


def levels(d):
    """Build blind tiers before consulting targets, predictions or timing."""
    single = d.support_count.eq(1)
    only_cross = d.grade.eq("cross_head")
    stable = single & d.stable
    strong = (
        stable & d.crossing_count.eq(0) & d.endpoint.isin(["two_sided", "edge_unknown"])
    )
    primary = d.accepted
    assert (strong & d.head_gap_ms.le(10)).equals(primary)
    masks = dict(
        all=d.file.notna(),
        unique=single,
        stable=stable,
        primary=primary,
        other_unique=single & ~primary,
        unstable=single & ~stable,
        competing=single & d.crossing_count.gt(0),
        no_competitor=single & d.crossing_count.eq(0),
        late_start=single & d.head_gap_ms.gt(10),
        multiple=d.grade.eq("multiple"),
        cross_only=only_cross,
        no_support=d.grade.isin(["weak", "absent", "uninformative"]),
        edge=single & d.endpoint.eq("edge_unknown"),
        two_sided=single & d.endpoint.eq("two_sided"),
        weak_right=single & d.endpoint.eq("weak_right"),
        strict5=strong & d.head_gap_ms.le(5),
        strict20=strong & d.head_gap_ms.le(20),
    )
    for gap in (2, 5, 10):
        overlap = only_cross & pd.Series(
            [
                near_cross(json.loads(r.crossings), r.start, r.end, r.fs, gap)
                if r.grade == "cross_head"
                else False
                for r in d.itertuples()
            ],
            index=d.index,
        )
        masks[f"cross{gap}"] = overlap
        masks[f"extended{gap}"] = overlap | primary
    masks["other_cross"] = only_cross & ~masks["cross5"]
    return masks


def metrics(g, col=PRED):
    """Use weak-label errors only on available predictions. Record all denominators."""
    ok = g[g[col].notna()]
    if len(ok) == 0:
        return dict(n=len(g), valid=0, missing=len(g))
    y = ok[col]
    target = ok[NT]
    e = y - target
    a = abs(e)
    return dict(
        n=len(g),
        valid=len(ok),
        missing=len(g) - len(ok),
        mae=a.mean(),
        median_ae=a.median(),
        rmse=np.sqrt((e**2).mean()),
        bias=e.mean(),
        within1=a.le(1).mean(),
        within5=a.le(5).mean(),
        within10=a.le(10).mean(),
        over=e.gt(10).sum(),
        under=e.lt(-10).sum(),
        p95_ae=a.quantile(0.95),
        sd=e.std(ddof=0),
        median=y.median(),
        iqr=y.quantile(0.75) - y.quantile(0.25),
        s=ok.s_local.median(),
    )


def split_groups(d):
    """Report 0 separately, positives and individual nominal weak labels."""
    yield "positive", d[d[NT].gt(0)]
    for n, g in d.groupby(NT):
        yield str(int(n)), g


def summarize(d, masks):
    """Keep all grades and separate detection, 0 nt and timing coverage."""
    rows = []
    for group, g in split_groups(d):
        for name, mask in masks.items():
            selected = g.loc[mask.loc[g.index]]
            rows.append(
                dict(
                    group=group,
                    tier=name,
                    coverage=len(selected) / len(g),
                    **metrics(selected),
                )
            )
    return rows


def bootstrap(d, masks, rng):
    """Resample within file × weak length then recompute pooled means per length."""
    fields = ("mae", "bias", "within10", "over_rate")
    nboot = SETTINGS["bootstrap"]
    estimates = {}
    names = [
        "all",
        "unique",
        "primary",
        "other_unique",
        "stable",
        "legacy",
        "cross5",
        "extended5",
        "no_competitor",
        "competing",
        "strict5",
        "strict20",
        "extended2",
        "extended10",
    ]
    for n, g in d[d[NT].gt(0) & d[PRED].notna()].groupby(NT):
        weights = np.zeros((nboot + 1, len(g)), dtype=float)
        weights[0] = 1
        for file in g.file.unique():
            positions = np.flatnonzero(g.file.eq(file).to_numpy())
            draws = rng.integers(len(positions), size=(nboot, len(positions)))
            weights[1:, positions] = np.array(
                [np.bincount(row, minlength=len(positions)) for row in draws]
            )
        e = g.bias.to_numpy()
        vals = np.column_stack([abs(e), e, abs(e) <= 10, e > 10])
        for name in names:
            mask = masks[name].loc[g.index].to_numpy(dtype=float)
            denom = weights @ mask
            ratios = np.full((nboot + 1, len(fields)), np.nan)
            np.divide(
                weights @ (vals * mask[:, None]),
                denom[:, None],
                out=ratios,
                where=denom[:, None] > 0,
            )
            estimates[name, n] = ratios
    out = []
    for n in [*SETTINGS["lengths"][1:], "macro"]:
        parts = {
            name: np.mean(
                [
                    estimates[name, k]
                    for k in (SETTINGS["lengths"][1:] if n == "macro" else [n])
                ],
                axis=0,
            )
            for name in names
        }
        for first, second in [
            ("primary", "all"),
            ("primary", "unique"),
            ("primary", "other_unique"),
            ("extended5", "all"),
            ("extended5", "primary"),
            ("legacy", "primary"),
            ("cross5", "primary"),
        ]:
            parts[first + "-" + second] = parts[first] - parts[second]
        for name, values in parts.items():
            valid = values[1:][np.isfinite(values[1:, 0])]
            for j, field in enumerate(fields):
                lo, hi = (
                    np.percentile(valid[:, j], [2.5, 97.5])
                    if len(valid)
                    else [np.nan, np.nan]
                )
                out.append(
                    dict(
                        group=n,
                        tier=name,
                        field=field,
                        estimate=values[0, j],
                        lo=lo,
                        hi=hi,
                        draws=len(valid),
                    )
                )
    return out


def integration(g):
    """Describe the distribution of inside and outside contributions."""
    result = dict(
        n=len(g),
        over=g.bias.gt(10).sum(),
        under=g.bias.lt(-10).sum(),
        inside_over=(g.inside_nt - g[NT]).gt(10).sum(),
        outside_gt10=g.outside_nt.gt(10).sum(),
        far5_gt10=g.far_5ms.gt(10).sum(),
        far10_gt10=g.far_10ms.gt(10).sum(),
        before_gt10=g.before_nt.gt(10).sum(),
        after_gt10=g.after_nt.gt(10).sum(),
        outside_mean=g.outside_nt.mean(),
        outside_p90=g.outside_nt.quantile(0.9),
        gate_active=g.gate_left.notna().sum(),
        unstable=(~g.stable).sum(),
        competing=g.crossing_count.gt(0).sum(),
        unknown=g.endpoint.eq("edge_unknown").sum(),
        overlap_steps=g.largest_move_gap_fraction.gt(0.5).sum(),
    )
    for col in [
        "before_nt",
        "after_nt",
        "outside_nt",
        "far_5ms",
        "far_10ms",
        "inside_nt",
        "platform_ms",
        "platform_over_speed",
        "raw_over_speed",
        "gate_left_delta_ms",
        "gate_right_delta_ms",
        "gate_mean",
        "rate_mean",
        "largest_move_gap_fraction",
        "called_steps",
        "s_local",
    ]:
        result[col] = g[col].median()
    return result


def contributions(d, masks, rng):
    """Reallocate the fixed integral without rerunning on a different input."""
    breakdown = []
    tests = []
    u = d.loc[masks["unique"] & d[PRED].notna()]
    for group, g in split_groups(u):
        if group == "0":
            subsets = {"total": g}
        else:
            subsets = dict(
                total=g,
                over=g[g.bias > 10],
                within=g[abs(g.bias) <= 10],
                under=g[g.bias < -10],
                long=g[g.long_platform.eq(True)],
                shorter=g[g.long_platform.eq(False)],
                primary=g[g.accepted],
                review=g[~g.accepted],
                competing=g[g.crossing_count.gt(0)],
                no_competitor=g[g.crossing_count.eq(0)],
            )
        for subset, sub in subsets.items():
            if not len(sub):
                continue
            breakdown.append(dict(group=group, subset=subset, **integration(sub)))
            if subset not in (
                "total",
                "long",
                "primary",
                "review",
                "competing",
                "no_competitor",
            ):
                continue
            for col in (PRED, "inside_nt", "keep_5ms", "keep_10ms"):
                err = sub[col] - sub[NT]
                delta = (abs(err) - abs(sub.bias)).to_numpy()
                change = err.abs().le(10).astype(int) - sub.bias.abs().le(10).astype(
                    int
                )
                lo = hi = np.nan
                if subset == "total":
                    draw = np.zeros(SETTINGS["bootstrap"])
                    for ind in sub.groupby(["file", NT]).indices.values():
                        draw += rng.choice(delta[ind], (len(draw), len(ind))).sum(
                            axis=1
                        )
                    lo, hi = np.percentile(draw / len(sub), [2.5, 97.5])
                tests.append(
                    dict(
                        group=group,
                        subset=subset,
                        method=col,
                        delta_mae=delta.mean(),
                        lo=lo,
                        hi=hi,
                        delta_within10=change.mean(),
                        new_under=((err < -10) & (sub.bias >= -10)).sum(),
                        rescued_over=((sub.bias > 10) & err.abs().le(10)).sum(),
                        **metrics(sub, col),
                    )
                )
    return breakdown, tests


def main():
    """Write aggregate tables to the report folder. Never export raw UUIDs."""
    out = check_output(Path(sys.argv[1]))
    report = Path(sys.argv[2])
    report.mkdir()
    start = now()
    cfg = read(out / "integrals.json")
    assert digest(out / "integrals.tsv") == cfg["integrals"]
    data = pd.read_csv(out / "integrals.tsv", sep="\t", float_precision="round_trip")
    d = data[data.file.ne(SETTINGS["calibration"])].copy()
    assert (
        d.read_id.is_unique
        and d.label_source.eq("construct_nominal_weak_supervision").all()
    )
    assert (d.groupby(["file", NT]).size() == SETTINGS["per_group"]).all()
    masks = levels(d)
    masks.update(
        legacy=d.legacy_prior.eq(True),
        long=d.long_platform.eq(True),
        high_outside=d.outside_nt.gt(10),
        far10=d.far_10ms.gt(10),
    )
    rng = np.random.default_rng(SETTINGS["seed"])
    rows = summarize(d, masks)
    macro = bootstrap(d, masks, rng)
    files = [
        dict(file=file, **x)
        for file, part in d.groupby("file")
        for x in summarize(part, masks)
    ]
    quality = []
    pos = d[d[NT].gt(0)]
    for q, sub in pos.groupby(
        pd.cut(pos.mean_q, [0, 30, 40, 45, np.inf], right=False), observed=True
    ):
        for name in ("all", "primary", "extended5", "unique"):
            group = sub[masks[name].loc[sub.index]]
            quality.append(
                dict(
                    q=str(q),
                    tier=name,
                    coverage=len(group) / len(sub),
                    **metrics(group),
                )
            )
    boundary = []
    for name, mask in masks.items():
        group = pos.loc[mask.loc[pos.index]]
        v = group[group[PRED].notna()]
        g = v[v.gate_left.notna() & v.support_count.eq(1)]
        shifts = v[["tight_shift_ms", "loose_shift_ms"]].max(axis=1)
        boundary.append(
            dict(
                tier=name,
                n=len(group),
                valid=len(v),
                crossings=group.crossing_count.gt(0).sum(),
                median_cross_ms=group.cross_depth_ms.median(),
                single_cross=group.crossing_count.eq(1).sum(),
                cross_le5=group.cross_depth_ms.le(5).sum(),
                right_unknown=group.endpoint.eq("edge_unknown").sum(),
                tight_not_unique=group.tight_count.notna().sum()
                - group.tight_count.eq(1).sum(),
                loose_not_unique=group.loose_count.notna().sum()
                - group.loose_count.eq(1).sum(),
                any_shift=shifts.notna().sum(),
                shift_gt5=shifts.gt(5).sum(),
                gate_n=len(g),
                gate_left_gt5=g.gate_left_delta_ms.abs().gt(5).sum(),
                gate_right_gt5=g.gate_right_delta_ms.abs().gt(5).sum(),
                gate_any_gt5=(
                    g.gate_left_delta_ms.abs().gt(5) | g.gate_right_delta_ms.abs().gt(5)
                ).sum(),
                multi_gate=v.gate_runs.gt(1).sum(),
                union_outside_gt10=v.outside_union.gt(10).sum(),
                median_union_outside=v.outside_union.median(),
            )
        )
    detail, whatif = contributions(d, masks, rng)
    for key, table in [
        ("metrics", rows),
        ("standardized", macro),
        ("files", files),
        ("quality", quality),
        ("boundaries", boundary),
        ("contributions", detail),
        ("counterfactuals", whatif),
    ]:
        write(report / (key + ".tsv"), table)
    info = dict(
        start=start,
        end=now(),
        hash=digest(__file__),
        settings=digest(HOME / "settings.json"),
        details=cfg["integrals"],
        threshold=cfg["threshold"],
        positive=len(pos),
        calibration=cfg["calibration_n"],
        counts=d.grade.value_counts().to_dict(),
        timing=d.timing.value_counts().to_dict(),
        primary=int(pos.accepted.sum()),
        extended=int(masks["extended5"].loc[pos.index].sum()),
    )
    with (report / "summary.json").open("x") as f:
        json.dump(info, f, indent=2)
    print(info)


if __name__ == "__main__":
    main()

"""Post-hoc sensitivity to label mixture and nearly zero predicted integrals."""

import json
import sys
from pathlib import Path

from collect import check_output, now, write
from coupling import METHODS, residualize, retrieve
from holdout import HERE
from locked import digest
from position_stats import model_frame
from stats import NT, PRED, metrics
from summaries import interval, strata_indices


def main():
    """Keep this exploration separate from the prespecified contrasts."""
    start = now()
    src = check_output(Path(sys.argv[1]))
    dest = Path(sys.argv[2]).resolve()
    assert dest.is_relative_to(HERE) and dest != HERE
    all_reads, _, _ = retrieve(src, model_frame(src))
    d = all_reads[all_reads[NT].gt(0) & all_reads.raw.notna()].copy()
    estimates = []
    for group, v in [
        ("positive", d),
        ("below150", d[d[NT].lt(150)]),
        ("long", d[d.is_long.eq(True)]),
        ("150long", d[d.is_long.eq(True) & d[NT].eq(150)]),
    ]:
        for cutoff in [0, 0.01, 1, 5]:
            subset = v[v.raw.gt(cutoff)]
            x = residualize(subset)
            slopes = x.cov().s_local / x.s_local.var()
            estimates.append(
                dict(group=group, cutoff=cutoff, n=len(subset), **slopes.to_dict())
            )
    write(dest / "03_log_sensitivity.tsv", estimates)
    result = []
    for key, v in [("below150", d[d[NT].lt(150)]), ("positive", d)]:
        take = strata_indices(v)
        for method in METHODS:
            for scope in ["all", "long_only"]:
                y = (
                    v[method]
                    if scope == "all"
                    else v[method].where(v.is_long.eq(True), v[PRED])
                )
                e = y - v[NT]
                delta, lo, hi = interval(e.abs() - v.bias.abs(), take)
                change, lower, upper = interval(
                    100.0 * e.abs().le(10) - 100.0 * v.bias.abs().le(10), take
                )
                result.append(
                    dict(
                        group=key,
                        scope=scope,
                        method=method,
                        delta=delta,
                        lo=lo,
                        hi=hi,
                        change_pp=change,
                        pp_lo=lower,
                        pp_hi=upper,
                        **metrics(v.assign(scenario=y), "scenario"),
                    )
                )
    write(dest / "03_mixture.tsv", result)
    qc = []
    for name, v in [("0", all_reads[all_reads[NT].eq(0)]), ("positive", d)]:
        for level, g in v.groupby("veto_pa"):
            qc.append(
                dict(
                    group=name,
                    veto_pa=level,
                    model_present=g.shared_status.eq("poly_present").sum(),
                    model_zero=g.shared_status.eq("zero_nt").sum(),
                    **metrics(g),
                )
            )
    write(dest / "03_status.tsv", qc)
    with (dest / "sensitivity.json").open("x") as f:
        json.dump(
            dict(
                start=start,
                end=now(),
                script=digest(__file__),
                source=digest(dest / "03.json"),
                tables={
                    s: digest(dest / s)
                    for s in [
                        "03_log_sensitivity.tsv",
                        "03_mixture.tsv",
                        "03_status.tsv",
                    ]
                },
            ),
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()

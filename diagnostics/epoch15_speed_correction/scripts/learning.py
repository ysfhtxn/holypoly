"""Separate extra optimization, inference changes and training changes."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from analysis import groups, save, table
from compare import METHODS, NBOOT, summarize
from locked import digest, read
from transfer import SEED, now


def delta_stats(y, base, target):
    """Diagnostic paired changes on a common inference denominator."""
    err = y - target
    old = base - target
    return dict(
        mae=np.abs(err) - np.abs(old),
        bias=y - base,
        within10=(abs(err) <= 10) * 1.0 - (abs(old) <= 10),
    )


def paired_draws(changes, rng):
    """Average within read across orders before resampling unique reads."""
    data = np.stack(changes)
    means = data.mean(axis=0)
    select = rng.integers(len(means), size=(NBOOT, len(means)))
    lo, hi = np.percentile(means[select].mean(axis=1), [2.5, 97.5])
    return dict(
        delta=means.mean(), lo=lo, hi=hi, first=data[0].mean(), second=data[1].mean()
    )


def main():
    """Compare each correction with matched retraining and no additional updates."""
    out = Path(sys.argv[1])
    config = read(out / "training.json")
    seeds = config["seeds"]
    assert len(seeds) == 2 and all(
        config["replay_max_nt_" + src] < 0.001 for src in ("A", "B")
    )
    epochs = table(out / "epochs.tsv")
    assert (
        len(epochs) == 12
        and epochs.groupby(["seed", "epoch"]).order_sha.nunique().eq(1).all()
    )
    assert epochs.groupby(["seed", "arm"]).step.max().eq(112).all()
    assert epochs[["gate_proj.weight", "rate_proj.weight"]].gt(0).all().all()
    assert epochs.b_exit.eq(0).all()
    baseline = table(out / "baseline.tsv")
    frames = {
        (seed, arm): table(out / f"{seed}_{arm}.tsv")
        for seed in seeds
        for arm in METHODS
    }
    assert all(df.read_id.equals(baseline.read_id) for df in frames.values())
    metrics = []
    for (seed, arm), data in [((0, "epoch15"), baseline), *frames.items()]:
        assert data.read_id.is_unique and len(data) == 504
        for src, part in data.groupby("source"):
            for group, sub in groups(part):
                target_status = sub.nominal_length_nt.eq(0).astype(int)
                status_match = (sub.status == target_status).mean()
                for m in METHODS:
                    metrics.append(
                        dict(
                            source=src,
                            seed=seed,
                            arm=arm,
                            status_match=status_match,
                            **summarize(group, m, sub),
                        )
                    )
    contrasts = []
    mechanisms = []
    rng = np.random.default_rng(SEED)
    for src, part in baseline.groupby("source"):
        positive = part.loc[part.nominal_length_nt.gt(0)]
        extra = [
            ("speed_" + str(i + 1), g)
            for i, g in positive.groupby(
                pd.qcut(positive.s_local.rank(method="first"), 4, labels=False)
            )
        ]
        for group, sub in [*groups(part), *extra]:
            ids = sub.index
            target = sub.nominal_length_nt.to_numpy()
            for arm in METHODS[1:]:
                for contrast in (
                    "training",
                    "vs_posthoc",
                    "total",
                    "posthoc_only",
                    "extra_steps",
                ):
                    changes = []
                    for seed in seeds:
                        trained = frames[seed, arm].loc[ids]
                        control = frames[seed, "original"].loc[ids]
                        y, base = {
                            "training": (trained[arm], control[arm]),
                            "vs_posthoc": (trained[arm], sub[arm]),
                            "total": (trained[arm], control.original),
                            "posthoc_only": (sub[arm], sub.original),
                            "extra_steps": (control[arm], sub[arm]),
                        }[contrast]
                        changes.append(
                            delta_stats(y.to_numpy(), base.to_numpy(), target)
                        )
                    for field in ("mae", "within10", "bias"):
                        contrasts.append(
                            dict(
                                source=src,
                                group=group,
                                n=len(ids),
                                arm=arm,
                                contrast=contrast,
                                field=field,
                                **paired_draws([v[field] for v in changes], rng),
                            )
                        )
                for seed in seeds:
                    corr = frames[seed, arm].loc[ids]
                    ctrl = frames[seed, "original"].loc[ids]
                    gate = corr[arm + "_gate_change"]
                    rate = corr[arm + "_rate_change"]
                    diff = corr[arm] - ctrl[arm]
                    assert np.max(np.abs(gate + rate - diff)) < 0.001
                    mechanisms.append(
                        dict(
                            source=src,
                            group=group,
                            seed=seed,
                            arm=arm,
                            n=len(ids),
                            median_s=sub.s_local.median(),
                            gate_delta=gate.mean(),
                            rate_delta=rate.mean(),
                            abs_gate=gate.abs().mean(),
                            abs_rate=rate.abs().mean(),
                            net=diff.mean(),
                            gate_mean=corr.gate_mean.mean(),
                            gate_mean_ctrl=ctrl.gate_mean.mean(),
                            rate_mean=corr.rate_mean.mean(),
                            rate_mean_ctrl=ctrl.rate_mean.mean(),
                            gate_sat=(corr.gate_high + corr.gate_low).mean(),
                            rate_sat=(corr.rate_high + corr.rate_low).mean(),
                            gate_sat_ctrl=(ctrl.gate_high + ctrl.gate_low).mean(),
                            rate_sat_ctrl=(ctrl.rate_high + ctrl.rate_low).mean(),
                            smaller_error=(
                                abs(corr[arm] - target) < abs(ctrl[arm] - target)
                            ).mean(),
                            alpha=corr.alpha.iloc[0],
                            alpha_ctrl=ctrl.alpha.iloc[0],
                        )
                    )
    save(out, "evaluation", metrics)
    save(out, "contrasts", contrasts)
    save(out, "mechanisms", mechanisms)
    print(
        pd.DataFrame(contrasts)
        .query("group=='positive' and contrast=='training'")
        .round(4)
        .to_string(index=False)
    )
    with (out / "analysis.json").open("x") as f:
        json.dump(
            dict(
                finish=now(),
                script=digest(__file__),
                inputs={p.name: digest(p) for p in out.glob("*.tsv")},
                command=sys.argv,
                draws=NBOOT,
                seed=SEED,
            ),
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()

"""Fixed-endpoint contrasts with separate raw and early-zero nominal agreement."""

import numpy as np
import pandas as pd
from cohort import NT, check
from d_metrics import ARMS, describe
from measures import save_table

BETAS = (0.025, 0.05, 0.10)
MODES = {"global": "global", "local": "local", "nearest": "local_nearest"}


def check_sampling(audit, cap, steps, batch):
    """Require both actual sampling histories to respect the endpoint cap."""
    for name, width in (("length_train", batch), ("sequence_train", 1)):
        part = audit[name]
        counts = part["counts"]
        check(
            sum(counts.values()) == part["n"] == steps * width
            and all(0 <= int(nt) <= cap for nt in counts),
            f"invalid {name} count or length above {cap} nt",
        )


def key(base, mode, beta):
    """Give each independently trained projection one unambiguous name."""
    return f"{base}_{mode}_b{round(1000 * beta):03d}"


def design(stages):
    """Share the beta=0.10 controls and use the identical sweep at both caps."""
    groups, arms = {}, {}
    for stage in stages:
        base = "d10" if stage == "p5" else "d4"
        modes = {
            "p0": (),
            "p1": ("global",),
            "p2": ("local",),
            "p3": ("local", "nearest"),
        }.get(stage, tuple(MODES))
        betas = BETAS if stage in ("p4", "p5") else (BETAS[-1],)
        tags = [base]
        for mode in modes:
            for beta in betas:
                tag = key(base, mode, beta)
                tags.append(tag)
                arms[tag] = dict(
                    base=base,
                    mode=MODES[mode],
                    rate_beta=beta,
                    fixed_gate=True,
                    **{
                        k: ARMS[base][k]
                        for k in ("stream", "cap_nt", "zero_nt_length_weight")
                    },
                )
        groups[stage] = tags
    return groups, arms


def transitions(rows, ref):
    """Split long-read ±10 nt gains and losses by direction, retaining failures."""
    records = []
    for name, mask in (
        ("positive", rows[NT].gt(0)),
        ("nt_150", rows[NT].eq(150)),
        ("prior_short", rows.focus),
    ):
        if not mask.any():
            continue
        part = rows[mask]
        old = ref.loc[part.index, "combined_nt"] - part[NT]
        new = part.combined_nt - part[NT]
        before, after = old.abs().le(10), new.abs().le(10)
        bound = part.constant_rate_nt * part.rate_beta
        records.append(
            dict(
                group=name,
                n=len(part),
                failures=new.isna().sum(),
                recovered_low=(old.lt(-10) & after).sum(),
                recovered_high=(old.gt(10) & after).sum(),
                lost_low=(before & new.lt(-10)).sum(),
                lost_high=(before & new.gt(10)).sum(),
                mean_rate_nt=part.rate_correction_nt.mean(),
                negative_rate_n=part.rate_correction_nt.lt(0).sum(),
                rate_span_median=part.rate_span.median(),
                below_even_at_max=(part.constant_rate_nt + bound < part[NT] - 10).sum(),
                above_even_at_min=(part.constant_rate_nt - bound > part[NT] + 10).sum(),
            )
        )
    return pd.DataFrame(records)


def publish(job, scores):
    """Compare variants to the same frozen endpoint within each cap."""
    overview, changes = [], []
    for stage, tags in job.groups.items():
        base = tags[0]
        ref = scores[base]
        pairs = [(tag, base) for tag in tags]
        if stage == "p3":
            pairs.append((tags[2], tags[1]))
        if stage in ("p4", "p5"):
            for beta in BETAS:
                pairs.extend(
                    [
                        (key(base, a, beta), key(base, b, beta))
                        for a, b in (("local", "global"), ("nearest", "local"))
                    ]
                )
        summary = []
        for tag, other in pairs:
            rows = scores[tag]
            check(
                rows.index.equals(ref.index)
                and rows[
                    ["s_used", "alpha", "gate_sum", "status", "shared_status"]
                ].equals(
                    ref[["s_used", "alpha", "gate_sum", "status", "shared_status"]]
                ),
                "frozen readout changed",
            )
            stats = describe(rows, scores[other]).assign(
                stage=stage,
                model=tag,
                reference=other,
                base=base,
                beta=rows.rate_beta.iloc[0],
                mode_rate=rows.rate_mode.iloc[0],
                smoke=job.smoke,
                cap_nt=rows.cap_nt.iloc[0],
                steps=rows.rate_steps.iloc[0],
            )
            stats["net10"] = stats.gained10 - stats.lost10
            stats["hits10"] = np.rint(stats.within10 * stats.n).astype(int)
            summary.append(stats)
            if other == base:
                changes.append(
                    transitions(rows, ref).assign(stage=stage, model=tag, base=base)
                )
        table = pd.concat(summary, ignore_index=True)
        reads = pd.concat([scores[k] for k in tags]).reset_index()
        save_table(table, job.out / f"{stage}_summary.tsv")
        save_table(reads, job.out / f"{stage}_reads.tsv")
        overview.append(table)
    complete = pd.concat(overview, ignore_index=True)
    short = complete.loc[
        complete["mode"].eq("early_zero")
        & complete.group.isin(["positive", "nt_150", "nt_0", "prior_short"])
        & complete.reference.eq(complete.base)
    ].drop_duplicates(["model", "group"])
    save_table(complete, job.out / "comparison.tsv")
    save_table(short, job.out / "overview.tsv")
    save_table(pd.concat(changes, ignore_index=True), job.out / "transitions.tsv")
    print(
        short[short.group.isin(["positive", "nt_150"])][
            [
                "model",
                "group",
                "n",
                "hits10",
                "net10",
                "nominal_mae",
                "nominal_bias",
                "failures",
            ]
        ].to_string(index=False)
    )

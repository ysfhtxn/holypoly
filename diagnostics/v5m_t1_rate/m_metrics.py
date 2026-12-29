"""Matched V5-M readouts and held-file bias control. Nominal labels only."""

import numpy as np
import pandas as pd
from cohort import FILE, NT, check
from d_metrics import describe
from measures import save_table


def bias_control(rows, cap, smoke=False):
    """Fit one additive offset on other files' nonfailed, in-cap positive reads."""
    check(rows[FILE].notna().all() and rows.index.is_unique, "invalid file folds")
    residual = rows[NT] - rows.predicted_nt
    allowed = rows[NT].between(1, cap) & rows.shared_status.ne("failure")
    parts = []
    for file, held in rows.groupby(FILE):
        fit = allowed & rows[FILE].ne(file)
        check(fit.any() or smoke, "empty file-held calibration")
        offset = residual[fit].mean() if fit.any() else 0.0
        estimate = (held.predicted_nt + offset).clip(lower=0)
        parts.append(
            held.assign(
                model=held.model + "_bias",
                bias_fit_n=int(fit.sum()),
                bias_fit_max_nt=rows.loc[fit, NT].max(),
                bias_offset_nt=offset,
                predicted_nt=estimate,
                combined_nt=estimate.mask(held.status.eq("zero_nt"), 0).mask(
                    held.status.eq("failure")
                ),
            )
        )
    return pd.concat(parts).loc[rows.index]


def compare_gate(native, fixed, reference_gate, fixed_gate):
    """Check all valid frames, including partially covered final frames."""
    check(
        native.index.equals(fixed.index)
        and native.valid_frames.equals(fixed.valid_frames)
        and native.alpha.equals(fixed.alpha)
        and native.s_used.equals(fixed.s_used)
        and native.shared_status.equals(fixed.shared_status)
        and native.status.equals(fixed.status)
        and reference_gate.shape
        == fixed_gate.shape
        == (int(native.valid_frames.sum()),),
        "P4 fixed conditions changed",
    )
    delta = np.abs(reference_gate - fixed_gate)
    offsets = np.r_[0, native.valid_frames.to_numpy(np.int64).cumsum()[:-1]]
    check(delta.max() <= 1e-6, "P4 Gate drift")
    return fixed.assign(max_frame_gate_delta=np.maximum.reduceat(delta, offsets))


def publish(job, scores):
    """Compare each intervention with its matched baseline and adjacent controls."""
    tables = []
    for stage in job.stages:
        tags = list(job.groups[stage])
        base = tags[0]
        pairs = [(tag, base) for tag in tags]
        if stage in ("p0", "p5"):
            bias = base + "_bias"
            scores[bias] = bias_control(
                scores[base], job.arms[base]["cap_nt"], job.smoke
            )
            tags.append(bias)
            pairs.append((bias, base))
        if stage == "p1" and "d4_bias" in scores:
            pairs.append(("global", "d4_bias"))
        if stage == "p2" and "global" in scores:
            pairs.append(("local", "global"))
        if stage == "p3":
            pairs.append(("nearest", "local"))
        if stage == "p5":
            pairs.append(("nearest100", "local100"))
            for tag, other in (
                ("d10", "d4"),
                ("local100", "local"),
                ("nearest100", "nearest"),
            ):
                if other in scores:
                    pairs.append((tag, other))
        data = pd.concat([scores[k] for k in tags]).reset_index()
        save_table(data, job.out / f"{stage}_reads.tsv")
        stats = pd.concat(
            [
                describe(scores[tag], scores[ref]).assign(
                    stage=stage,
                    model=tag,
                    reference=ref,
                    steps=job.steps,
                    cap_nt=scores[tag].cap_nt.iloc[0],
                    smoke=job.smoke,
                )
                for tag, ref in pairs
            ],
            ignore_index=True,
        )
        stats["net10"] = stats.gained10 - stats.lost10
        stats["hits10"] = (stats.within10 * stats.n).round().astype(int)
        save_table(stats, job.out / f"{stage}_summary.tsv")
        tables.append(stats)
    summary = pd.concat(tables, ignore_index=True)
    save_table(summary, job.out / "comparison.tsv")
    short = summary.loc[
        summary["mode"].eq("early_zero")
        & summary.group.isin(["positive", "nt_150", "nt_0"])
    ]
    save_table(short, job.out / "overview.tsv")
    print(
        short.loc[
            short.group.ne("nt_0"),
            [
                "stage",
                "model",
                "reference",
                "group",
                "n",
                "failures",
                "hits10",
                "net10",
                "nominal_mae",
                "nominal_bias",
            ],
        ].to_string(index=False)
    )

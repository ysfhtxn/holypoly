"""D4 versus D10 and an additive decomposition of nominal deviation."""

from itertools import product

import numpy as np
import pandas as pd
from cohort import FILE, NT, check
from g_metrics import GRID, ID
from i_speed import scored, summarize
from j_folds import LONG
from k_pairs import FRAME, contrasts
from k_pairs import summarize as paired_summary
from paired import contributions

KEYS = ["model", "readout"]
BASE = [
    FILE,
    NT,
    "quality_tier",
    "speed_reliability",
    "model",
    "status",
    "early_status",
    "shared_status",
    "failure",
    "failure_reason",
    FRAME,
    "gate_sum",
    "alpha",
    "s_used",
    "predicted_nt",
    "combined_nt",
]
EFFECTS = ["speed_nt", "gate_nt", "alpha_nt"]
TERMS = ["duration_bias_nt", "frame_rounding_nt", *EFFECTS]


def cohorts(frame):
    """Keep pooled and matched estimates distinct on the same weak nominal grid."""
    long = frame[FRAME].ge(LONG)
    groups = {
        "all": frame,
        "positive": frame[frame[NT] > 0],
        "in_cap": frame[frame[NT].between(1, 100)],
        "nominal_150": frame[frame[NT].eq(150)],
        "zero": frame[frame[NT].eq(0)],
        "long_20_100": frame[long & frame[NT].between(20, 100)],
        "long_150": frame[long & frame[NT].eq(150)],
    }
    for n in (100, 150):
        groups[f"matched_{n}"] = frame[frame[NT].eq(n) & frame.matched]
    return pd.concat(
        [v.assign(cohort=k) for k, v in groups.items() if len(v)], ignore_index=True
    )


def holdout(job):
    """Compare raw regressions and early-zero outputs at the two training caps."""
    items = []
    for tag, rows in job.refs.items():
        for method, col in (("raw", "predicted_nt"), ("early", "combined_nt")):
            base = job.refs["d4"]
            reference = base[col].mask(base.failure)
            frame = rows[BASE].assign(
                readout=method,
                cap_nt=rows.cap_nt,
                reference_nt=reference,
                estimate_nt=rows[col],
                matched=rows.index.isin(job.matched),
                zero_missed=rows[NT].eq(0) & rows.status.eq("poly_present"),
                positive_zero=rows[NT].gt(0) & rows.status.eq("zero_nt"),
            )
            output = scored(frame, reference)
            check(
                np.isfinite(output.loc[output.used, "estimate_nt"]).all(),
                f"invalid {tag} prediction",
            )
            items.append(output.reset_index())
    data = pd.concat(items, ignore_index=True)
    check(not data.duplicated([ID, *KEYS]).any(), "duplicate holdout read")
    status = (
        data[data.readout.eq("early")]
        .groupby(["model", NT])
        .agg(
            n=(ID, "size"),
            failure=("failure", "sum"),
            zero_missed=("zero_missed", "sum"),
            positive_zero=("positive_zero", "sum"),
        )
        .reset_index()
    )
    return dict(
        p4_reads=data,
        p4_status=status,
        p4_summary=summarize(cohorts(data), [*KEYS, "cohort"]),
        p4_by_length=summarize(data, [*KEYS, NT]),
        p4_by_file=summarize(data, [*KEYS, NT, FILE]),
        p4_by_quality=summarize(data, [*KEYS, "quality_tier", NT]),
    )


def decompose(rows, median):
    """Average three multiplicative effects over all six orders of substitution."""
    raw = rows.chunk_end_sample - rows.chunk_start_sample
    frames = rows.valid_frames
    check(
        median > 0
        and raw.gt(0).all()
        and ((raw + GRID - 1) // GRID).eq(frames).all()
        and rows.s_used.gt(0).all(),
        "invalid timing denominator",
    )
    result = rows[BASE].assign(
        samples=raw,
        effective_samples=rows.gate_sum * GRID,
        duration_bias_nt=raw / median - rows[NT],
        frame_rounding_nt=(frames * GRID - raw) / median,
        bias_nt=rows.predicted_nt - rows[NT],
    )
    for s, g, a in product((0, 1), repeat=3):
        speed = rows.s_used if s else median
        active = rows.gate_sum if g else frames
        result[f"nt_{s}{g}{a}"] = active * GRID * (rows.alpha if a else 1.0) / speed
    result = contributions(result, "nt", EFFECTS)
    result["residual_nt"] = result.bias_nt - result[TERMS].sum(axis=1)
    check(result.residual_nt.abs().le(0.01).all(), "D4/D10 bias does not close")
    result["status_delta_nt"] = rows.combined_nt - rows.predicted_nt
    result["combined_bias_nt"] = rows.combined_nt - rows[NT]
    for col in [
        *TERMS,
        "bias_nt",
        "residual_nt",
        "status_delta_nt",
        "combined_bias_nt",
    ]:
        result.loc[rows.failure, col] = np.nan
    return result


def bias_tables(job):
    """Publish per-read effects, magnitudes and the remaining matched length gap."""
    parts, pairs = [], []
    for tag, rows in job.refs.items():
        out = decompose(rows, job.plan["train_median"])
        out["matched"] = out.index.isin(job.matched)
        parts.append(out.reset_index())
        a, b = job.pairs.id100, job.pairs.id150
        failed = rows.loc[a, "failure"].to_numpy() | rows.loc[b, "failure"].to_numpy()
        pairs.append(
            contrasts(
                job.pairs.assign(failed_pair=failed),
                out,
                [*TERMS, "bias_nt", "predicted_nt"],
                tag,
            )
        )
    data = pd.concat(parts, ignore_index=True)
    paired = pd.concat(pairs, ignore_index=True)

    def summary(frame, extra):
        """Signed mean terms sum to mean bias up to numerical replay residuals."""
        fields = {
            key: (key, "mean")
            for key in [*TERMS, "bias_nt", "combined_bias_nt", "status_delta_nt"]
        }
        for key in [*TERMS, "bias_nt"]:
            fields["mean_abs_" + key] = (key, lambda v: v.abs().mean())
        return (
            frame.groupby(["model", *extra])
            .agg(
                n=(ID, "size"),
                used=("bias_nt", "count"),
                failure=("failure", "sum"),
                max_abs_residual_nt=("residual_nt", lambda v: v.abs().max()),
                **fields,
            )
            .reset_index()
        )

    return dict(
        p5_reads=data,
        p5_summary=summary(cohorts(data), ["cohort"]),
        p5_by_length=summary(data, [NT]),
        p5_by_file=summary(data, [FILE, NT]),
        p5_pairs=paired,
        p5_pair_summary=paired_summary(paired),
    )

"""V5-R. Same-budget paired comparisons and frame-level mechanism checks."""

import numpy as np
import pandas as pd
from cohort import NT, check
from d_metrics import ARMS, describe, strata
from measures import save_table
from p_metrics import phase_features

BASES = ("d4", "d10")
VARIANTS = ("", "_pair", "_token", "_nearest")
PAIRS = {
    "p0": [(b, b) for b in BASES],
    "p1": [(b + "_pair", b) for b in BASES],
    "p2": [(b + "_token", b + ref) for b in BASES for ref in ("", "_pair")],
    "p3": [(b + "_nearest", b + ref) for b in BASES for ref in ("", "_token")],
    "p4": [("d10" + v, "d4" + v) for v in VARIANTS],
    "p5": [(b + v, b) for b in BASES for v in VARIANTS],
}


def arms(stages):
    """Deduplicate training arms while preserving the same order for every run."""
    needed = {tag for stage in stages for pair in PAIRS[stage] for tag in pair}
    result = {}
    for suffix in VARIANTS:
        for base in BASES:
            tag = base + suffix
            if tag not in needed:
                continue
            nearest = suffix == "_nearest"
            spec = dict(
                ARMS[base],
                base=base,
                gate_mode={"": "frame", "_pair": "pair"}.get(suffix, "token"),
                mode="local_nearest" if nearest else "constant",
                rate_beta=0.1 if nearest else 0.0,
                fixed_gate=False,
            )
            spec.pop("stage")
            result[tag] = spec
    return result


def phase(rows, gate, plan, spec):
    """Split the Gate integral at constant alpha from any local Rate correction."""
    stride = plan["model_config"]["poly_stride"]
    check(
        len(gate) == rows.valid_frames.sum()
        and np.isfinite(gate).all()
        and (gate >= 0).all()
        and (gate <= 1).all(),
        "invalid unpadded Gate array",
    )
    # V5-P's pair decomposition is defined only at constant Rate.
    data = phase_features(
        rows.assign(predicted_nt=rows.constant_rate_nt), gate, plan["gate_cut"], stride
    )
    check(
        np.allclose(
            data.pair_nt + data.tail_nt + rows.rate_correction_nt,
            rows.predicted_nt,
            atol=0.01,
            rtol=0,
        )
        and (spec["gate_mode"] == "frame" or data.absolute_gap.le(1e-6).all()),
        "inconsistent frame pairs or length reconstruction",
    )
    extra = data.drop(columns=rows.columns.intersection(data.columns)).rename(
        columns={"pair_nt": "constant_pair_nt", "tail_nt": "constant_tail_nt"}
    )
    return rows.join(extra, validate="one_to_one").assign(
        gate_mode=spec["gate_mode"],
        effective_samples=rows.gate_sum * stride,
        frequent_flips=data.flip1.ge(0.5),
    )


def regression(rows, ref):
    """Compare background and empirical Gate, alpha and Rate changes within one cap."""
    check(
        rows.index.equals(ref.index) and np.array_equal(rows.s_used, ref.s_used),
        "within-cap read or speed mismatch",
    )
    # Hold the baseline alpha fixed for the Gate change, then change alpha.
    delta_gate = rows.constant_rate_nt * ref.alpha / rows.alpha - ref.constant_rate_nt
    delta_alpha = rows.constant_rate_nt - ref.constant_rate_nt - delta_gate
    delta_rate = rows.rate_correction_nt - ref.rate_correction_nt
    raw = rows.predicted_nt - ref.predicted_nt
    check(
        np.allclose(delta_gate + delta_alpha + delta_rate, raw, atol=0.01, rtol=0),
        "inconsistent paired prediction change",
    )
    return rows.assign(
        reference=ref.model.iloc[0],
        delta_gate_nt=delta_gate,
        delta_alpha_nt=delta_alpha,
        delta_rate_nt=delta_rate,
        raw_delta_nt=raw,
        combined_delta_nt=rows.combined_nt - ref.combined_nt,
    )


def mechanism(data):
    """Keep failures explicit and count raw background spill before early zeroing."""
    fields = [
        "gate_coverage",
        "even_gate",
        "odd_gate",
        "absolute_gap",
        "both_open",
        "flip1",
        "flip2",
        "effective_samples",
        "duration_equiv_nt",
        "rate_correction_nt",
        "delta_gate_nt",
        "delta_alpha_nt",
        "delta_rate_nt",
        "raw_delta_nt",
        "combined_delta_nt",
    ]
    records = []
    for name, part in strata(data):
        if part.empty:
            continue
        zero = part[part[NT].eq(0)]
        usable = zero[zero.status.ne("failure")]
        records.append(
            dict(
                group=name,
                frequent_flips=part.frequent_flips.sum(),
                zero_n=len(zero),
                zero_usable=len(usable),
                zero_raw_mean_nt=usable.predicted_nt.mean(),
                zero_raw_gt5=usable.predicted_nt.gt(5).sum(),
                zero_raw_gt10=usable.predicted_nt.gt(10).sum(),
                zero_combined_gt10=usable.combined_nt.gt(10).sum(),
                **{k: part[k].mean() for k in fields},
            )
        )
    return pd.DataFrame(records)


def publish(job, scores, gates):
    """Write per-stage paired metrics on identical reads, with both status policies."""
    overviews = []
    if "p5" in job.stages:
        counts = job.full.valid_frames.to_numpy(np.int64)
        np.savez_compressed(
            job.out / "p5_gates.npz",
            read_ids=np.asarray(job.full.index, dtype=str),
            offsets=np.r_[0, np.cumsum(counts)],
            **gates,
        )
    for stage in job.stages:
        reads, tables = {}, []
        for tag, other in PAIRS[stage]:
            rows, ref = scores[tag], scores[other]
            stats = describe(rows, ref).assign(
                stage=stage,
                model=tag,
                reference=other,
                cap_nt=job.arms[tag]["cap_nt"],
                smoke=job.smoke,
            )
            stats["hits10"] = np.rint(stats.n * stats.within10).astype(int)
            stats["net10"] = stats.gained10 - stats.lost10
            if stage == "p5":
                reads[tag] = regression(rows, ref)
                stats = stats.merge(
                    mechanism(reads[tag]), on="group", validate="many_to_one"
                )
            else:
                reads.update({tag: rows, other: ref})
            tables.append(stats)
        summary = pd.concat(tables, ignore_index=True)
        save_table(summary, job.out / f"{stage}_summary.tsv")
        save_table(
            pd.concat(reads.values()).reset_index(), job.out / f"{stage}_reads.tsv"
        )
        compact = summary[
            summary.group.isin(["positive", "nt_0", "nt_100", "nt_150", "prior_short"])
        ]
        overviews.append(compact)
        print(
            stage,
            compact.loc[
                compact.group.eq("nt_150") & compact["mode"].eq("early_zero"),
                [
                    "model",
                    "reference",
                    "n",
                    "hits10",
                    "net10",
                    "nominal_mae",
                    "failures",
                ],
            ]
            .round(3)
            .to_string(index=False),
        )
    save_table(pd.concat(overviews, ignore_index=True), job.out / "overview.tsv")

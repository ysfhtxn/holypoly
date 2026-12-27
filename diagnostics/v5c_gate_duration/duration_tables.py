"""Stage IV offline comparisons on the verified validation scores."""

import numpy as np
import pandas as pd
from cohort import CLASSES, LABEL, NT, check
from curves import summarize
from measures import save_table
from phase_metrics import units
from window_metrics import ID

MODELS = ("c2", "c5")
EXTREME = 300
TOL = 10


def scores(full, native, head):
    """Reconstruct both alpha-only integrals from archived frame sums."""
    stride = head["poly_stride"]
    samples = full.chunk_end_sample - full.chunk_start_sample
    unit = units(full, head)
    check(
        stride == 6
        and not head["use_exit_bias"]
        and full.label_source.eq(LABEL).all()
        and full[NT].ge(0).all()
        and full.s_local.gt(0).all()
        and full.s_train_median.gt(0).all()
        and full.s_train_median.nunique() == 1
        and full.valid_frames.eq((samples + stride - 1) // stride).all()
        and np.allclose(full.candidate_equivalent_nt, samples * unit / stride),
        "unsupported labels, duration or frame grid",
    )
    parts = []
    for model in MODELS:
        ref = native[native.model.eq(model)].set_index(ID)
        alpha = ref.alpha.iloc[0]
        gate = full[model + "_gate_frames"]
        pred = full[model + "_nt"]
        status = full[model + "_status"]
        check(
            ref.index.is_unique
            and ref.alpha.eq(alpha).all()
            and alpha > 0
            and status.isin(CLASSES).all()
            and full[model + "_failure"].eq(status.eq("failure")).all()
            and full[model + "_zero"].eq(status.eq("zero_nt")).all()
            and gate.between(0, full.valid_frames + 1e-3).all()
            and np.allclose(unit * gate * alpha, pred, rtol=0, atol=0.01)
            and np.allclose(ref.predicted_nt, pred.loc[ref.index], rtol=0, atol=0.01)
            and ref.shared_status.equals(status.loc[ref.index]),
            f"{model} integral, validation or status drift",
        )
        template = full.valid_frames if model == "c2" else full.valid_frames // 2
        parts.append(
            full[
                [
                    NT,
                    "label_source",
                    "quality_tier",
                    "s_local",
                    "valid_frames",
                    "has_platform",
                    "platform_coverage",
                    "speed_reliability",
                ]
            ]
            .assign(
                model=model,
                alpha=alpha,
                gate_frames=gate,
                gate_mean=gate / full.valid_frames,
                predicted_nt=pred,
                status=status,
                zero=status.eq("zero_nt"),
                failure=status.eq("failure"),
                duration_nt=full.candidate_equivalent_nt,
                fixed_speed_nt=samples
                / full.s_train_median.clip(*head["s_local_clamp"]),
                template_nt=template * unit * alpha,
                group=np.where(full[NT].eq(0), "zero", "positive"),
            )
            .reset_index()
        )
    return pd.concat(parts, ignore_index=True)


def duration(out, df):
    """Separate agreement with the network from agreement with nominal constructs."""
    parts = []
    for key in ("fixed_speed", "duration", "template"):
        value = df[key + "_nt"]
        gap = (df.predicted_nt - value).abs()
        err = (df.predicted_nt - df[NT]).abs().mask(df.failure)
        proxy = (value - df[NT]).abs().mask(df.failure)
        item = df.assign(
            baseline=key,
            baseline_nt=value,
            model_gap_nt=gap,
            match_1nt=gap.le(1),
            match_10nt=gap.le(10),
            nominal_abs_model_nt=err,
            nominal_abs_baseline_nt=proxy,
            nominal_gain_nt=proxy - err,
        )
        for tol in (1, 5, 10):
            item[f"model_within{tol}"] = err.le(tol)
            item[f"baseline_within{tol}"] = proxy.le(tol)
        parts.append(item)
    rows = pd.concat(parts, ignore_index=True)
    keys = ["model", "baseline", "group"]
    metrics = [
        "model_gap_nt",
        "match_1nt",
        "match_10nt",
        "nominal_abs_model_nt",
        "nominal_abs_baseline_nt",
        "nominal_gain_nt",
        "failure",
        *[
            f"{name}_within{tol}"
            for tol in (1, 5, 10)
            for name in ("model", "baseline")
        ],
    ]
    save_table(rows, out / "p0_reads.tsv")
    for suffix, more in (
        ("summary", []),
        ("by_length", [NT]),
        ("by_tier", ["quality_tier"]),
    ):
        save_table(summarize(rows, keys + more, metrics), out / f"p0_{suffix}.tsv")


def matched(full):
    """Pair high C5 outputs with similar-speed, near-nominal 150 nt controls."""
    group = full[full[NT].eq(150) & ~full.c5_failure].sort_index()
    cases = group[group.c5_nt.gt(EXTREME)].sort_values(
        "c5_nt", ascending=False, kind="stable"
    )
    pool = group[(group.c5_nt - group[NT]).abs().le(TOL)]
    check(len(cases) > 0, "no 150 nt cases exceeding the specified threshold")
    rows = []
    for uid, row in cases.iterrows():
        allowed = pool[
            pool.quality_tier.eq(row.quality_tier)
            & pool.speed_reliability.eq(row.speed_reliability)
        ]
        entry = {"case_id": uid, "matched": bool(len(allowed))}
        if len(allowed):
            other = (allowed.s_local - row.s_local).abs().idxmin()
            entry.update(
                control_id=other, speed_gap=abs(row.s_local - pool.at[other, "s_local"])
            )
            pool = pool.drop(other)
        rows.append(entry)
    return pd.DataFrame(rows, columns=["case_id", "matched", "control_id", "speed_gap"])


def extremes(out, full):
    """Report confounders, missing evidence and speed substitutions for each pair."""
    pairs = matched(full)
    enriched = full.assign(
        c2_gate_mean=full.c2_gate_frames / full.valid_frames,
        c5_gate_mean=full.c5_gate_frames / full.valid_frames,
        c5_over_duration=full.c5_nt / full.candidate_equivalent_nt,
        still_above300=full.c5_train_speed_nt.gt(EXTREME),
    )
    fields = [
        "s_local",
        "candidate_equivalent_nt",
        "valid_frames",
        "c2_nt",
        "c5_nt",
        "c2_gate_mean",
        "c5_gate_mean",
        "c5_over_duration",
        "c5_train_speed_nt",
        "still_above300",
        "platform_coverage",
        "internal_interruption",
        "multiple_platforms",
        "cross_head_platform",
        "move_anomaly",
        "uncertain_boundary",
        "right_edge_unknown",
    ]
    groups = []
    for role in ("case", "control"):
        ids = pairs[role + "_id"]
        group = enriched.reindex(ids.dropna()).set_axis(ids.dropna().index)
        groups.append(pairs.loc[group.index].join(group).assign(role=role))
    result = []
    for field in fields:
        a, b = (group[field].astype(float) for group in groups)
        delta = a - b.reindex(a.index)
        result.append(
            dict(
                metric=field,
                n_cases=len(a),
                n_matched=int(pairs.matched.sum()),
                n_paired=delta.count(),
                case_mean=a[delta.notna()].mean(),
                control_mean=b[delta.notna()].mean(),
                paired_delta=delta.mean(),
            )
        )
    save_table(pairs, out / "p3_pairs.tsv")
    save_table(pd.concat(groups, ignore_index=True), out / "p3_reads.tsv")
    save_table(pd.DataFrame(result), out / "p3_summary.tsv")


def status_tables(out, df):
    """Keep the raw length head independent of status, including zero and failure."""
    rows = df.assign(
        regression_gt10=df.predicted_nt.gt(TOL),
        status_zero_gt10=df.zero & df.predicted_nt.gt(TOL),
        status_present_le10=df.status.eq("poly_present") & df.predicted_nt.le(TOL),
        status_agrees=np.where(df[NT].eq(0), df.zero, df.status.eq("poly_present")),
        gate_fraction_of_template=df.predicted_nt / df.template_nt.replace(0, np.nan),
    )
    keys = ["model", "group"]
    fields = [
        "zero",
        "failure",
        "status_agrees",
        "predicted_nt",
        "gate_mean",
        "gate_fraction_of_template",
        "duration_nt",
        "regression_gt10",
        "status_zero_gt10",
        "status_present_le10",
        "has_platform",
    ]
    save_table(rows, out / "p5_reads.tsv")
    for suffix, more in (
        ("summary", []),
        ("by_length", [NT]),
        ("by_status", ["status"]),
        ("by_platform", ["status", "has_platform"]),
    ):
        summary = summarize(rows, keys + more, [k for k in fields if k not in more])
        save_table(summary, out / f"p5_{suffix}.tsv")


def audits(job):
    """Publish requested CPU stages, without touching model files or signals."""
    if "p0" in job.stages:
        duration(job.out, job.scores)
    if "p3" in job.stages:
        extremes(job.out, job.full)
    if "p5" in job.stages:
        status_tables(job.out, job.scores)

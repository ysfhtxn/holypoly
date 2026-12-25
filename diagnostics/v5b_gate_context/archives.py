"""P4 speed and duration audit, P5 paired comparisons from completed training."""

import numpy as np
import pandas as pd
from cohort import FILE, NT, check, read_json, table
from main import parent
from measures import save_table
from probe import checked
from quick import FIELDS
from scoring import summarize

from holypoly.training.v5b_sampling import fingerprint


def timing(results, src, done, rows, plan):
    """Join only the archived validation read IDs with the same sample coordinates."""
    prior = read_json(checked(src, "plan.json", done))
    follow, receipt = parent(
        results, "v5b_length_followup", prior["source"], prior["source_sha256"]
    )
    prev = read_json(checked(follow, "plan.json", receipt))
    root, receipt = parent(
        results, "v5b_length_mechanism", prev["source"], prev["source_sha256"]
    )
    path = checked(root, "08_summary/read_decomposition.tsv", receipt)
    keep = [
        "s_nearest2",
        "s_head_median",
        "s_train_median",
        "s_whole_read",
        "speed_log_sd",
        "head_fallback",
        "platform_coverage",
        "multiple_platforms",
        "internal_interruption",
        "move_anomaly",
        "uncertain_boundary",
        "right_edge_unknown",
    ]
    keys = [
        NT,
        FILE,
        "label_source",
        "chunk_start_sample",
        "chunk_end_sample",
        "platform_samples",
        "matching_spans",
    ]
    base = pd.read_csv(
        path,
        sep="\t",
        usecols=["read_id", "split", "s_local", *keys, *keep],
        dtype={"read_id": str, FILE: str},
        float_precision="round_trip",
    ).set_index("read_id")
    check(
        base.index.is_unique
        and fingerprint(base.index) == plan["order"]
        and base.split.eq("validation").all(),
        "timing validation set changed",
    )
    subset = base.loc[rows.index]
    check(
        rows[keys].equals(subset[keys])
        and np.allclose(rows.s_local, subset.s_local)
        and np.allclose(subset.s_train_median, plan["train_median"]),
        "changed timing reference",
    )
    return rows.join(subset[keep], validate="one_to_one")


def decompose(rows, clamp):
    """Split samples/speed minus nominal around the training speed, symmetrically."""
    df = rows.copy()
    df["reason"] = np.where(df.platform_samples.gt(0), "", "no_matched_platform")
    samples = df.platform_samples.where(df.platform_samples.gt(0))
    speed = df.s_local.clip(*clamp)
    ref = df.s_train_median.clip(*clamp)
    check(
        df[NT].gt(0).all()
        and np.isfinite(df[["s_local", "s_train_median"]]).all().all()
        and (df[["s_local", "s_train_median"]] > 0).all().all(),
        "invalid duration baseline",
    )
    df["s_used"] = speed
    df["physical_nt"] = samples / speed
    df["deviation_nt"] = df.physical_nt - df[NT]
    expected = df[NT] * ref
    df["duration_effect_nt"] = (samples - expected) * (1 / speed + 1 / ref) / 2
    df["speed_effect_nt"] = (samples + expected) * (1 / speed - 1 / ref) / 2
    check(
        np.allclose(
            df.duration_effect_nt + df.speed_effect_nt, df.deviation_nt, equal_nan=True
        ),
        "duration decomposition mismatch",
    )
    for method in ("nearest2", "head_median", "whole_read", "train_median"):
        df["physical_" + method + "_nt"] = samples / df["s_" + method].clip(*clamp)
    df["abs_deviation_nt"] = df.deviation_nt.abs()
    return df


def audit(rows, plan, out):
    """Show the upper tail and per-read alternatives without discarding outliers."""
    df = decompose(rows, plan["model_config"]["s_local_clamp"])
    save_table(df.reset_index(), out / "p4_reads.tsv")
    tail = df.dropna(subset=["physical_nt"]).sort_values(
        "abs_deviation_nt", ascending=False
    )
    save_table(tail.groupby(NT).head(10).reset_index(), out / "p4_extremes.tsv")
    summary = (
        df.groupby(NT)
        .agg(
            n=("reason", "size"),
            supported=("physical_nt", "count"),
            median_nt=("physical_nt", "median"),
            max_nt=("physical_nt", "max"),
            mean_nt=("physical_nt", "mean"),
            mean_abs_nt=("abs_deviation_nt", "mean"),
            mean_duration_effect_nt=("duration_effect_nt", "mean"),
            mean_speed_effect_nt=("speed_effect_nt", "mean"),
            mean_train_speed_nt=("physical_train_median_nt", "mean"),
        )
        .reset_index()
    )
    save_table(summary, out / "p4_summary.tsv")
    print("P4", summary.round(3).to_string(index=False))
    print(
        "Largest positive deviation",
        tail.nlargest(1, "deviation_nt")[
            [
                NT,
                "platform_samples",
                "s_local",
                "s_train_median",
                "physical_nt",
                "duration_effect_nt",
                "speed_effect_nt",
            ]
        ]
        .round(3)
        .to_string(index=False),
    )


def rate_tables(src, done, plan, panel):
    """Verify matched training budgets, seeds via initialization, and paired labels."""
    tables = {}
    for tag in ("original", "fixed", "global"):
        prefix = f"training/{tag}/"
        cfg = read_json(checked(src, prefix + "schedule.json", done))
        meta = read_json(checked(src, prefix + "complete.json", done))
        df = table(checked(src, prefix + "reads.tsv", done))
        if tag == "original":
            baseline = df
            previous = cfg
            initial = meta["initial_parameters_sha256"]
        check(
            cfg["variant"] == tag
            and cfg["max_training_nt"] == 150
            and cfg["alpha_trainable"] == (tag != "fixed")
            and all(
                cfg[k] == previous[k]
                for k in (
                    "draws",
                    "validation",
                    "inputs",
                    "head_rates",
                    "sampling",
                    "variable_weight",
                )
            )
            and cfg["inputs"] == plan["hashes"]
            and cfg["sampling"] == "C"
            and cfg["validation"]["length_validation"] == plan["order"]
            and meta["global_step"] == plan["global_step"] == 19548
            and meta["initial_parameters_sha256"] == initial
            and meta["frozen_verified"]
            and df.model.eq(tag).all()
            and df.label_source.eq(plan["label_source"]).all()
            and df.target_nt.equals(df[NT])
            and df.shared_status.isin(["poly_present", "zero_nt", "failure"]).all()
            and df[FIELDS].equals(baseline[FIELDS])
            and df.loc[panel.index, FIELDS].equals(panel[FIELDS])
            and fingerprint(df.index) == plan["order"]
            and np.isfinite(
                df[["predicted_nt", "gate_sum", "alpha", "rate_correction_nt"]]
            )
            .all()
            .all()
            and np.allclose(df.alpha, meta["alpha"]),
            f"{tag} invalid training archive",
        )
        if tag != "original":
            check(np.allclose(df.rate_correction_nt, 0, atol=1e-5), "nonconstant Rate")
        if tag == "fixed":
            check(
                np.allclose(df.alpha, plan["model_config"]["init_alpha"]),
                "unexpected fixed alpha",
            )
        tables[tag] = df, meta["sequence"]["reference_edit_rate"]
    return tables


def rates(tables, panel, out):
    """Rate controls share the training pool. Keep zero calls distinct from failure."""
    summaries = []
    original = tables["original"][0]
    for tag, (df, edit) in tables.items():
        for scope, ids in (("validation", df.index), ("panel", panel.index)):
            report = summarize(df.loc[ids], tag, original.loc[ids])
            summaries.append(
                report.assign(scope=scope, archived_sequence_edit_rate=edit)
            )
    summary = pd.concat(summaries, ignore_index=True)
    save_table(summary, out / "p5_summary.tsv")
    print(
        "P5",
        summary[
            summary.stratum.isin(["all", NT])
            & summary.group.astype(str).isin(["150", "all", "0"])
        ][
            [
                "scope",
                "model",
                "group",
                "n",
                "alpha",
                "mean_abs_nt",
                "within_10_pct",
                "paired_delta_abs_nt",
                "zero_calls",
                "failures",
            ]
        ]
        .round(4)
        .to_string(index=False),
    )

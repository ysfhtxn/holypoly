"""Verified validation-only join of existing V5-A and frozen epoch-15 evidence."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
ARCHIVE = HERE.parent / "epoch15_speed_correction/outputs/01_validation"
DATASET = "metadata/polyA2p5per-v5-a-70000"
LABEL = "construct_nominal_weak_supervision"
NT = "nominal_length_nt"
TIER = "quality_tier"
ID = "read_id"
FILE = "pod5_file_id"
PRED = "regression_length_nt"
CONTINUOUS = [
    "move_anomaly_fraction",
    "speed_log_sd",
    "platform_coverage",
    "platform_stability",
    "head_gap_ms",
    "tail_gap_ms",
    "platform_over_speed",
]
FLAGS = [
    "move_anomaly",
    "cross_head_platform",
    "multiple_platforms",
    "long_platform",
    "excess_background",
    "internal_interruption",
    "right_edge_unknown",
    "uncertain_boundary",
    "level_supported",
]
RISKS = FLAGS[:-1] + ["variable_speed", "multiple_matches"]
NUMERIC = CONTINUOUS + [
    "start_sample",
    "end_sample",
    "s_local",
    "platform_count",
    "candidate_duration_ms",
    "platform_duration_ms",
]
EXTRA = ["speed_reliability", "matching_spans", "move_failure_reason", "speed_source"]


def check(condition, message):
    """Keep critical data checks active under optimized Python."""
    if not condition:
        raise ValueError(message)


def load(path):
    """Read a JSON summary."""
    return json.loads(path.read_text())


def digest(path):
    """Stream a file digest."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def paths():
    """Resolve the configured external dataset and safe output parent."""
    cfg = yaml.safe_load((PROJECT / "configs/local.yaml").read_text())["paths"]
    data, work = [
        Path(os.environ.get("HOLYPOLY_" + key.upper()) or cfg[key]).resolve(strict=True)
        for key in ("data_root", "work_root")
    ]
    dataset = (work / DATASET).resolve(strict=True)
    results = (work / "results/training_evaluation").resolve(strict=True)
    inputs = [PROJECT, data, (work / "inputs").resolve(), (work / "metadata").resolve()]
    if os.environ.get("HOLYPOLY_POD5_ROOT") or cfg.get("pod5_root"):
        inputs.append(
            Path(os.environ.get("HOLYPOLY_POD5_ROOT") or cfg["pod5_root"]).resolve(
                strict=True
            )
        )
    check(
        dataset.is_relative_to(work) and not dataset.is_relative_to(data),
        "unsafe metadata root",
    )
    check(
        results.is_relative_to(work)
        and results != work
        and all(not results.is_relative_to(p) for p in inputs),
        "unsafe destination",
    )
    return dataset, results


def selected(path, ids=None):
    """Read one mixed TSV once, checking SHA256 and retaining only validation rows."""
    h = hashlib.sha256()
    with path.open("rb") as stream:

        def lines():
            """Hash raw bytes while parsing the TSV."""
            for raw in stream:
                h.update(raw)
                yield raw.decode("utf-8")

        rows = []
        for row in csv.DictReader(lines(), delimiter="\t"):
            retain = row["split"] == "validation" if ids is None else row[ID] in ids
            if retain:
                rows.append(row)
    frame = pd.DataFrame(rows).set_index(ID)
    check(not frame.index.hasnans and "" not in frame.index, "blank validation ID")
    return frame, h.hexdigest()


def frame_metrics(pred, archive, model):
    """Reconstruct length and split contributions by exact raw-sample overlap."""
    with np.load(archive, allow_pickle=False) as arrays:
        gate, rate, offsets = (arrays[k] for k in ("gate", "rate", "offsets"))
    stride = model["head"]["poly_stride"]
    check(
        stride > 0
        and (pred.valid_frames > 0).all()
        and np.array_equal(np.diff(offsets), pred.valid_frames)
        and offsets[0] == 0
        and offsets[-1] == len(gate) == len(rate),
        "invalid frame geometry",
    )
    check(
        np.all((gate >= 0) & (gate <= 1)) and np.isfinite(rate).all(),
        "invalid gate/rate",
    )
    metrics = []
    for i, row in enumerate(pred.itertuples()):
        part = slice(offsets[i], offsets[i + 1])
        g, r = gate[part].astype(float), rate[part].astype(float)
        speed = np.clip(float(np.float32(row.s_local)), *model["head"]["s_local_clamp"])
        contrib = stride * g * r / speed
        start, end = row.chunk_start_sample, row.chunk_end_sample
        left = start + np.arange(len(g)) * stride
        right = np.minimum(left + stride, end)
        check(left[-1] < end <= left[-1] + stride, "frame count mismatch")
        spans = json.loads(row.matching_spans)
        outside = np.nan
        if spans:
            inside = np.zeros(len(g))
            previous = start
            for a, b in spans:
                check(previous <= a < b <= end, "overlapping or invalid matching spans")
                previous = b
                inside += np.maximum(0, np.minimum(right, b) - np.maximum(left, a))
            check(
                np.isclose(inside.sum() / (end - start), row.platform_coverage),
                "coverage disagreement",
            )
            outside = float(contrib @ (1 - inside / (right - left)))
        metrics.append(
            (
                g.mean(),
                r.mean(),
                float(g @ r / g.sum()) if g.sum() else np.nan,
                outside,
                contrib.sum() - row.regression_length_nt,
            )
        )
    result = pd.DataFrame(
        metrics,
        index=pred.index,
        columns=[
            "gate_mean",
            "rate_mean",
            "weighted_rate",
            "outside_nt",
            "replay_diff_nt",
        ],
    )
    check(result.replay_diff_nt.abs().max() < 1e-3, "integral mismatch")
    return result


def join(audit, quality, pred):
    """Enforce one-to-one identities, retaining non-predicted validation rows."""
    check(all(x.index.is_unique for x in (audit, quality, pred)), "duplicate ID")
    check(
        set(audit.index) == set(quality.index) and pred.index.isin(audit.index).all(),
        "unexpected ID or missing quality",
    )
    q = quality.loc[audit.index]
    for key in (
        "status",
        "failure_reason",
        "timing_failure_reason",
        TIER,
        "risk_flags",
        "tier_reasons",
        "level_supported",
        "evidence_reason",
    ):
        check(q[key].equals(audit[key]), "audit disagreement " + key)
    df = audit.join(q[NUMERIC + FLAGS[:-1] + EXTRA], validate="one_to_one")
    check(
        df.split.eq("validation").all() and df.label_source.eq(LABEL).all(),
        "bad split or label",
    )
    for name in NUMERIC + [NT]:
        df[name] = pd.to_numeric(df[name].replace("", np.nan), errors="raise")
    for name in FLAGS:
        check(df[name].isin(["True", "False", ""]).all(), "illegal tri-state")
        df[name] = df[name].map({"True": 1.0, "False": 0.0, "": np.nan})
    df["variable_speed"] = df.speed_reliability.map({"stable": 0.0, "variable": 1.0})
    df["multiple_matches"] = (
        (df.platform_count > 1).astype(float).where(df.platform_count.notna())
    )
    df["tier3"] = df[TIER].eq("tier_3").astype(float)
    check(df[TIER].isin(["tier_1", "tier_2", "tier_3"]).all(), "unknown tier")
    check(
        df.label_status.eq(np.where(df[NT].eq(0), "zero_nt", "poly_present")).all(),
        "invalid status",
    )
    check(
        (
            df.loc[df[NT] == 0, "zero_control"].eq("hard_negative")
            == df.loc[df[NT] == 0, "level_supported"].eq(1)
        ).all(),
        "zero conflict mismatch",
    )
    matched = df.loc[pred.index]
    for key in ["split", FILE, NT, "label_status", "label_source"]:
        check((matched[key] == pred[key]).all(), "prediction disagreement " + key)
    for source, other in [
        ("start_sample", "chunk_start_sample"),
        ("end_sample", "chunk_end_sample"),
        ("end_sample", "raw_signal_length"),
        (NT, "training_length_nt"),
        ("s_local", "s_local"),
    ]:
        check(
            np.allclose(matched[source], pred[other], rtol=1e-7, atol=1e-8),
            "mismatch " + other,
        )
    check(
        pred.prediction_status.eq("ok").all() and np.isfinite(pred[PRED]).all(),
        "invalid archive",
    )
    check(
        pred.shared_status.isin(["zero_nt", "poly_present", "failure"]).all(),
        "unknown model status",
    )
    df = df.join(
        pred[[PRED, "shared_status", "prediction_status"]], validate="one_to_one"
    )
    absent = df.prediction_status.isna()
    check(
        (absent == df.s_local.isna()).all()
        and df.loc[absent, "timing_failure_reason"].ne("").all(),
        "unexpected missing predictions",
    )
    df.loc[absent, "prediction_status"] = "not_in_epoch15"
    df["prediction_failure_reason"] = df.timing_failure_reason.where(absent, "")
    df["signed_nt"] = df[PRED] - df[NT]
    df["abs_nt"] = df.signed_nt.abs()
    df["wrong_status"] = (
        df.shared_status.ne(df.label_status).astype(float).where(~absent)
    )
    for limit in (1, 5, 10):
        df[f"within{limit}"] = df.abs_nt.le(limit).astype(float).where(~absent)
    return df


def collect():
    """Bind the original cohort and archive by parent hashes and row-level checks."""
    dataset, _ = paths()
    meta = load(dataset / "v5_a_dataset.json")
    model = load(ARCHIVE / "provenance.json")
    previous = load(ARCHIVE / "analysis_check.json")
    check(
        meta["status"] == "complete" and meta["workflow"] == "head-poly-v5-a",
        "incomplete V5-A",
    )
    check(
        model["epoch"] == 15
        and model["split"] == "validation"
        and model["labels"] == LABEL,
        "invalid model",
    )
    parent = Path(model["files"]["length_manifest"]).parent / "summary.json"
    check(
        parent.resolve(strict=True).is_relative_to(dataset.parent),
        "unexpected provenance path",
    )
    source = load(parent)
    hashes = {}
    for field, key in [
        ("source_length_sha256", "length_manifest"),
        ("source_sequence_sha256", "sequence_manifest"),
        ("timing_table_sha256", "timing_reference_manifest"),
    ]:
        check(
            source[field]
            == meta["artifacts"][key]["sha256"]
            == meta["source_artifacts"][key]["sha256"],
            "different upstream " + key,
        )
    for name in ("validation.tsv", "frames.npz"):
        hashes[name] = digest(ARCHIVE / name)
        check(
            hashes[name] == previous["input_hashes"][name], "different archive " + name
        )
    tables = []
    for key in ("read_audit", "quality"):
        artifact = meta["artifacts"][key]
        path = Path(artifact["path"]).resolve(strict=True)
        check(path == dataset / (key + ".tsv"), "unexpected input path")
        table, sha = selected(path, None if not tables else set(tables[0].index))
        check(sha == artifact["sha256"], "hash mismatch " + key)
        hashes[key] = sha
        tables.append(table)
    pred = pd.read_csv(
        ARCHIVE / "validation.tsv",
        sep="\t",
        float_precision="round_trip",
        dtype={FILE: str},
    ).set_index(ID)
    order = hashlib.sha256(("\n".join(pred.index) + "\n").encode()).hexdigest()
    check(order == model["order_sha256"], "archive order mismatch")
    df = join(*tables, pred)
    check(
        len(df) == meta["counts"]["split:validation"]["reads"]
        and len(pred) == source["length_split_counts"]["validation"],
        "cohort size mismatch",
    )
    expected = meta["counts"]["split:validation"]
    check(
        all(df[TIER].eq(t).sum() == expected[t] for t in ("tier_1", "tier_2", "tier_3"))
        and df.zero_control.eq("hard_negative").sum() == expected["zero:hard_negative"],
        "tier or control counts disagree",
    )
    metrics = frame_metrics(
        pred.join(df[["matching_spans", "platform_coverage"]]),
        ARCHIVE / "frames.npz",
        model,
    )
    df = df.join(metrics)
    check(
        abs(df.abs_nt.mean() - previous["validation_mae"]) < 1e-6,
        "mean difference mismatch",
    )
    for path in [
        parent,
        dataset / "v5_a_dataset.json",
        ARCHIVE / "provenance.json",
        ARCHIVE / "analysis_check.json",
    ]:
        hashes[path.name] = digest(path)
    evidence = dict(
        dataset=DATASET,
        epoch=15,
        split="validation",
        source_hashes=hashes,
        dataset_settings=meta["settings"],
        manifest_parents={
            key: source[key]
            for key in (
                "source_length_sha256",
                "source_sequence_sha256",
                "timing_table_sha256",
            )
        },
        model_sha256=model["sha256"],
        model_run=model["run"],
        model_config=model["head"],
        loss=model["loss"],
        label_source=model["labels"],
        coordinates=model["coordinates"],
        training_seed=model["random_seed"],
        checkpoint_git=model["git"],
        checkpoint_bonito=model["bonito"],
        manifest_schema=model["manifest_schema"],
        frame_count=int(pred.valid_frames.sum()),
        n=len(df),
        matched=len(pred),
        max_replay_error_nt=float(metrics.replay_diff_nt.abs().max()),
        average_abs_nt=float(df.abs_nt.mean()),
        source_files=int(df[FILE].nunique()),
    )
    return df, evidence


if __name__ == "__main__":
    frame, info = collect()
    print(
        {
            k: info[k]
            for k in (
                "n",
                "matched",
                "max_replay_error_nt",
                "average_abs_nt",
                "source_files",
            )
        }
    )
    print(
        frame.loc[
            frame[PRED].isna(), [NT, TIER, "timing_failure_reason"]
        ].value_counts()
    )
    valid = frame.loc[(frame[NT] > 0) & frame[PRED].notna()]
    for key in ["tier3"] + RISKS:
        print(key, pd.crosstab(valid[NT], valid[key].fillna(-1)).T.to_numpy().tolist())
    print(valid[RISKS].isna().sum())
    print("flags identical", valid.multiple_platforms.equals(valid.cross_head_platform))

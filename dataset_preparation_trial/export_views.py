"""Export compatible weak-label views and a readiness report, without training."""

from __future__ import annotations

import csv
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

from common import ROOT, read_table, save_json, sha256, write_table

from holypoly.datasets.prepare import FIELDS, HEAD_POLY_VERSION
from holypoly.datasets.prepare_sequence import (
    BOUNDARY_SOURCE,
    LABEL_SOURCE,
    VERSION,
)


def length_row(evidence: dict, plan: dict) -> dict:
    """Adapt audited evidence to the current consumer without promoting weak truth."""
    source = next(s for s in plan["sources"] if s["name"] == evidence["source"])
    return {
        **evidence,
        "manifest_version": HEAD_POLY_VERSION,
        "pod5_file_id": Path(evidence["pod5_path"]).name,
        "bam_path": source["dorado_bam"],
        "training_length_nt": evidence["nominal_length_nt"],
        "true_length_nt": evidence["nominal_length_nt"],
        "observed_sequence_length_nt": "",
        "label_status": evidence["nominal_status"],
        "supervision_mode": "length_only",
        "poly_start_sample": "",
        "poly_end_sample": "",
        "poly_is_complete": "",
        "failure_reason": "",
        "flank_source": "not_used_for_length_target",
        "flank_status": "unknown_no_verified_Poly_endpoint",
        "selection_reason": "pilot_automated_main_weak_not_manually_certified",
        "dorado_signal_samples": evidence["dorado_ns"],
        "model_input_samples": plan["settings"]["model_input_samples"],
        "head_excluded": "true",
    }


def balanced_view(rows: list[dict], plan: dict) -> tuple[list[dict], list[dict]]:
    """Use the same UUID splits; disclose absent strata instead of inventing balance."""
    # Reference heads, rather than observed survivors, define expected lengths.
    from holypoly.datasets.length_groups import parse_nominal_length_nt
    from holypoly.datasets.prepare import load_heads

    lengths = sorted(
        {parse_nominal_length_nt(n) for n in load_heads(Path(plan["reference"]))}
    )
    groups = defaultdict(list)
    for row in rows:
        groups[
            (
                row["source"],
                int(row["nominal_length_nt"]),
                row["orientation"],
                row["split"],
            )
        ].append(row)
    balanced, coverage = [], []
    for split in ("train", "validation"):
        keys = [
            (s["name"], length, orientation, split)
            for s in plan["sources"]
            for length in lengths
            for orientation in ("forward", "reverse")
        ]
        quota = min((len(groups[k]) for k in keys), default=0)
        for key in keys:
            available = groups[key]
            balanced.extend(sorted(available, key=lambda r: r["rank"])[:quota])
            coverage.append(
                dict(
                    zip(
                        ("source", "nominal_length_nt", "orientation", "split"),
                        key,
                        strict=True,
                    )
                )
                | {"main_weak_reads": len(available), "balanced_reads": quota}
            )
    return balanced, coverage


def duration_probe(rows: list[dict]) -> dict:
    """Fit duration baselines on train; errors refer only to nominal labels."""
    import numpy as np

    sources = sorted({r["source"] for r in rows})
    result = []
    for training_source in ["all", *sources]:
        train = [
            r
            for r in rows
            if r["split"] == "train"
            and (training_source == "all" or r["source"] == training_source)
        ]
        if len(train) < 3 or len({r["nominal_length_nt"] for r in train}) < 2:
            continue

        def design(selected):
            return np.asarray(
                [[1.0, float(r["candidate_duration_ms"])] for r in selected]
            )

        coefficients = np.linalg.lstsq(
            design(train), [float(r["nominal_length_nt"]) for r in train], rcond=None
        )[0]
        for evaluated in sources:
            val = [
                r
                for r in rows
                if r["split"] == "validation" and r["source"] == evaluated
            ]
            if not val:
                continue
            target = np.asarray([float(r["nominal_length_nt"]) for r in val])
            prediction = np.maximum(0, design(val) @ coefficients)
            result.append(
                {
                    "train_source": training_source,
                    "validation_source": evaluated,
                    "train_reads": len(train),
                    "validation_reads": len(val),
                    "nominal_target_mean_absolute_discrepancy_nt": float(
                        np.abs(prediction - target).mean()
                    ),
                    "nominal_target_bias_nt": float((prediction - target).mean()),
                    "coefficients_intercept_nt_slope_nt_per_ms": coefficients.tolist(),
                }
            )
    return {
        "scope": "small_selected_main_weak_train_validation_only",
        "fits": result,
        "limitations": (
            "selection/QC bias; source is not independentl"
            "y confirmed sequencing batch; no causal short"
            "cut or accuracy claim"
        ),
    }


def export_views(plan: dict, output: Path) -> dict:
    """Keep every metadata UUID in the ledger and only audited survivors in views."""
    from review import render_gallery, render_report

    from holypoly.training.data import load_training_manifest
    from holypoly.training.sequence_data import load_sequence_manifest

    if not (output / "signal_summary.json").is_file():
        raise ValueError("bounded signal audit must complete before export")
    if (output / "export_summary.json").exists():
        raise FileExistsError("export already complete; never overwrite a view")
    if sha256(Path(plan["reference"])) != plan["reference_sha256"]:
        raise ValueError("reference changed since plan")
    db = sqlite3.connect(output / "catalog.sqlite")
    db.row_factory = sqlite3.Row
    evidence = [
        json.loads(r[0])
        for r in db.execute(
            "SELECT evidence FROM signal_evidence ORDER BY source,read_id"
        )
    ]
    main = [length_row(r, plan) for r in evidence if r["pool"] == "main_weak"]
    fields = list(FIELDS) + [
        "source",
        "pool",
        "candidate_duration_ms",
        "completeness_status",
        "independent_length_status",
        "rank",
    ]
    manifest = output / "length_manifest.tsv"
    write_table(manifest, main, fields)
    records = load_training_manifest(manifest) if main else ()
    for pool in ("challenge", "long_candidate", "technical_failure"):
        write_table(
            output / (pool + ".tsv"),
            [r for r in evidence if r["pool"] == pool],
            list(dict.fromkeys(k for r in evidence for k in r)),
        )
    balanced, coverage = balanced_view(main, plan)
    write_table(output / "balanced_length_manifest.tsv", balanced, fields)
    write_table(output / "coverage.tsv", coverage)
    if balanced:
        load_training_manifest(output / "balanced_length_manifest.tsv")
    accepted = {r["read_id"] for r in main}
    sequences = []
    for row in read_table(output / "head_sequence_evidence.tsv"):
        if row["read_id"] in accepted:
            sequences.append(
                {
                    **row,
                    "manifest_version": VERSION,
                    "label_source": LABEL_SOURCE,
                    "boundary_source": BOUNDARY_SOURCE,
                    "source_manifest_sha256": sha256(manifest),
                    "reference_sha256": plan["reference_sha256"],
                }
            )
    sequence_fields = [
        "manifest_version",
        "read_id",
        "pod5_path",
        "split",
        "orientation",
        "raw_signal_length",
        "chunk_start_sample",
        "chunk_end_sample",
        "sequence_target",
        "reference_start_base",
        "reference_end_base",
        "label_source",
        "boundary_source",
        "source_manifest_sha256",
        "reference_sha256",
    ]
    sequence_path = output / "sequence_manifest.tsv"
    write_table(sequence_path, sequences, sequence_fields)
    if sequences:
        load_sequence_manifest(
            sequence_path,
            records,
            source_manifest_sha256=sha256(manifest),
            data_root=Path(plan["data_root"]),
        )
    # Stream millions of metadata rows, without materializing them or revisiting BAM.
    cursor = db.execute(
        "SELECT source,read_id,split,split_origin,meta"
        "data_status,signal_status,pool FROM reads ORD"
        "ER BY source,read_id"
    )
    with (output / "split_registry.tsv").open("x", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow([v[0] for v in cursor.description])
        writer.writerows(cursor)
    counts = [
        dict(r)
        for r in db.execute(
            "SELECT source,split,pool,COUNT(*) n FROM reads GROUP BY source,split,pool"
        )
    ]
    db.close()
    train_val = {r["split"] for r in main} >= {"train", "validation"}
    joint_splits = {r["split"] for r in sequences} >= {"train", "validation"}
    summary = {
        "pipeline_execution": "complete_for_full_metadata_and_bounded_signal_pilot",
        "all_signal_QC_complete": False,
        "main_weak_reads": len(main),
        "main_weak_splits": dict(Counter(r["split"] for r in main)),
        "pools": dict(Counter(r["pool"] for r in evidence)),
        "balanced_length_reads": len(balanced),
        "paired_sequence_reads": len(sequences),
        "length_schema_valid": bool(records),
        "joint_schema_valid": bool(sequences),
        "length_train_validation_available": train_val,
        "joint_train_validation_available": train_val and joint_splits,
        "scientifically_validated_training_ready": False,
        "test_signals_inspected": 0,
        "manual_review_completed": 0,
        "read_level_true_length_measurements": 0,
        "pending": [
            "manual boundary/adapter/truncation review",
            "construct end and 150 nt head difference confirmation",
            "independent read-level length measurements",
            "independent batch generalization and shortcut validation",
        ],
        "timing_reference": "disabled_no_validated_reference",
        "metadata_pool_counts": counts,
        "length_manifest_sha256": sha256(manifest),
        "sequence_manifest_sha256": sha256(sequence_path),
    }
    save_json(output / "duration_probe.json", duration_probe(main))
    render_gallery(output, evidence)
    render_report(output, summary, coverage)
    snapshot = output / "final_source_snapshot"
    snapshot.mkdir(exist_ok=False)
    hashes = {}
    for path in sorted(ROOT.iterdir()):
        if path.is_file() and path.suffix in {".py", ".sh", ".json", ".md"}:
            (snapshot / (path.name + ".txt")).write_bytes(path.read_bytes())
            hashes[path.name] = sha256(path)
    save_json(snapshot / "sha256.json", hashes)
    save_json(output / "export_summary.json", summary)
    return summary

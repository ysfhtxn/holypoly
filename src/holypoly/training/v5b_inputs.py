"""Bind V5-A audits to the exact archived pair of timing-valid manifests."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from holypoly.datasets.prepare_sequence import sha256
from holypoly.training.data import PolyTrainingRecord
from holypoly.training.dataset_bundle import (
    V5_A_SUMMARY,
    V5_A_WORKFLOW,
    resolve_dataset_bundle,
)
from holypoly.training.v5b_sampling import Member


@dataclass(frozen=True)
class Inputs:
    """Verified archive inputs. Never use the archive's trained checkpoint."""

    dataset: Path
    length: Path
    sequence: Path
    model: Path
    weights: Path
    hashes: dict[str, str]
    excluded: int
    total: int
    split_counts: dict[str, int]
    pod5_root: Path | None


def resolve_inputs(dataset: Path, provenance: Path, work: Path, data: Path) -> Inputs:
    """Verify parent length, head, timing and audit digests before joining reads."""
    _, _, width = resolve_dataset_bundle(
        dataset, work_root=work, data_root=data, expected_workflow=V5_A_WORKFLOW
    )
    dataset = (work / dataset).resolve()
    info = json.loads((dataset / V5_A_SUMMARY).read_text())
    saved = json.loads(provenance.read_text())
    if (
        width != 12000
        or saved["split"] != "validation"
        or saved["labels"] != "construct_nominal_weak_supervision"
        or saved["joint_config"]["s_local_source"] != "manifest_s_local"
    ):
        raise ValueError("expected archived validation with embedded original timing")

    def external(path: Path) -> Path:
        """Restrict archived input paths to the configured working tree."""
        value = (work / path).resolve(strict=True)
        if not value.is_relative_to(work) or value.is_relative_to(data):
            raise ValueError("unsafe V5-B input path")
        return value

    paths = {
        k: external(Path(saved["files"][k]))
        for k in (
            "length_manifest",
            "sequence_manifest",
            "model_config",
            "bonito_weights",
        )
    }
    length = paths["length_manifest"]
    sequence = paths["sequence_manifest"]
    model = paths["model_config"].parent
    if (
        sequence.parent != length.parent
        or paths["model_config"].name != "config.toml"
        or paths["bonito_weights"].parent != model
    ):
        raise ValueError("mismatched V5-B archive directories")
    summary = external(length.parent / "summary.json")
    parent = json.loads(summary.read_text())
    hashes = {
        "provenance": sha256(provenance),
        "parent": sha256(summary),
        "v5_a_dataset": sha256(dataset / V5_A_SUMMARY),
    }
    pod5_root = None
    if "run_summary" in saved["files"]:
        run_summary = external(Path(saved["files"]["run_summary"]))
        hashes["run_summary"] = sha256(run_summary)
        if hashes["run_summary"] != saved["sha256"]["run_summary"]:
            raise ValueError("archived run summary hash mismatch")
        value = json.loads(run_summary.read_text()).get("pod5_root")
        if value:
            pod5_root = Path(value)
            if not pod5_root.is_absolute():
                raise ValueError("expected absolute archived POD5 root")
    for key in paths:
        hashes[key] = saved["sha256"][key]
    if sha256(model / "config.toml") != hashes["model_config"]:
        raise ValueError("archived model config hash mismatch")
    for key, source in (
        ("length_manifest", "source_length_sha256"),
        ("sequence_manifest", "source_sequence_sha256"),
        ("timing_reference_manifest", "timing_table_sha256"),
    ):
        if not (
            parent[source]
            == info["artifacts"][key]["sha256"]
            == info["source_artifacts"][key]["sha256"]
        ):
            raise ValueError(f"V5-A and archive have different upstream {key}")
        hashes[source] = parent[source]
    for key in ("quality", "read_audit"):
        hashes[key] = info["artifacts"][key]["sha256"]
    return Inputs(
        dataset,
        length,
        sequence,
        model,
        paths["bonito_weights"],
        hashes,
        parent["excluded_missing_s_local"],
        info["counts"]["all"]["reads"],
        parent["length_split_counts"],
        pod5_root,
    )


def join_audit(
    source: Inputs, records: Sequence[PolyTrainingRecord]
) -> tuple[dict[str, Member], dict[str, int]]:
    """Match by ID, retaining counts and reasons for every omitted timing failure."""
    indexed = {r.read_id: r for r in records}
    if (
        len(indexed) != len(records)
        or Counter(r.split.value for r in records) != source.split_counts
    ):
        raise ValueError("archived split counts or unique IDs disagree")
    quality: dict[str, tuple[str, str, str]] = {}
    with (source.dataset / "quality.tsv").open(newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            uid = row["read_id"]
            if not uid or uid in quality:
                raise ValueError("duplicate or blank quality ID")
            tier, speed, reason = (
                row[k]
                for k in ("quality_tier", "speed_reliability", "timing_failure_reason")
            )
            if tier not in ("tier_1", "tier_2", "tier_3"):
                raise ValueError("unknown V5-A tier")
            record = indexed.get(uid)
            if record is None:
                if row["s_local"] or speed != "missing" or not reason:
                    raise ValueError("unexplained omission from archived cohort")
            elif (
                reason
                or speed not in ("stable", "variable")
                or (speed == "variable" and tier != "tier_3")
                or record.s_local is None
                or not math.isclose(record.s_local, float(row["s_local"]), rel_tol=1e-7)
                or (record.chunk_start_sample, record.chunk_end_sample)
                != (int(row["start_sample"]), int(row["end_sample"]))
            ):
                raise ValueError("inconsistent V5-A timing, tier or sample interval")
            quality[uid] = (tier, speed, reason)
    if len(quality) != source.total:
        raise ValueError("V5-A quality count mismatch")
    members: dict[str, Member] = {}
    excluded: Counter[str] = Counter()
    with (source.dataset / "read_audit.tsv").open(newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            uid = row["read_id"]
            item = quality.pop(uid, None)
            if item is None:
                raise ValueError("missing quality or duplicate audit ID")
            tier, speed, reason = item
            if row["quality_tier"] != tier or row["timing_failure_reason"] != reason:
                raise ValueError("quality and audit disagree")
            if reason:
                excluded[f"{row['split']}:{reason}"] += 1
                continue
            record = indexed[uid]
            nt = int(row["nominal_length_nt"])
            if (
                nt != record.nominal_length_nt
                or record.training_length_nt != nt
                or row["split"] != record.split.value
                or row["pod5_file_id"] != record.pod5_file_id
                or row["label_status"] != record.label_status.value
                or row["label_source"] != record.label_source
                or record.orientation != "forward"
                or record.label_status.value
                != ("zero_nt" if nt == 0 else "poly_present")
            ):
                raise ValueError("archive and audit have different labels or source")
            members[uid] = Member(
                uid,
                nt,
                tier,
                speed,
                record.pod5_file_id,
                row["zero_control"] == "hard_negative",
            )
    if (
        quality
        or members.keys() != indexed.keys()
        or excluded.total() != source.excluded
    ):
        raise ValueError("incomplete V5-A join or missing timing count mismatch")
    return members, dict(excluded)

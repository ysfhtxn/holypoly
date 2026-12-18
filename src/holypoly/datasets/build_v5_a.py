"""Build V5-A from a matched forward V4 dataset. Read-only unless --run."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path
from typing import TYPE_CHECKING, Any

from holypoly.core.config import load_config
from holypoly.datasets.platform_quality_v2 import ContinuityConfig
from holypoly.datasets.prepare import HEAD_POLY_VERSION, write_table
from holypoly.datasets.prepare_sequence import sha256
from holypoly.datasets.quality_v5_a import (
    RISK_FLAGS,
    AuditRules,
    grade_quality,
    measure_signal,
)
from holypoly.datasets.timing_v5_a import Timing, audit_timing, source_speeds
from holypoly.inference.timing_reference import TimingWindowConfig
from holypoly.training.dataset_bundle import (
    V5_A_SUMMARY,
    V5_A_WORKFLOW,
    resolve_dataset_bundle,
)

if TYPE_CHECKING:
    from holypoly.training.data import PolyTrainingRecord

PROJECT = Path(__file__).resolve().parents[3]
FILES = {
    "length_manifest": "length/manifest.tsv",
    "sequence_manifest": "sequence/sequence_manifest.tsv",
    "timing_reference_manifest": "timing/timing_reference.tsv",
    "timing_reference_summary": "timing/summary.json",
    "quality": "quality.tsv",
    "read_audit": "read_audit.tsv",
}
QUALITY_FIELDS = (  # noqa: SIM905 -- Compact table schema.
    "read_id start_sample end_sample status failure_reason sample_rate_hz "
    "acquisition_sha256 quality_version grade stable accepted reason "
    "candidate_count support_count crossing_count intervals crossings endpoint "
    "original_head_gap_ms original_tail_gap_ms left_transition right_transition "
    "bad_fraction median_spread tight_count tight_iou tight_shift_ms loose_count "
    "loose_iou loose_shift_ms original_spans recovered_spans level_spans "
    "median_levels_pa matching_spans rediscovered level_calibrated "
    "duration_supported level_supported evidence_reason added_samples "
    "candidate_duration_ms platform_start_sample platform_end_sample "
    "platform_count platform_duration_ms head_gap_ms tail_gap_ms "
    "platform_coverage platform_continuity platform_stability platform_mad_pa "
    "platform_gaps_ms unstable_runs_ms s_local speed_source speed_window_count "
    "speed_windows speed_median speed_log_sd speed_iqr speed_outlier_fraction "
    "speed_reliability timing_failure_reason platform_over_speed "
    "move_anchor_count move_anchor_fraction move_anomaly_spans "
    "move_anomaly_fraction move_failure_reason "
).split() + [*RISK_FLAGS, "risk_flags", "quality_tier", "tier_reasons"]
AUDIT_FIELDS = (
    "read_id",
    "split",
    "pod5_file_id",
    "nominal_length_nt",
    "label_source",
    "label_status",
    "status",
    "failure_reason",
    "timing_failure_reason",
    "level_supported",
    "evidence_reason",
    "risk_flags",
    "quality_tier",
    "tier_reasons",
    "zero_control",
    "zero_conflict",
)


def build_parser() -> argparse.ArgumentParser:
    """Expose a separate command with explicit cohort and scan budgets."""
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        "config",
        "data-root",
        "work-root",
        "source-sequence-manifest",
        "s-local-manifest",
        "dorado-bam",
    ):
        parser.add_argument("--" + key, type=Path)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--source-dataset", type=Path, help="Completed V4 directory")
    sources.add_argument("--source-manifest", type=Path, help="V4 length TSV")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--calibration",
        type=Path,
        default=PROJECT / "configs/platform_quality_polyA2p5per_v2.json",
    )
    parser.add_argument(
        "--rules-json", type=Path, default=PROJECT / "configs/dataset_v5_a.json"
    )
    parser.add_argument(
        "--max-reads",
        type=int,
        default=100,
        help="Refuse larger cohorts. Never truncate or resample V4",
    )
    parser.add_argument(
        "--max-records",
        type=int,
        default=10_000,
        help="BAM prefix for timing. 0 explicitly scans the whole BAM",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--no-progress", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--dry-run", action="store_true", help="Read-only default")
    return parser


def _fingerprint(path: Path) -> dict[str, int]:
    """Record input size and modification time without hashing raw data."""
    stat = path.stat()
    return dict(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)


def _source_files(
    args: argparse.Namespace,
    work: Path,
    data: Path,
    configured: dict[Path, Path],
) -> dict[str, Path]:
    """Resolve a completed directory or an explicitly matched historical TSV pair."""

    def metadata(path: Path) -> Path:
        """Reject redirected metadata outside the external work tree."""
        path = (work / path).resolve(strict=True)
        if (
            not path.is_relative_to(work)
            or path.is_relative_to(data)
            or not path.is_file()
        ):
            raise ValueError(
                "source metadata must be inside work_root outside raw data"
            )
        return path

    if args.source_dataset is not None:
        if args.source_sequence_manifest is not None:
            raise ValueError("give either a dataset or a pair of manifests")
        workflow, subdir, size = resolve_dataset_bundle(
            args.source_dataset, work_root=work, data_root=data
        )
        if (
            workflow not in ("head-poly-dataset", "head-free-platform-qc-v1")
            or size != 12000
        ):
            raise ValueError("expected a V4 full raw-edge dataset with 12000 samples")
        base = (work / args.source_dataset / subdir).resolve()
        length = metadata(base / FILES["length_manifest"])
        sequence = metadata(base / FILES["sequence_manifest"])
        timing = base / FILES["timing_reference_manifest"]
        if workflow == "head-poly-dataset":
            artifact = json.loads((base / "dataset.json").read_text())["artifacts"].get(
                "timing_reference_manifest"
            )
            if artifact and (
                artifact["path"] != str(timing)
                or artifact["sha256"] != sha256(metadata(timing))
            ):
                raise ValueError("source timing artifact mismatch")
    else:
        if args.source_sequence_manifest is None:
            raise ValueError("--source-manifest requires --source-sequence-manifest")
        length = metadata(args.source_manifest)
        sequence = metadata(args.source_sequence_manifest)
        timing = None
    table = args.s_local_manifest or configured.get(length.relative_to(work))
    if table is None and timing is not None and timing.exists():
        table = timing
    sources = dict(length_manifest=length, sequence_manifest=sequence)
    if table is not None:
        table = metadata(table)
        sources.update(
            timing_reference_manifest=table,
            timing_reference_summary=metadata(table.parent / "summary.json"),
        )
    return sources


def _validate(
    sources: dict[str, Path],
    data: Path,
    pod_root: Path | None,
) -> tuple[tuple[PolyTrainingRecord, ...], int]:
    """Require validated V4 targets and paired reference-head provenance."""
    from holypoly.training.data import load_training_manifest
    from holypoly.training.run_validation import validate_manifest_sources
    from holypoly.training.sequence_data import load_sequence_manifest

    manifest = sources["length_manifest"]
    if manifest.suffix.lower() == ".csv":
        raise ValueError("V5-A requires a V4 TSV for byte-identical copying")
    records = load_training_manifest(manifest)
    with manifest.open(newline="") as handle:
        raw = csv.DictReader(handle, delimiter="\t")
        for row, source in zip(records, raw, strict=True):
            if (
                row.manifest_version != HEAD_POLY_VERSION
                or row.orientation != "forward"
                or row.poly_type == "polyT"
                or row.model_input_samples != 12000
                or row.head_boundary_sample != row.chunk_start_sample
                or row.chunk_end_sample != row.raw_signal_length
                or not row.nominal_length_nt.is_integer()
            ):
                raise ValueError(
                    "requires forward V4 polyA/zero_nt full raw-edge, width 12000"
                )
            for key in ("pod5_path", "bam_path"):
                if source.get(key) and not Path(source[key]).expanduser().is_absolute():
                    raise ValueError("relative raw paths would change on manifest copy")
            for key, expected in (
                ("candidate_start_sample", row.chunk_start_sample),
                ("candidate_end_sample", row.chunk_end_sample),
            ):
                if source.get(key) and int(source[key]) != expected:
                    raise ValueError("V4 candidate differs from the raw-edge chunk")
    validate_manifest_sources(records, data_root=data, pod5_root=pod_root)
    sequences = load_sequence_manifest(
        sources["sequence_manifest"],
        records,
        source_manifest_sha256=sha256(manifest),
        data_root=data,
        pod5_root=pod_root,
    )
    return records, len(sequences)


def _measure_batch(
    reader: Any,
    batch: Sequence[PolyTrainingRecord],
    timings: dict[str, Timing],
    cfg: ContinuityConfig,
    rules: AuditRules,
    pool: ProcessPoolExecutor,
) -> Iterator[dict[str, Any]]:
    """Read selected UUIDs only. Never pass manifest labels or splits to workers."""
    rows = {
        r.read_id: dict(
            read_id=r.read_id,
            start_sample=r.chunk_start_sample,
            end_sample=r.chunk_end_sample,
            status="failure",
            failure_reason="missing_pod5_read",
            **timings[r.read_id].fields,
        )
        for r in batch
    }
    tasks = {}
    seen = set()
    for rec in reader.reads(selection=list(rows), missing_ok=True):
        uid = str(rec.read_id)
        if uid in seen or uid not in rows:
            raise ValueError("unexpected or duplicate POD5 read_id")
        seen.add(uid)
        row = rows[uid]
        if rec.num_samples != row["end_sample"]:
            row["failure_reason"] = "pod5_length_mismatch"
            continue
        try:
            acquisition = rec.run_info.acquisition_id or ""
            fs = float(rec.run_info.sample_rate)
            signal = rec.signal_pa
        except (ValueError, RuntimeError) as error:
            row["failure_reason"] = str(error) or "signal_decode_failure"
            continue
        row.update(
            sample_rate_hz=fs,
            acquisition_sha256=hashlib.sha256(acquisition.encode()).hexdigest()
            if acquisition
            else "",
        )
        tasks[uid] = pool.submit(
            measure_signal,
            signal,
            fs,
            row["start_sample"],
            row["end_sample"],
            acquisition,
            cfg,
            rules,
            timings[uid].anchors,
            row["s_local"],
        )
    for uid, row in rows.items():
        if uid in tasks:
            try:
                result = tasks[uid].result()
            except ValueError as error:
                row["failure_reason"] = str(error)
            else:
                if row.get("move_failure_reason"):
                    result.pop("move_failure_reason", None)
                row.update(result, status="ok", failure_reason="")
        grade_quality(row, rules)
        yield {
            key: json.dumps(value, allow_nan=False)
            if isinstance(value := row.get(key), list)
            else value
            for key in QUALITY_FIELDS
        }


def _quality_rows(
    records: tuple[PolyTrainingRecord, ...],
    timings: dict[str, Timing],
    cfg: ContinuityConfig,
    rules: AuditRules,
    workers: int,
) -> Iterator[dict[str, Any]]:
    """Bound decoded signals independently of cohort size."""
    import pod5

    groups: dict[Path, list[PolyTrainingRecord]] = defaultdict(list)
    for record in records:
        groups[record.pod5_path].append(record)
    size = 2 * workers
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("spawn")
    ) as pool:
        for path, group in groups.items():
            with pod5.Reader(path) as reader:
                for start in range(0, len(group), size):
                    yield from _measure_batch(
                        reader, group[start : start + size], timings, cfg, rules, pool
                    )


def _zero_control(row: dict[str, str]) -> str:
    """Describe evidence after the label join, without inferring completeness."""
    if (
        row["status"] != "ok"
        or row["level_calibrated"] != "True"
        or row["grade"] == "uninformative"
    ):
        return "unknown"
    if row["level_supported"] == "True":
        return "hard_negative"
    if row["cross_head_platform"] == "True" or row["timing_failure_reason"]:
        return "review"
    if row["evidence_reason"] == "too_short" or row["grade"] == "weak":
        return "short_or_weak_background"
    return "no_level_support"


def _join(
    quality: Path,
    records: tuple[PolyTrainingRecord, ...],
    counts: dict[str, Any],
) -> Iterator[dict[str, Any]]:
    """Associate saved evidence by ID exactly once, then count all source groups."""
    pending = {record.read_id: record for record in records}
    with quality.open(newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            source = pending.pop(row["read_id"], None)
            if source is None or (int(row["start_sample"]), int(row["end_sample"])) != (
                source.chunk_start_sample,
                source.chunk_end_sample,
            ):
                raise ValueError("duplicate, unexpected or mismatched quality row")
            zero = source.label_status == "zero_nt"
            control = _zero_control(row) if zero else ""
            conflict = (
                control == "hard_negative" if zero and control != "unknown" else None
            )
            nominal = int(source.nominal_length_nt)
            linked = dict(
                {key: row.get(key) for key in AUDIT_FIELDS},
                nominal_length_nt=nominal,
                split=source.split.value,
                label_source=source.label_source,
                label_status=source.label_status.value,
                pod5_file_id=source.pod5_file_id,
                zero_control=control,
                zero_conflict=conflict,
            )
            for key in (
                "all",
                f"split:{source.split}",
                f"nominal:{nominal}",
                f"pod5:{source.pod5_file_id}",
                f"split_nominal:{source.split}:{nominal}",
                f"pod5_nominal:{source.pod5_file_id}:{nominal}",
            ):
                group = counts.setdefault(key, Counter())
                group.update(
                    [
                        "reads",
                        row["status"],
                        row["quality_tier"],
                        "evidence:" + (row["evidence_reason"] or "failure"),
                        "speed:" + row["speed_reliability"],
                    ]
                )
                group.update(json.loads(row["risk_flags"]))
                if control:
                    group["zero:" + control] += 1
                if conflict:
                    group["zero_conflict"] += 1
                if row["timing_failure_reason"]:
                    group["timing_failure"] += 1
                if row["level_supported"] == "True":
                    group["level_supported"] += 1
                if row["duration_supported"] == "True":
                    group["duration_supported"] += 1
                if row["level_calibrated"] == "False":
                    group["uncalibrated"] += 1
                if row["failure_reason"]:
                    group["failure:" + row["failure_reason"]] += 1
            yield linked
    if pending:
        raise ValueError("quality table must retain every V4 read")


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Report costs first, then create an independent, verifiable metadata bundle."""
    from tqdm import tqdm

    from holypoly.training.run_validation import git_commit

    if args.max_reads < 1 or args.max_records < 0 or args.workers < 1:
        raise ValueError("invalid read/record budget or worker count")
    config = load_config(
        args.config, cli_data_root=args.data_root, cli_work_root=args.work_root
    )
    if config.paths.data_root is None or config.paths.work_root is None:
        raise ValueError("configure existing data_root and work_root")
    data, work = config.paths.data_root.resolve(), config.paths.work_root.resolve()
    pod_root = config.paths.resolve_pod5_root()
    dest = work / args.output_dir
    output = dest.resolve()
    if not data.is_dir() or not work.is_dir():
        raise ValueError("configure existing data_root and work_root")
    if (
        work.is_relative_to(data)
        or work.is_relative_to(PROJECT)
        or output == work
        or not output.is_relative_to(work)
        or output.is_relative_to(data)
        or output.is_relative_to(PROJECT)
        or dest.is_symlink()
        or output.exists()
    ):
        raise ValueError("choose a new external work-root output outside raw data")
    cfg = ContinuityConfig(**json.loads(args.calibration.read_text()))
    rules = AuditRules(**json.loads(args.rules_json.read_text()))
    sources = _source_files(args, work, data, config.joint_s_local_manifests)
    if args.source_dataset and output.is_relative_to(
        (work / args.source_dataset).resolve()
    ):
        raise ValueError("output must not modify the source dataset")
    hashes = {key: sha256(path) for key, path in sources.items()}
    records, n_sequence = _validate(sources, data, pod_root)
    saved = source_speeds(
        sources.get("timing_reference_manifest"), records, sources["length_manifest"]
    )
    if args.dorado_bam is not None:
        bam = (data / args.dorado_bam).resolve(strict=True)
    else:
        bams = {row.bam_path for row in records}
        source_bam = records[0].bam_path
        if len(bams) != 1 or source_bam is None:
            raise ValueError("supply one --dorado-bam for this cohort")
        bam = source_bam.resolve(strict=True)
    if not bam.is_relative_to(data) or not bam.is_file():
        raise ValueError("BAM must be inside data_root")
    raw = {path: _fingerprint(path) for path in {bam, *(r.pod5_path for r in records)}}
    summary: dict[str, Any] = dict(
        workflow=V5_A_WORKFLOW,
        status="planned",
        output_dir=str(output),
        reads=len(records),
        sequence_reads=n_sequence,
        manifest_version=HEAD_POLY_VERSION,
        label_source="construct_nominal_weak_supervision",
        coordinates="raw samples [start,end), zero-based",
        source_artifacts={
            key: dict(path=str(path), sha256=hashes[key])
            for key, path in sources.items()
        },
        raw_inputs={str(path): info for path, info in raw.items()},
        implementation_sha256={
            name: sha256(Path(__file__).with_name(name))
            for name in (
                "build_v5_a.py",
                "quality_v5_a.py",
                "timing_v5_a.py",
                "platform_quality.py",
                "platform_quality_v2.py",
                "strict_poly_candidates.py",
            )
        },
        settings=dict(
            chunk_size_samples=12000,
            timing_windows=asdict(TimingWindowConfig()),
            calibration=asdict(cfg),
            rules=asdict(rules),
            calibration_sha256=sha256(args.calibration),
            rules_sha256=sha256(args.rules_json),
            max_reads=args.max_reads,
            max_records=args.max_records,
            workers=args.workers,
        ),
        resources=dict(
            bam_bytes_upper_bound=bam.stat().st_size,
            bam_passes=1,
            pod5_reads=len(records),
            signal_float32_bytes=4 * sum(r.raw_signal_length for r in records),
            output_estimate_bytes=sum(f.stat().st_size for f in sources.values())
            + len(records) * 3000,
            cpu_workers=args.workers,
            gpu=False,
            memory="per-read metadata and anchors, 2 signals in flight per worker",
            runtime="small prefix: seconds/minutes, large cohorts: minutes/hours",
        ),
        limitations=[
            "Inherited V4 splits. No read-level truth or inferred completeness.",
            "Audit-only tiers and flags. No sampling or loss changes.",
            "Timing and duplicate checks cover only the scanned BAM prefix.",
        ],
    )
    print(json.dumps(summary, indent=2), file=sys.stderr, flush=True)
    if not args.run:
        return summary
    if len(records) > args.max_reads:
        raise ValueError("V4 exceeds --max-reads, refusing to truncate the cohort")
    summary.update(
        status="building",
        started_utc=datetime.now(UTC).isoformat(),
        command=sys.argv,
        git_commit=git_commit(PROJECT),
        bonito_commit=git_commit(PROJECT / "src/bonito"),
        python=sys.version,
        versions={name: version(name) for name in ("numpy", "pysam", "pod5")},
    )
    output.mkdir(parents=True)
    metadata = output / V5_A_SUMMARY

    def save() -> None:
        """Prevent incomplete bundles from passing the training preflight."""
        metadata.write_text(
            json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )

    save()
    try:
        timings, scanned = audit_timing(
            bam, records, saved, rules, args.max_records, not args.no_progress
        )
        summary.update(records_scanned=scanned, counts={})
        quality = output / FILES["quality"]
        rows = _quality_rows(records, timings, cfg, rules, args.workers)
        with tqdm(
            rows, total=len(records), desc="V5-A signal", disable=args.no_progress
        ) as progress:
            write_table(quality, progress, QUALITY_FIELDS)
        write_table(
            output / FILES["read_audit"],
            _join(quality, records, summary["counts"]),
            AUDIT_FIELDS,
        )
        artifacts = {}
        for key in [*sources, "quality", "read_audit"]:
            target = output / FILES[key]
            if key in sources:
                target.parent.mkdir(exist_ok=True)
                shutil.copyfile(sources[key], target)
            digest = sha256(target)
            if key in sources and digest != hashes[key]:
                raise ValueError(f"source changed during review: {key}")
            artifacts[key] = dict(path=str(target), sha256=digest)
        if any(_fingerprint(path) != before for path, before in raw.items()):
            raise ValueError("BAM or POD5 changed during review")
        summary.update(status="complete", artifacts=artifacts)
    except Exception as error:
        summary.update(status="failed", error=str(error))
        raise
    finally:
        summary.update(finished_utc=datetime.now(UTC).isoformat())
        save()
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    """Run the opt-in V5-A builder without invoking training."""
    try:
        result = run(build_parser().parse_args(argv))
    except (OSError, ValueError, KeyError, RuntimeError, TypeError) as exc:
        print(f"V5-A build failed: {exc}", file=sys.stderr)
        return 2
    if result["status"] == "complete":
        print(json.dumps(result["counts"]["all"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

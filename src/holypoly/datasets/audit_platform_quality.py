"""Write a separate, bounded platform-quality report for forward raw-edge rows."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from itertools import islice
from multiprocessing import get_context
from pathlib import Path
from typing import Any

from holypoly.core.config import load_config
from holypoly.datasets.platform_quality_v2 import (
    ContinuityConfig,
    assess_platform_quality,
)

_REQUIRED = {
    "read_id",
    "pod5_path",
    "orientation",
    "chunk_start_sample",
    "chunk_end_sample",
    "raw_signal_length",
    "head_excluded",
}
_FIELDS = (
    "grade",
    "accepted",
    "reason",
    "support_count",
    "crossing_count",
    "endpoint",
    "quality_version",
    "original_spans",
    "recovered_spans",
    "level_spans",
    "median_levels_pa",
    "matching_spans",
    "rediscovered",
    "level_calibrated",
    "duration_supported",
    "level_supported",
    "evidence_reason",
    "added_samples",
)


def _inputs(path: Path, root: Path, limit: int) -> list[dict[str, Any]]:
    """Read only the requested prefix. Keep no target or model columns."""
    if limit < 1:
        raise ValueError("max-reads must be positive")
    rows = []
    seen = set()
    with path.open(newline="") as handle:
        reader = csv.DictReader(
            handle, delimiter="," if path.suffix == ".csv" else "\t"
        )
        missing = _REQUIRED - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"missing fields: {sorted(missing)}")
        for row in islice(reader, limit):
            uid = row["read_id"]
            if not uid or uid in seen:
                raise ValueError("missing or duplicate read_id")
            seen.add(uid)
            pod = Path(row["pod5_path"])
            source = (root / pod).resolve(strict=True)
            if (
                not source.is_relative_to(root)
                or not source.is_file()
                or source.suffix != ".pod5"
            ):
                raise ValueError("invalid POD5 input or outside pod5-root")
            left, right = int(row["chunk_start_sample"]), int(row["chunk_end_sample"])
            entry = dict(
                read_id=uid,
                pod5_path=source,
                start_sample=left,
                end_sample=right,
                status="failure",
                failure_reason="",
            )
            if row["orientation"] != "forward":
                entry["failure_reason"] = "unsupported_orientation"
            elif (
                row["head_excluded"].lower() != "true"
                or not 0 <= left < right == int(row["raw_signal_length"])
                or (
                    row.get("head_boundary_sample")
                    and int(row["head_boundary_sample"]) != left
                )
            ):
                entry["failure_reason"] = "not_head_free_raw_edge"
            rows.append(entry)
    if not rows:
        raise ValueError("empty audit input")
    return rows


def _audit(rows: list[dict[str, Any]], cfg: ContinuityConfig, workers: int) -> None:
    """Read only listed IDs in bounded groups. Keep missing reads as failures."""
    import pod5

    groups: dict[Path, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if not row["failure_reason"]:
            groups[row["pod5_path"]].append(row)
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("spawn")
    ) as pool:
        for source, items in groups.items():
            with pod5.Reader(source) as reader:
                for offset in range(0, len(items), 64):
                    pending = {r["read_id"]: r for r in items[offset : offset + 64]}
                    tasks = []
                    for rec in reader.reads(selection=list(pending), missing_ok=True):
                        row = pending.pop(str(rec.read_id))
                        if rec.num_samples != row["end_sample"]:
                            row["failure_reason"] = "length_mismatch"
                            continue
                        task = pool.submit(
                            assess_platform_quality,
                            rec.signal_pa,
                            float(rec.run_info.sample_rate),
                            row["start_sample"],
                            row["end_sample"],
                            acquisition_id=rec.run_info.acquisition_id,
                            continuity=cfg,
                        )
                        tasks.append((row, task))
                    for row in pending.values():
                        row["failure_reason"] = "missing_read"
                    for row, task in tasks:
                        try:
                            result = task.result()
                        except ValueError as exc:
                            row["failure_reason"] = str(exc)
                            continue
                        row["status"] = "ok"
                        for key in _FIELDS:
                            value = result.get(key)
                            row[key] = (
                                json.dumps(value) if isinstance(value, list) else value
                            )


def _output(work: Path, data: Path, root: Path, dest: Path) -> Path:
    """Require a fresh work directory separate from every source tree."""
    base = work.resolve(strict=True)
    target = dest.resolve()
    if (
        target == base
        or not target.is_relative_to(base)
        or target.is_relative_to(data.resolve(strict=True))
        or target.is_relative_to(root)
    ):
        raise ValueError("invalid output directory")
    if target.exists():
        raise FileExistsError(target)
    return target


def main(argv: Sequence[str] | None = None) -> None:
    """Evaluate a manifest subset, retaining unchanged source coordinates."""
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ["manifest", "pod5-root", "calibration", "output-dir"]:
        parser.add_argument("--" + option, type=Path, required=True)
    for option in ["config", "data-root", "work-root"]:
        parser.add_argument("--" + option, type=Path)
    parser.add_argument("--max-reads", type=int, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    start = datetime.now(UTC).isoformat()
    paths = load_config(
        args.config, cli_data_root=args.data_root, cli_work_root=args.work_root
    ).paths
    if paths.work_root is None or paths.data_root is None or args.workers < 1:
        raise ValueError("data-root, work-root and positive worker count required")
    root = args.pod5_root.resolve(strict=True)
    dest = _output(paths.work_root, paths.data_root, root, args.output_dir)
    config = args.calibration.read_bytes()
    cfg = ContinuityConfig(**json.loads(config))
    rows = _inputs(args.manifest, root, args.max_reads)
    _audit(rows, cfg, args.workers)
    dest.mkdir(parents=True)
    keys = (
        "read_id",
        "start_sample",
        "end_sample",
        "status",
        "failure_reason",
        *_FIELDS,
    )
    with (dest / "quality.tsv").open("x", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=keys, delimiter="\t", extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(
        start=start,
        end=datetime.now(UTC).isoformat(),
        manifest=str(args.manifest),
        max_reads=args.max_reads,
        n=len(rows),
        calibration_sha256=hashlib.sha256(config).hexdigest(),
        counts=Counter(r.get("evidence_reason", "failure") for r in rows),
    )
    with (dest / "summary.json").open("x") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()

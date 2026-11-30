"""Local experiment I/O, reproducible ranking and immutable split provenance."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
SPLITS = ("train", "validation", "test")


def save_json(path: Path, value: Any) -> None:
    """Write finite JSON once; never replace an earlier run's evidence."""
    with path.open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def read_table(path: Path) -> list[dict]:
    """Read an explicitly declared TSV."""
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def write_table(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    """Write a fresh TSV, including a header for empty output views."""
    if fields is None:
        fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fields, delimiter="\t")
        writer.writeheader()
        writer.writerows({key: row.get(key, "") for key in fields} for row in rows)


def sha256(path: Path) -> str:
    """Hash small metadata/code files only."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint(path: Path) -> dict:
    """Record source bytes and mtime without opening sequencing records."""
    stat = path.stat()
    return {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def within(path: Path, parent: Path, *, exists: bool = True) -> Path:
    """Resolve paths and reject symlink/path escapes before data access."""
    result = path.expanduser().resolve(strict=exists)
    if not result.is_relative_to(parent.resolve(strict=True)):
        raise ValueError(f"path outside declared root: {path}")
    return result


def fresh_output(path: Path, data_root: Path) -> Path:
    """Confine all generated real-read artifacts to this experiment's outputs."""
    boundary = ROOT / "outputs"
    result = path.resolve()
    if (
        boundary.resolve() != boundary
        or result == boundary
        or not result.is_relative_to(boundary)
        or result.is_relative_to(data_root.resolve())
        or result.exists()
    ):
        raise ValueError(
            "choose a new child of this experiment's outputs, outside raw data"
        )
    return result


def rank_read(read_id: str, seed: int, purpose: str = "sample") -> str:
    """Rank UUIDs without dependence on BAM order or candidate duration."""
    return hashlib.sha256(f"{seed}:{purpose}:{read_id}".encode()).hexdigest()


def new_split(read_id: str, seed: int) -> str:
    """Assign a stable 80/10/10 split independent of selected cohort composition."""
    fraction = int(rank_read(read_id, seed, "split")[:16], 16) / 2**64
    return "train" if fraction < 0.8 else "validation" if fraction < 0.9 else "test"


def historical_splits(paths: list[Path]) -> tuple[dict, list[dict]]:
    """Inherit consistent historical splits and quarantine conflicting UUIDs."""
    splits = defaultdict(set)
    inputs = []
    for path in paths:
        rows = read_table(path)
        seen = set()
        for row in rows:
            if row["read_id"] in seen or row["split"] not in SPLITS:
                raise ValueError("duplicate UUID or invalid historical split")
            seen.add(row["read_id"])
            splits[row["read_id"]].add(row["split"])
        inputs.append({"path": str(path), "sha256": sha256(path), "rows": len(rows)})
    return {
        key: next(iter(value)) if len(value) == 1 else "conflict"
        for key, value in splits.items()
    }, inputs


def finite_nonnegative(value: str) -> float:
    """Validate a length without equating its source with independent truth."""
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError("length must be finite and nonnegative")
    return number

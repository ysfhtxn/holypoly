"""Bounded diagnostic IO; all generated artifacts stay in this directory."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def output_path(path: Path) -> Path:
    """Reject symlinks escaping this experiment and the outputs directory itself."""
    resolved = path.resolve()
    boundary = (ROOT / "outputs").resolve()
    if boundary != ROOT / "outputs" or not resolved.is_relative_to(boundary):
        raise ValueError("outputs must stay inside this diagnostic directory")
    if resolved == boundary:
        raise ValueError("use a named experiment below outputs")
    return resolved


def table(path: Path) -> list[dict]:
    """Read an explicit TSV, without probing other data directories."""
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def save_table(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    """Create a TSV once; retain missing measurements as empty fields."""
    output_path(path)
    if not rows and not fields:
        raise ValueError("refusing to write an unspecified empty table")
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fields or list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def save_json(path: Path, value: dict) -> None:
    """Create an auditable JSON artifact without overwriting old runs."""
    output_path(path)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def digest(path: Path) -> str:
    """Checksum small metadata/code files, never an entire BAM."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def provenance() -> dict:
    """Record code versions and dirty state without exposing source diffs."""
    repo = ROOT.parent.parent
    return {
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True
        ).strip(),
        "git_dirty": bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=repo, text=True
            ).strip()
        ),
        "bonito_commit": subprocess.check_output(
            ["git", "-C", "src/bonito", "rev-parse", "HEAD"], cwd=repo, text=True
        ).strip(),
        "scripts_sha256": {p.name: digest(p) for p in sorted(ROOT.glob("*.py"))},
    }


def cohort(path: Path) -> list[dict]:
    """Use only prior read IDs, splits, weak targets and fixed durations.

    Existing head/reference features are deliberately discarded at this boundary.
    This table is a fixed-cohort experiment, not a new deployable dataset maker.
    """
    fields = ("read_id", "split", "nominal_length_nt", "candidate_samples")
    rows = [{field: row[field] for field in fields} for row in table(path)]
    if not rows or len({r["read_id"] for r in rows}) != len(rows):
        raise ValueError("empty cohort or duplicate/cross-split read ID")
    if {r["split"] for r in rows} != {"train", "validation"}:
        raise ValueError("require train and validation only; test prohibited")
    for row in rows:
        duration, target = (
            float(row["candidate_samples"]),
            float(row["nominal_length_nt"]),
        )
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("candidate duration must be positive")
        if not math.isfinite(target) or target < 0:
            raise ValueError("nominal weak targets must be nonnegative")
    return rows

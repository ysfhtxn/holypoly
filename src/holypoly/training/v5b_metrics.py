"""Validation-only V5-B reports against construct nominal weak labels."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from holypoly.training.v5b_sampling import Member


@dataclass(frozen=True)
class Prediction:
    """An unrounded estimate with the original shared status and audit attributes."""

    member: Member
    regression_length_nt: float
    shared_status: str

    @property
    def difference(self) -> float:
        """Return raw regression minus the construct nominal length in nt."""
        return self.regression_length_nt - self.member.nt


def write_json(path: Path, content: dict[str, Any]) -> None:
    """Write a new machine-readable report without replacing previous results."""
    with path.open("x", encoding="utf-8") as stream:
        json.dump(content, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _describe(rows: Sequence[Prediction]) -> dict[str, Any]:
    """Compute read-weighted weak-label agreements for one nonempty group."""
    n = len(rows)
    diff = np.array([row.difference for row in rows])
    absolute = np.abs(diff)
    wrong = sum(
        r.shared_status != ("zero_nt" if r.member.nt == 0 else "poly_present")
        for r in rows
    )
    return {
        "n": n,
        "mean_abs_nt": float(absolute.mean()),
        "median_abs_nt": float(np.median(absolute)),
        "bias_nt": float(diff.mean()),
        **{
            f"within_{limit}": float((absolute <= limit).mean()) for limit in (1, 5, 10)
        },
        "over_5_count": int((diff > 5).sum()),
        "over_10_count": int((diff > 10).sum()),
        "under_10_count": int((diff < -10).sum()),
        "over_5_rate": float((diff > 5).mean()),
        "over_10_rate": float((diff > 10).mean()),
        "status_wrong": wrong,
        "status_wrong_rate": wrong / n,
        "failure_count": sum(r.shared_status == "failure" for r in rows),
    }


def describe(rows: Sequence[Prediction]) -> dict[str, Any]:
    """Keep zero controls separate and weight positive nominal strata equally."""
    groups: dict[str, list[Prediction]] = defaultdict(list)
    for row in rows:
        m = row.member
        key = f"nt_{m.nt}"
        groups[key].append(row)
        for value in (m.tier, m.speed):
            groups[f"{key}/{value}"].append(row)
            if m.nt > 0:
                groups[f"positive/{value}"].append(row)
        if m.nt == 0:
            groups["zero/hard_negative" if m.hard_negative else "zero/other"].append(
                row
            )
        else:
            groups["positive"].append(row)
    metrics = {key: _describe(part) for key, part in groups.items()}
    positive = [
        metrics[f"nt_{n}"]
        for n in sorted({r.member.nt for r in rows if r.member.nt > 0})
    ]
    if not positive:
        raise ValueError("no positive validation strata")
    equal = {
        k: sum(x[k] for x in positive) / len(positive)
        for k in ("mean_abs_nt", "bias_nt", "within_1", "within_5", "within_10")
    }
    return {"equal_positive": equal, "groups": metrics}


def save_epoch(
    directory: Path, epoch: int, rows: Sequence[Prediction], sequence: dict[str, Any]
) -> dict[str, Any]:
    """Write all validation rows once and retain a compact summary in the run log."""
    with (directory / f"validation_{epoch:04d}.tsv").open("x", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(
            [
                "read_id",
                "split",
                "nominal_length_nt",
                "quality_tier",
                "speed_reliability",
                "pod5_file_id",
                "hard_negative",
                "label_source",
                "regression_length_nt",
                "shared_status",
            ]
        )
        for row in rows:
            m = row.member
            writer.writerow(
                [
                    m.read_id,
                    "validation",
                    m.nt,
                    m.tier,
                    m.speed,
                    m.file,
                    m.hard_negative,
                    "construct_nominal_weak_supervision",
                    row.regression_length_nt,
                    row.shared_status,
                ]
            )
    report = describe(rows)
    report.update(epoch=epoch, sequence=sequence)
    write_json(directory / f"metrics_{epoch:04d}.json", report)
    return dict(report["equal_positive"])


def paired(
    base: Sequence[Prediction],
    other: Sequence[Prediction],
    seed: int,
    draws: int = 2000,
) -> dict[str, Any]:
    """Resample paired validation differences within each positive nominal length."""
    indexed = {p.member.read_id: p for p in other}
    if (
        len(indexed) != len(other)
        or len(base) != len(other)
        or {p.member.read_id for p in base} != indexed.keys()
    ):
        raise ValueError("validation IDs differ across arms")
    grouped: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for a in base:
        b = indexed[a.member.read_id]
        if a.member != b.member or not all(math.isfinite(x.difference) for x in (a, b)):
            raise ValueError("validation labels or predictions disagree")
        if a.member.nt > 0:
            ref, alt = abs(a.difference), abs(b.difference)
            grouped[a.member.nt].append(
                (alt - ref, float(alt <= 10) - float(ref <= 10))
            )
    if not grouped or draws < 1:
        raise ValueError("paired evaluation needs positive strata and bootstrap draws")
    rng = np.random.default_rng(seed)
    total = np.zeros((draws, 2))
    point = np.zeros(2)
    for nt in sorted(grouped):
        values = np.asarray(grouped[nt])
        point += values.mean(axis=0)
        for start in range(0, draws, 100):
            index = rng.integers(
                len(values), size=(min(100, draws - start), len(values))
            )
            total[start : start + 100] += values[index].mean(axis=1)
    bounds = np.quantile(total / len(grouped), [0.025, 0.975], axis=0)
    return {
        "draws": draws,
        "seed": seed,
        "positive_lengths_nt": sorted(grouped),
        **{
            k: {
                "difference": float(point[i] / len(grouped)),
                "ci95": bounds[:, i].tolist(),
            }
            for i, k in enumerate(("mean_abs_nt", "within_10"))
        },
    }

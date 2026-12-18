"""Synthetic checks; no real read IDs, signal or model access."""

import csv
import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "zero_review", Path(__file__).with_name("prepare_review.py")
)
assert SPEC is not None and SPEC.loader is not None
review = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(review)


def test_length_status_and_missing_predictions_are_distinct() -> None:
    row = {
        "status": "candidate_predicted",
        "poly_type": "polyA",
        "predicted_length_nt": "0",
        "model_status": "poly_present",
    }
    assert review.stratum(row) == "exact_zero"
    assert (
        review.stratum({**row, "predicted_length_nt": "0.0001"})
        == "near_zero_status_poly_present"
    )
    assert review.stratum({**row, "predicted_length_nt": "2"}) == "one_to_five_nt"
    assert (
        review.stratum({**row, "status": "no_candidate", "predicted_length_nt": ""})
        is None
    )


def test_selection_preserves_source_and_is_reproducible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(review, "__file__", str(tmp_path / "prepare_review.py"))
    source = tmp_path / "source/prediction"
    source.mkdir(parents=True)
    rows = []
    for name, count in review.QUOTAS.items():
        for index in range(count + 5):
            rows.append(
                {
                    "read_id": f"synthetic-{name}-{index}",
                    "status": "candidate_predicted",
                    "poly_type": "polyA",
                    "predicted_length_nt": "0"
                    if name == "exact_zero"
                    else ("2" if name == "one_to_five_nt" else "0.0001"),
                    "model_status": "zero_nt"
                    if name.endswith("zero_nt")
                    else "poly_present",
                }
            )
    table = source / "predictions.tsv"
    with table.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    (source / "summary.json").write_text("{}")
    before = table.read_bytes()
    first, second = (tmp_path / "outputs" / name for name in ("first", "second"))
    summary = review.prepare(source.parent, first, 17)
    review.prepare(source.parent, second, 17)
    assert summary["selected_reads"] == 100 and summary["reviewed_reads"] == 0
    assert summary["pod5_signals_read"] == 0 and not summary["gpu_used"]
    assert table.read_bytes() == before
    assert (first / "selection/selected_reads.tsv").read_bytes() == (
        second / "selection/selected_reads.tsv"
    ).read_bytes()
    assert (
        json.loads((first / "metadata/selection_summary.json").read_text())[
            "selected_by_stratum"
        ]
        == review.QUOTAS
    )
    with pytest.raises(ValueError, match="new child"):
        review.prepare(source.parent, first, 17)
    with pytest.raises(ValueError, match="new child"):
        review.prepare(source.parent, tmp_path / "outside", 17)

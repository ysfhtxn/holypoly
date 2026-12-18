"""Synthetic checks for diagnostic semantics; no real data or model required."""

import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "training_review", Path(__file__).with_name("audit.py")
)
assert spec is not None and spec.loader is not None
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


@pytest.mark.parametrize("orientation", ["forward", "reverse"])
def test_intervals_preserve_full_head_free_span(orientation):
    start, end, boundary, ps, pe = (
        (800, 1000, 800, 850, 990)
        if orientation == "forward"
        else (0, 200, 200, 10, 150)
    )
    row = dict(
        chunk_start_sample=start,
        chunk_end_sample=end,
        raw_signal_length=1000,
        head_boundary_sample=boundary,
        model_input_samples=1200,
        candidate_start_sample=start,
        candidate_end_sample=end,
        platform_qc_candidate_start_sample=ps,
        platform_qc_candidate_end_sample=pe,
        nominal_length_nt=20,
        orientation=orientation,
    )
    result = audit.interval_fields(row)
    assert result["input_samples"] == 200
    assert result["platform_samples"] == 140
    assert result["sequence_side_extra_samples"] == 50
    assert result["raw_edge_extra_samples"] == 10
    assert not result["raw_edge_mismatch"]
    row["model_input_samples"] = 100
    assert audit.interval_fields(row)["overlong_input"]
    assert audit.interval_fields(row)["input_samples"] == 200
    row["platform_qc_candidate_end_sample"] = 1200
    assert audit.interval_fields(row)["positive_missing_or_invalid_platform"]


def test_gating_and_metrics_keep_failure_denominator():
    assert audit.gate(20, "zero_nt") == 0
    assert audit.gate(20, "poly_present") == 20
    assert audit.gate(20, "failure") is None
    assert audit.gate(None, "zero_nt") is None
    with pytest.raises(ValueError):
        audit.gate(20, "unknown")
    result = audit.metrics(
        [
            {"training_length_nt": 20, "pred": 0},
            {"training_length_nt": 20, "pred": None},
        ],
        "pred",
    )
    assert result["rows"] == 2
    assert result["evaluable"] == 1
    assert result["missing_or_nonfinite"] == 1
    assert result["mae_nt"] == 20


def test_deterministic_selection_is_bounded_unique_and_labels_sampling():
    rows = [
        dict(
            read_id=f"synthetic-{split}-{length}-{i}",
            split=split,
            nominal_length_nt=length,
            training_length_nt=length,
            input_samples=100 + i,
            regression_length_nt=length + i % 3,
            length_head_status="zero_nt" if i % 2 else "poly_present",
        )
        for split in ("train", "validation", "test")
        for length in (20, 60, 80)
        for i in range(30)
    ]
    first = audit.select_signals(rows)
    second = audit.select_signals(list(reversed(rows)))
    assert first == second
    assert len(first) == 60
    assert len(audit.unique(first)) == 60
    assert not any(r["split"] == "train" for r in first)
    assert all("exploratory" in r["selection"] for r in first if r["split"] == "test")
    with pytest.raises(ValueError, match="duplicate"):
        audit.unique([rows[0], rows[0]])


def test_order_probability_is_tie_aware():
    assert audit.order_probability([1, 1], [1]) == 0.5
    assert audit.order_probability([1, 2], [3, 4]) == 1
    assert audit.order_probability([], [1]) is None

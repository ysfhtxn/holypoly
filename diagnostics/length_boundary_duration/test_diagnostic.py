"""Synthetic checks for the disposable diagnostic; no external paths or GPU."""

import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "length_duration_diagnostic", Path(__file__).with_name("inspect_metadata.py")
)
assert spec is not None and spec.loader is not None
diagnostic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagnostic)


@pytest.mark.parametrize("orientation", ["forward", "reverse"])
def test_raw_edge_and_padding_contract(orientation: str) -> None:
    """Matching coordinates preserve the complete candidate, then right-pad."""
    start, end, boundary = (
        (800, 1000, 800) if orientation == "forward" else (0, 200, 200)
    )
    row = {
        "chunk_start_sample": start,
        "chunk_end_sample": end,
        "candidate_start_sample": start,
        "candidate_end_sample": end,
        "raw_signal_length": 1000,
        "model_input_samples": 1200,
        "head_boundary_sample": boundary,
        "orientation": orientation,
    }
    result = diagnostic.interval_fields(row)
    assert result["candidate_samples"] == 200
    assert result["padding_samples"] == 1000
    assert not any(
        result[field]
        for field in (
            "invalid_interval",
            "exceeds_input_limit",
            "candidate_chunk_disagreement",
            "raw_edge_disagreement",
        )
    )
    row["model_input_samples"] = 100
    assert diagnostic.interval_fields(row)["exceeds_input_limit"]
    assert diagnostic.interval_fields(row)["candidate_samples"] == 200


def test_train_only_fit_never_uses_validation_or_test_targets() -> None:
    """Held-out changes affect reported errors, not fitted parameters."""
    rows = [
        {"split": "train", "nominal_length_nt": 20, "duration": 200},
        {"split": "train", "nominal_length_nt": 40, "duration": 400},
        {"split": "validation", "nominal_length_nt": 30, "duration": 300},
        {"split": "test", "nominal_length_nt": 99999, "duration": 1},
    ]
    original = diagnostic.fit_baseline(rows, "duration")
    assert original["slope"] == pytest.approx(0.1)
    assert original["validation"]["all"]["mae_nt"] == pytest.approx(0)
    rows[2]["nominal_length_nt"] = 500
    changed = diagnostic.fit_baseline(rows, "duration")
    assert changed["slope"] == original["slope"]
    assert changed["intercept"] == original["intercept"]
    assert changed["validation"]["all"]["mae_nt"] == pytest.approx(470)


def test_selection_is_validation_only_deterministic_and_bounded() -> None:
    """Test prediction errors cannot influence signal sampling."""
    rows = [
        {
            "read_id": f"synthetic-{split}-{length}-{index}",
            "split": split,
            "nominal_length_nt": length,
            "duration_proxy_nt": index,
        }
        for split in ("train", "validation", "test")
        for length in (60, 80, 150)
        for index in range(20)
    ]
    selected = diagnostic.select_examples(rows, [60, 80, 150], 10)
    assert len(selected) == 30
    assert {row["split"] for row in selected} == {"validation"}
    assert selected == diagnostic.select_examples(
        list(reversed(rows)), [60, 80, 150], 10
    )
    assert {row["duration_rank"] for row in selected} >= {1, 20}


@pytest.mark.parametrize(
    "low,high,expected", [([1, 2], [3, 4], 1), ([3, 4], [1, 2], 0), ([1, 1], [1], 0.5)]
)
def test_group_order_probability_accounts_for_ties(low, high, expected) -> None:
    """Separation is a descriptive ordering probability, not accuracy."""
    assert diagnostic.order_probability(low, high) == expected


def test_duplicate_read_ids_are_rejected() -> None:
    """A repeated read must not silently replace an entry from another split."""
    with pytest.raises(ValueError, match="duplicate"):
        diagnostic.unique_rows(
            [{"read_id": "synthetic"}, {"read_id": "synthetic"}], "test"
        )

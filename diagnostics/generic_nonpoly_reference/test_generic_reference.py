"""Synthetic checks: no true sequencing data, checkpoint or GPU involved."""

from __future__ import annotations

import csv
from dataclasses import replace

import numpy as np
import pytest
from analyze_results import train_subsample
from common import ROOT, cohort, output_path
from fit import bootstrap, input_matrix, shuffle_rates, strata
from generic_windows import WindowConfig, complexity_reason, extract_windows
from regression import RobustSpline


def synthetic_read(sequence: str):
    """Return acquisition-oriented sequence, Q and moves at exactly 12 samples/base."""
    return sequence, [30] * len(sequence), [6] + [1, 0] * len(sequence)


def extract(sequence, qualities=None, moves=None, config=None):
    """Extract one synthetic read with an explicit trim offset and raw length."""
    seq, quality, move = synthetic_read(sequence)
    return extract_windows(
        seq,
        quality if qualities is None else qualities,
        move if moves is None else moves,
        trim_samples=7,
        raw_samples=7 + 12 * len(sequence),
        config=config or WindowConfig(),
    )


@pytest.mark.parametrize(
    "sequence,poly_type",
    [
        ("ACGT" * 130 + "A" * 20, "polyA"),
        ("T" * 20 + "ACGT" * 130, "polyT"),
        ("A" * 20 + "CGTA" * 130, "polyA"),
        ("CGTA" * 130 + "T" * 20, "polyT"),
    ],
)
def test_both_types_and_ends_use_same_reference_free_rule(sequence, poly_type):
    """No head name, orientation label or alignment is needed on either end."""
    result, windows = extract(sequence)
    assert result["reference_status"] == "ok"
    assert result["observed_poly_type"] == poly_type
    assert result["window_valid_count"] == 4
    assert result["reference_samples_per_base"] == 12
    assert result["reference_log_rate_sd"] == 0
    for row in windows:
        assert (
            row["end_base"] <= result["detected_start_base"]
            or row["start_base"] >= result["detected_end_base"]
        )
        assert row["end_base"] - row["start_base"] == 96
        assert row["end_sample"] - row["start_sample"] == 96 * 12


@pytest.mark.parametrize(
    "sequence,status",
    [
        ("ACGT" * 130, "no_candidate"),
        ("T" * 20 + "ACGT" * 130 + "A" * 20, "ambiguous_candidate"),
        ("ACGT" * 10 + "A" * 20, "insufficient_valid_windows"),
    ],
)
def test_no_or_ambiguous_candidate_is_never_a_zero_label(sequence, status):
    """Absence/failure retains an explicit reason and missing timing value."""
    result, _ = extract(sequence)
    assert result["reference_status"] == status
    assert result["reference_available"] == 0
    assert result["reference_samples_per_base"] == ""


def test_low_quality_windows_fail_without_searching_alternatives():
    """All four prespecified windows remain in the audit despite QC failure."""
    sequence = "ACGT" * 130 + "A" * 20
    result, windows = extract(sequence, qualities=[3] * len(sequence))
    assert result["reference_status"] == "insufficient_valid_windows"
    assert len(windows) == 4
    assert {row["status"] for row in windows} == {"low_quality"}


@pytest.mark.parametrize(
    "sequence,reason",
    [
        ("C" * 96, "dominant_base"),
        ("ACGT" * 20 + "C" * 8 + "ACGT" * 2, "homopolymer"),
        ("AC" * 48, "low_entropy"),
        ("ACGT" * 23 + "NNNN", "ambiguous_bases"),
    ],
)
def test_low_complexity_and_ambiguous_windows_rejected(sequence, reason):
    """Synthetic non-Poly sequence is not automatically a usable speed proxy."""
    assert complexity_reason(sequence, WindowConfig()) == reason


def test_malformed_moves_and_missing_qualities_stay_explicit():
    """Do not fabricate durations from stride or missing sequence confidence."""
    sequence = "ACGT" * 130 + "A" * 20
    result, windows = extract(sequence, moves=[6, 1])
    assert result["reference_status"] == "move_sequence_length_mismatch"
    assert not windows
    seq, _, moves = synthetic_read(sequence)
    result, _ = extract_windows(
        seq,
        None,
        moves,
        trim_samples=7,
        raw_samples=7 + len(seq) * 12,
        config=WindowConfig(),
    )
    assert result["reference_status"] == "missing_or_mismatched_qualities"


def test_single_window_does_not_satisfy_default_reference():
    """At least two independently positioned windows are required by default."""
    result, _ = extract("ACGT" * 40 + "A" * 20)
    assert result["window_valid_count"] == 1
    assert result["reference_samples_per_base"] == ""


def feature(index=0, nominal=60):
    """A synthetic fitted row with no actual read identifiers."""
    return {
        "read_id": f"synthetic-{nominal}-{index}",
        "split": "validation",
        "nominal_length_nt": nominal,
        "candidate_samples": 300 + index * 100,
        "window_valid_count": 4,
        "window_attempt_count": 4,
        "window_mean_q": 25,
        "reference_available": 1,
        "reference_samples_per_base": 10 + index,
        "reference_log_rate_sd": index / 100,
    }


def test_predictions_cannot_read_labels_or_known_head_fields():
    """Audit identity and old head measurements never enter the model matrix."""
    original = feature()
    changed = {
        **original,
        "nominal_length_nt": 150,
        "reference_name": "other",
        "adaptive_head_samples_per_base": 9999,
        "orientation": "other",
    }
    np.testing.assert_array_equal(input_matrix([original]), input_matrix([changed]))


def test_shuffle_preserves_qc_and_recomputes_ratio():
    """Rate donors share nominal/count/Q strata; derived ratios cannot leak pairing."""
    rows = [feature(index, nominal) for nominal in (60, 80) for index in range(8)]
    shuffled = shuffle_rates(rows, np.random.default_rng(8))
    assert len(strata(rows)) == 2
    assert any(
        a["reference_samples_per_base"] != b["reference_samples_per_base"]
        for a, b in zip(rows, shuffled, strict=True)
    )
    for before, after in zip(rows, shuffled, strict=True):
        for field in (
            "candidate_samples",
            "nominal_length_nt",
            "window_mean_q",
            "window_valid_count",
            "reference_available",
        ):
            assert before[field] == after[field]
    expected = [
        np.log1p(row["candidate_samples"] / row["reference_samples_per_base"])
        for row in shuffled
    ]
    np.testing.assert_allclose(input_matrix(shuffled)[:, 7], expected)


def test_missing_reference_retains_read_and_nan_for_train_imputation():
    """Do not substitute a construct-specific rate or discard a negative read."""
    missing = {
        **feature(),
        "reference_samples_per_base": "",
        "reference_log_rate_sd": "",
        "reference_available": 0,
        "window_valid_count": 0,
        "window_mean_q": "",
    }
    matrix = input_matrix([missing, feature(1)])
    assert matrix.shape == (2, 8)
    assert np.isnan(matrix[0, [2, 5, 6, 7]]).all()


def test_train_preprocessing_frozen_and_huber_resists_outliers():
    """An inference call cannot refit imputation, scale or spline knots."""
    inputs = np.random.default_rng(3).normal(size=(200, 8))
    truth = 40 + 6 * inputs[:, 0]
    targets = truth.copy()
    targets[:8] += 500
    model = RobustSpline((0,)).fit(inputs, targets)
    assert model.converged
    assert np.mean(np.abs(model.predict(inputs) - truth)) < 1
    state = model.state()
    assert np.all(model.predict(np.full((4, 8), -100)) >= 0)
    assert state == model.state()


def test_bootstrap_uses_paired_reads_and_quality_control_baseline():
    """Identical models have exactly zero paired improvement against A and D."""
    nominal = np.asarray([0, 0, 20, 20])
    predictions = {
        name: nominal + 1
        for name in ("A_duration", "D_quality_only", "C_generic_ratio")
    }
    summary = bootstrap(predictions, nominal, 3, 50)
    result = summary["C_generic_ratio"]
    assert result["improvement_over_A_duration_95ci_nt"] == [0, 0]
    assert result["improvement_over_D_quality_only_95ci_nt"] == [0, 0]


def test_cohort_discards_head_columns_and_rejects_test_or_duplicate(tmp_path):
    """Keep original candidate durations, never import previous timing predictors."""
    path = tmp_path / "synthetic.tsv"
    rows = [
        {**feature(index), "split": split, "old_head": "must-discard"}
        for index, split in enumerate(("train", "validation"))
    ]

    def write():
        with path.open("w") as stream:
            writer = csv.DictWriter(stream, rows[0], delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)

    write()
    assert set(cohort(path)[0]) == {
        "read_id",
        "split",
        "nominal_length_nt",
        "candidate_samples",
    }
    rows[1]["split"] = "test"
    write()
    with pytest.raises(ValueError, match="test prohibited"):
        cohort(path)
    rows[1]["read_id"] = rows[0]["read_id"]
    write()
    with pytest.raises(ValueError, match="duplicate"):
        cohort(path)


def test_output_guard_rejects_escape_and_symlink(tmp_path):
    """Actual real-read tables can only be generated under this new experiment."""
    with pytest.raises(ValueError, match="inside"):
        output_path(ROOT.parent / "synthetic-forbidden-output")
    (tmp_path / "escape").symlink_to(ROOT.parent, target_is_directory=True)
    with pytest.raises(ValueError, match="inside"):
        output_path(tmp_path / "escape/file.tsv")
    assert output_path(ROOT / "outputs/synthetic/../safe/file.tsv").is_relative_to(ROOT)


def test_invalid_config_fails_before_data_access():
    """Bad window geometry and thresholds cannot initiate a scan."""
    with pytest.raises(ValueError):
        replace(WindowConfig(), window_count=1)
    with pytest.raises(ValueError):
        replace(WindowConfig(), min_mean_q=float("nan"))


def test_sensitivity_subsets_are_balanced_reproducible_and_train_only():
    """Sensitivity cannot resample validation or reuse a train read within a fit."""
    rows = [
        {**feature(index, nominal), "split": "train"}
        for nominal in (20, 60)
        for index in range(8)
    ]
    indices = train_subsample(rows, 4, 7)
    np.testing.assert_array_equal(indices, train_subsample(rows, 4, 7))
    assert len(indices) == len(set(indices)) == 8
    assert sum(rows[index]["nominal_length_nt"] == 20 for index in indices) == 4
    with pytest.raises(ValueError, match="train rows only"):
        train_subsample([*rows, feature()], 4, 7)
    with pytest.raises(ValueError, match="strict subset"):
        train_subsample(rows, 8, 7)

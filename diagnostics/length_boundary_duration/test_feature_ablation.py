"""Synthetic feature experiment checks; no sequencing data or GPU required."""

import numpy as np
from fit_feature_ablation import (
    RobustSpline,
    bootstrap_summary,
    input_matrix,
    shuffle_heads_within_nominal,
)
from prepare_feature_ablation import aggregate_windows, select_train


def test_balanced_sampling_is_deterministic_train_only():
    """Train sampling cannot select validation/test reads or depend on input order."""
    rows = [
        {
            "read_id": f"synthetic-{split}-{nominal}-{index}",
            "split": split,
            "nominal_length_nt": nominal,
        }
        for split in ("train", "validation", "test")
        for nominal in (0, 20, 150)
        for index in range(6)
    ]
    first = select_train(rows, 3, 7)
    second = select_train(list(reversed(rows)), 3, 7)
    assert first == second
    assert len(first) == 9
    assert {r["split"] for r in first} == {"train"}
    assert all(
        sum(r["nominal_length_nt"] == length for r in first) == 3
        for length in (0, 20, 150)
    )


def test_missing_multiwindow_rate_remains_missing():
    """One usable window cannot silently supply the multi-window median."""
    rows = [{"window_id": "fixed32_offset64", "status": "ok", "samples_per_base": 12}]
    result = aggregate_windows(rows, 32)
    assert result["head32_count"] == 1
    assert result["head32_median_samples_per_base"] == ""
    rows.append(
        {"window_id": "fixed32_offset192", "status": "ok", "samples_per_base": 18}
    )
    result = aggregate_windows(rows, 32)
    assert result["head32_median_samples_per_base"] == 15
    assert result["head32_log_rate_sd"] == np.std(np.log([12, 18]))


def synthetic_row(index, nominal=60):
    """Construct nonconstant paired timing measurements for a synthetic read."""
    return {
        "read_id": f"synthetic-{nominal}-{index}",
        "nominal_length_nt": nominal,
        "candidate_samples": 100 + index * 20,
        "adaptive_head_samples_per_base": 10 + index,
        "head32_median_samples_per_base": 11 + index,
        "head32_log_rate_sd": index / 10,
        "head32_count": 4,
    }


def test_predictors_do_not_read_labels_or_reference_identity():
    """Changing labels/audit identifiers cannot change ordinary inference features."""
    original = synthetic_row(1)
    changed = {
        **original,
        "nominal_length_nt": 150,
        "reference_name_audit_only": "other",
    }
    np.testing.assert_array_equal(input_matrix([original]), input_matrix([changed]))


def test_shuffle_breaks_read_pairing_and_recomputes_ratio():
    """The control must not leave a derived ratio containing the original head rate."""
    rows = [synthetic_row(i, nominal) for nominal in (60, 80) for i in range(6)]
    shuffled = shuffle_heads_within_nominal(rows, np.random.default_rng(7))
    assert any(
        a["adaptive_head_samples_per_base"] != b["adaptive_head_samples_per_base"]
        for a, b in zip(rows, shuffled, strict=True)
    )
    for before, after in zip(rows, shuffled, strict=True):
        assert before["candidate_samples"] == after["candidate_samples"]
        assert before["nominal_length_nt"] == after["nominal_length_nt"]
    matrix = input_matrix(shuffled)
    expected = [
        np.log1p(r["candidate_samples"] / r["adaptive_head_samples_per_base"])
        for r in shuffled
    ]
    np.testing.assert_allclose(matrix[:, 5], expected)


def test_robust_fit_handles_outliers_and_freezes_train_preprocessing():
    """A known smooth signal survives target outliers; inference cannot refit knots."""
    inputs = np.random.default_rng(3).normal(size=(200, 7))
    truth = 40 + 6 * inputs[:, 0]
    target = truth.copy()
    target[:8] += 500
    model = RobustSpline((0,)).fit(inputs, target)
    assert np.mean(np.abs(model.predict(inputs) - truth)) < 1
    state = model.state()
    model.predict(np.full((5, 7), 100))
    assert state == model.state()
    assert np.all(model.predict(np.full((5, 7), -100)) >= 0)


def test_paired_bootstrap_identical_models_have_zero_improvement():
    """Shared resampled reads preserve exact paired differences."""
    nominal = np.array([0, 0, 20, 20])
    predictions = {"A_duration": nominal + 1, "other": nominal + 1}
    result = bootstrap_summary(predictions, nominal, 7, 100)
    assert result["other"]["improvement_over_A_read_bootstrap_95ci_nt"] == [0, 0]

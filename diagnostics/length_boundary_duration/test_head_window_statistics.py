"""Synthetic checks for paired separation, ties, and deterministic uncertainty."""

import analyze_head_windows as analysis
import numpy as np
import pytest
from analyze_head_windows import order_probability, paired_separation, spearman


def test_ordering_handles_ties_without_accuracy_claim():
    """An identical distribution has ordering probability one half."""
    assert order_probability(np.array([1, 2]), np.array([1, 2])) == 0.5
    assert order_probability(np.array([1, 2]), np.array([3, 4])) == 1


def test_spearman_uses_tie_ranks_and_reports_constants():
    """Undefined correlations remain missing rather than spuriously zero."""
    assert spearman([1, 1, 2], [3, 3, 4]) == pytest.approx(1)
    assert spearman([1, 1, 1], [1, 2, 3]) is None


def test_bootstrap_preserves_pairs_and_repeats_with_seed():
    """Paired normalization gains are deterministic on synthetic speed confounding."""
    arguments = (
        np.array([120, 130, 140]),
        np.array([80, 90, 100]),
        np.array([2, 2, 2]),
        np.array([1, 1, 1]),
    )
    first = paired_separation(*arguments, rng=np.random.default_rng(7), replicates=100)
    second = paired_separation(*arguments, rng=np.random.default_rng(7), replicates=100)
    assert first == second
    assert first["raw_order_probability"] == 0
    assert first["normalized_order_probability"] == 1
    assert first["ordering_change_bootstrap_p025"] == 1


def test_full_synthetic_report_preserves_missing_window_cohorts(tmp_path, monkeypatch):
    """CLI retains failed reads and pairs raw/normalized values on one cohort."""
    import json
    import sys

    from probe_head_windows import OFFSETS, save_table, table

    directory = tmp_path / "outputs" / "synthetic"
    directory.mkdir(parents=True)
    (directory / "plan.json").write_text(json.dumps({"motifs": []}))
    (directory / "scan_summary.json").write_text("{}")
    read_rows, windows = [], []
    for nominal in (60, 80, 150):
        for index in range(12):
            read_id = f"synthetic-{nominal}-{index}"
            read_rows.append(
                {
                    "read_id": read_id,
                    "split": "validation",
                    "nominal_length_nt": nominal,
                    "failure_reason": "",
                    "candidate_samples": nominal * 10 + index,
                }
            )
            names = ["existing_adaptive96"] + [
                f"fixed{width}_offset{offset + (32 if width == 32 else 0)}"
                for width in (96, 32)
                for offset in OFFSETS
            ]
            for position, name in enumerate(names):
                failed = nominal == 80 and index == 0 and name == "fixed96_offset32"
                windows.append(
                    {
                        "read_id": read_id,
                        "split": "validation",
                        "nominal_length_nt": nominal,
                        "window_id": name,
                        "status": "unusable" if failed else "ok",
                        "failure_reason": "synthetic_low_quality" if failed else "",
                        "samples_per_base": 10 + index / 10,
                        "median_base_dwell_samples": 6,
                        "maximum_base_dwell_fraction": 0.1,
                        "raw_start_sample": position * 128,
                        "raw_end_sample": position * 128 + 96,
                    }
                )
    save_table(directory / "read_metadata.tsv", read_rows)
    save_table(directory / "window_metrics.tsv", windows)
    monkeypatch.setattr(analysis, "ROOT", tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        ["analysis", "--audit-dir", str(directory), "--bootstrap-replicates", "100"],
    )
    analysis.main()
    result = table(directory / "normalization_comparison.tsv")
    fixed = next(r for r in result if r["feature"] == "fixed96_offset32")
    assert fixed["n60"] == "12"
    assert fixed["n80"] == "11"
    features = table(directory / "read_speed_features.tsv")
    missing = next(r for r in features if r["read_id"] == "synthetic-80-0")
    assert missing["fixed96_count"] == "3"
    assert missing["fixed96_all4_median"] == ""
    assert missing["fixed96_atleast2_median"] != ""
    assert (directory / "REPORT.md").is_file()

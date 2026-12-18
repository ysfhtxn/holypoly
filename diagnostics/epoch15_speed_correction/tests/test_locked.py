"""Synthetic paired diagnostics checks without GPU, checkpoint or real manifests."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import compare
from locked import denominators


def test_clamp_and_reliability():
    """Reliability equals half correction at SD .15 and preserves speed at zero."""
    assert np.allclose(denominators(18, 0.15, 8, (4, 60)), [18, 12, 12])
    assert np.allclose(denominators(18, 0, 8, (4, 60)), [18, 12, 18])
    assert np.allclose(denominators(100, 0, 9, (4, 60)), [60, 30, 60])
    assert np.allclose(denominators(1, 0, 9, (4, 60)), [4, 4, 4])
    for bad in [(0, 0), (np.nan, 0), (1, -1), (1, np.inf)]:
        with pytest.raises(ValueError):
            denominators(*bad, 8, (4, 60))


def test_paired_metrics():
    """No exclusion of zero labels, no failure imputation or target-dependent speed."""
    data = pd.DataFrame(
        dict(
            read_id=list("abc"),
            split="test",
            label_source="construct_nominal_weak_supervision",
            prediction_status=["ok", "ok", "failure"],
            failure_reason=["", "", "missing"],
            nominal_length_nt=[0, 20, 150],
            s_local=[18, 18, np.nan],
            log_sd=[0.15, 0.15, np.nan],
            regression_length_nt=[0, 20, np.nan],
        )
    )
    result = compare.apply_locked(data, 8, (4, 60))
    assert np.allclose(result.half[:2], [0, 30])
    assert np.isnan(result.half.iloc[-1])
    stats = compare.summarize("all", "half", result)
    assert stats["failures"] == 1 and stats["within10"] == 1.0 and stats["mae"] == 5
    rows = list(compare.paired("all", result, np.random.default_rng(1)))
    assert all(abs(row["delta"]) < 1e-10 for row in rows if row["reference"] == "half")

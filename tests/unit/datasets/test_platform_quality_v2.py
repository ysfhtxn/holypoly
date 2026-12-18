"""Label-free signal and path checks for the separate v2 QC report."""

import hashlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from holypoly.datasets.audit_platform_quality import _inputs, _output
from holypoly.datasets.platform_quality import assess_platform
from holypoly.datasets.platform_quality_v2 import (
    ContinuityConfig,
    _Recovery,
    _union,
    assess_platform_quality,
)
from holypoly.datasets.strict_poly_candidates import StrictPolyConfig

CFG = ContinuityConfig(hashlib.sha256(b"synthetic").hexdigest(), 5000, 60.0, 3.0)


def trace(level: float = 60.0) -> np.ndarray:
    """Generate a forward raw-edge example without molecular metadata."""
    x = np.random.default_rng(17).normal(100, 20, 5000)
    x[3600:] = level + np.random.default_rng(1).normal(0, 0.8, 1400)
    return x


def check(x: np.ndarray, start: int = 3590, run: str = "synthetic") -> dict:
    """Use the same rule for positive and zero control inputs."""
    return assess_platform_quality(
        x, 5000, start, len(x), acquisition_id=run, continuity=CFG
    )


def test_preserves_original_grade_and_head_crossing():
    """The continuity report must not overwrite any old coordinates or flags."""
    x = trace()
    saved = x.copy()
    for left in (3590, 3630):
        original = assess_platform(x, 5000, left, len(x))
        report = check(x, left)
        assert all(report[name] == value for name, value in original.items())
        assert report["level_supported"] and report["duration_supported"]
        assert all(left <= a < b <= len(x) for a, b in report["recovered_spans"])
        if left == 3630:
            assert report["grade"] == "cross_head" and not report["accepted"]
    np.testing.assert_array_equal(x, saved)
    with pytest.raises(TypeError):
        assess_platform_quality(
            x,
            5000,
            3590,
            len(x),
            acquisition_id="synthetic",
            continuity=CFG,
            nominal_length_nt=60,
        )


def test_unsupported_and_unresolved():
    """Keep mismatched electricity and unknown calibration separate."""
    assert check(trace(38))["evidence_reason"] == "level_mismatch"
    for run in ("", "different"):
        report = check(trace(), run=run)
        assert report["level_supported"] is None
        assert report["evidence_reason"] == "uncalibrated"
        assert report["duration_supported"] and not report["level_calibrated"]
    report = check(np.full(5000, 60.0))
    assert report["evidence_reason"] == "uninformative" and not report["matching_spans"]
    with pytest.raises(ValueError, match="forward"):
        assess_platform_quality(
            trace(),
            5000,
            3590,
            5000,
            acquisition_id="synthetic",
            continuity=CFG,
            orientation="reverse",
        )


def test_gap_veto_and_clipped_search():
    """Reject a stable shifted segment while tolerating a brief noisy interruption."""
    x = trace()
    x[3600:] = 60.0
    x[3890:3910] = np.tile([30.0, 90.0], 10)
    recovery = _Recovery(x, 3600, 5000, CFG, StrictPolyConfig())
    assert recovery.search() and recovery.grow((3610, 3800))[1] > 4200
    x[3890:3910] = 110.0
    recovery = _Recovery(x, 3600, 5000, CFG, StrictPolyConfig())
    assert recovery.grow((3610, 3800))[1] < 3910
    assert _Recovery(x, 4992, 5000, CFG, StrictPolyConfig()).search() == []
    assert _union([(22, 30), (7, 15), (15, 25)]) == [(7, 30)]


@pytest.mark.parametrize(
    "field,value",
    [
        ("level_scale_pa", 0.0),
        ("level_width", np.inf),
        ("veto_ms", 9.0),
        ("acquisition_sha256", "unknown"),
        ("sample_rate_hz", 0.0),
    ],
)
def test_calibration_validation(field, value):
    """Invalid references cannot be scored."""
    with pytest.raises(ValueError):
        replace(CFG, **{field: value})


def test_bounded_audit(tmp_path: Path):
    """Keep failures, constrain paths and do not expose label columns to the worker."""
    work = tmp_path / "work"
    root = tmp_path / "raw"
    work.mkdir()
    root.mkdir()
    (root / "fixture.pod5").touch()
    table = work / "source.csv"
    header = (
        "read_id,pod5_path,orientation,chunk_start_sample,chunk_end_sample,"
        "raw_signal_length,head_excluded,nominal_length_nt\n"
    )
    row = "synthetic,fixture.pod5,forward,20,200,200,true,0\n"
    table.write_text(header + row + row)
    parsed = _inputs(table, root, 1)[0]
    assert "nominal_length_nt" not in parsed and not parsed["failure_reason"]
    with pytest.raises(ValueError, match="duplicate"):
        _inputs(table, root, 2)
    table.write_text(header + row.replace("forward", "reverse"))
    assert _inputs(table, root, 1)[0]["failure_reason"] == "unsupported_orientation"
    table.write_text(header + row.replace("20,200", "20,100"))
    assert _inputs(table, root, 1)[0]["failure_reason"] == "not_head_free_raw_edge"
    assert _output(work, root, root, work / "new") == work / "new"
    with pytest.raises(ValueError):
        _output(work, root, root, root / "output")
    with pytest.raises(FileExistsError):
        _output(work, root, root, table)

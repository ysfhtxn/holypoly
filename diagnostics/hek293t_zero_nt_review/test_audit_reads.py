"""Synthetic evidence checks; no real BAM, POD5, labels or models."""

from array import array
from types import SimpleNamespace

import audit_reads as audit
import numpy as np
import pysam
import pytest


@pytest.mark.parametrize("reverse", [False, True])
def test_sequence_coordinates_and_raw_signal_statistics(reverse: bool) -> None:
    sequence = "ACGT" * 100 + "A" * 20 + "CG" * 10
    record = pysam.AlignedSegment(pysam.AlignmentHeader.from_dict({"SQ": []}))
    record.query_name = "synthetic"
    record.query_sequence = (
        sequence.translate(str.maketrans("ACGT", "TGCA"))[::-1] if reverse else sequence
    )
    record.query_qualities = array("B", [40] * len(sequence))
    record.flag = 20 if reverse else 4
    record.set_tag("mv", array("b", [6] + [1, 0] * len(sequence)))
    record.set_tag("ts", 10)
    raw_samples = 10 + 12 * len(sequence)
    record.set_tag("ns", raw_samples)
    selected = {
        "read_id": "synthetic",
        "start_base": "400",
        "end_base": "420",
        "start_sample": "4810",
        "end_sample": "5050",
        "poly_type": "polyA",
        "observed_target_bases": "20",
        "raw_signal_length": str(raw_samples),
        "predicted_length_nt": "0",
    }
    evidence, windows = audit.sequence_evidence(
        record,
        selected,
        {
            "min_target_bases": 10,
            "max_interruption_bases": 2,
            "min_target_fraction": 0.8,
            "end_margin_bases": 100,
        },
    )
    assert evidence["move_bounds_match"] and evidence["candidate_reproduced"]
    assert evidence["called_a_count"] == evidence["called_longest_a_run"] == 20
    assert evidence["reference_available"] == 1
    assert evidence["duration_reference_proxy_nt"] == 20
    raw = np.arange(raw_samples, dtype=np.int16) % 200
    read = SimpleNamespace(
        signal=raw,
        calibration=SimpleNamespace(offset=0, scale=1),
        run_info=SimpleNamespace(sample_rate=5000),
    )
    signal, profile = audit.signal_evidence(read, selected, windows)
    assert signal["candidate_samples"] == 240
    assert signal["candidate_duration_ms"] == 48
    assert profile["start_sample"] == 4810 and len(profile["full"]["sample"]) == 600
    outcome, reason = audit.decision({**evidence, **signal})
    assert outcome == "unconfirmed" and "no_independent_negative" in reason


@pytest.mark.parametrize("kind", ["ordinary", "short", "edge", "boundary", "missing"])
def test_model_zero_never_supplies_negative_truth(kind: str) -> None:
    row = {
        "bam_found": True,
        "signal_status": "ok",
        "candidate_reproduced": True,
        "move_bounds_match": True,
        "raw_length_matches": True,
        "observed_target_count_matches": True,
        "called_a_count": 100,
        "touches_called_edge": False,
        "predicted_length_nt": 0,
        "model_status": "zero_nt",
        "model_zero_nt_probability": 0.999999,
    }
    if kind == "short":
        row["called_a_count"] = 13
    elif kind == "edge":
        row["touches_called_edge"] = True
    elif kind == "boundary":
        row["move_bounds_match"] = False
    elif kind == "missing":
        row["bam_found"] = False
    outcome, reason = audit.decision(row)
    assert outcome != "candidate_pseudo_negative"
    if kind in ("short", "edge", "boundary"):
        assert outcome == "exclude_short_or_boundary_suspect"
    if kind == "edge":
        assert "not_proven_truncation" in reason

"""Synthetic status comparisons, without GPU, model files or measurement data."""

import numpy as np
import pandas as pd
import pytest
from cohort import FLAGS, LABEL, NT
from measures import measure
from status_replay import compare, smoke_rows


def test_intact_batches():
    """Preserve original batch membership including a final short batch."""
    frame = pd.DataFrame({NT: [0] * 8 + [20] * 7 + [40]})
    sample = smoke_rows(frame, 2)
    assert list(sample.index) == [4, 5, 10, 11, 14, 15]
    assert list(smoke_rows(frame, 5).index) == [*range(5), *range(10, 16)]


def test_score():
    """Count only lost hits, preserve failure and include p equal to the cutoff."""
    rows = pd.DataFrame(
        {
            NT: [0, 0, 20, 40, 60, 0, 20],
            "saved_nt": [11, 10, 10, 40, 25, 0, 20],
            "shared_status": ["zero_nt"] * 5 + ["failure", "poly_present"],
            "prob_zero_nt": [0.9, 0.9, 0.7, 0.8, 0.99, 0.1, 0.2],
            "model": "D3_e4",
        },
        index=list("abcdefg"),
    )
    before = rows.copy()
    report = compare(rows, [0.9])
    all_rows = report[report[NT] == "all"].set_index("policy")
    assert all_rows.failures.tolist() == [1, 1, 1]
    assert all_rows.zero_over_10.tolist() == [1, 0, 0]
    assert all_rows.zero_gained.tolist() == [0, 1, 1]
    assert all_rows.positive_lost.tolist() == [0, 2, 0]
    assert all_rows.positive_zeroed.tolist() == [0, 3, 1]
    assert all_rows.positive_within_10.tolist() == [3, 1, 3]
    assert all_rows.within_10_pct.tolist() == [57.143, 42.857, 71.429]
    assert report[report[NT] == 40].positive_lost.tolist() == [0, 1, 0]
    pd.testing.assert_frame_equal(before, rows)


def test_shared_probability():
    """Use the averaged logits and distinguish saved from replayed regression."""
    tag = "D3_e5"
    frame = pd.DataFrame(
        {
            NT: [0],
            "pod5_file_id": ["file"],
            "label_source": LABEL,
            "label_status": "zero_nt",
            "split": "validation",
            "s_local": 6.0,
            "valid_frames": 16,
            "chunk_start_sample": 0,
            "chunk_end_sample": 96,
            "matching_spans": "[]",
            tag: 15.999,
            tag + "_status": "zero_nt",
            **dict.fromkeys(FLAGS, "x"),
        },
        index=pd.Index(["sample"], name="read_id"),
    )
    arrays = dict(
        gate=np.ones(16),
        rate=np.ones(16),
        offsets=np.array([0, 16]),
        estimate=np.array([16.0]),
        read_id=frame.index.to_numpy(),
        location_logits=np.array([[0, 4, 0]]),
        length_logits=np.array([[1, 0, 0]]),
    )
    head = dict(
        poly_stride=6, rate_beta=0.25, s_local_clamp=[4, 60], use_exit_bias=False
    )
    rows = measure(frame, tag, arrays, head, 1, 10, 0.01)
    assert rows.prob_zero_nt.iloc[0] == pytest.approx(
        np.exp(2) / (np.exp(0.5) + np.exp(2) + 1)
    )
    totals = compare(rows, [0.7, 0.9])
    totals = totals[totals[NT] == "all"]
    assert totals.zero_over_10.tolist() == [1, 0, 0, 1]
    assert totals.mean_abs_nt.tolist() == [15.999, 0, 0, 15.999]
    frame[tag + "_status"] = "poly_present"
    with pytest.raises(ValueError, match="status replay mismatch"):
        measure(frame, tag, arrays, head, 1, 10, 0.01)

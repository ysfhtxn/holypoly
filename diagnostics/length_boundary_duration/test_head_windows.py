"""Synthetic head timing tests without BAM, POD5, model or GPU access."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "head_window_probe", Path(__file__).with_name("probe_head_windows.py")
)
assert spec is not None and spec.loader is not None
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def mapping(size):
    """Return exact reference/query correspondence at synthetic Q30."""
    return np.column_stack((np.arange(size), np.full(size, 30), np.ones(size)))


@pytest.mark.parametrize("reverse", [False, True])
def test_move_interval_and_rate_both_directions(reverse):
    """Window spans and allocated dwell are correct in untrimmed raw samples."""
    result = probe.window_metrics(mapping(8), np.arange(9) * 6 + 12, reverse, 1, 4)
    assert result["samples_per_base"] == 6
    assert result["raw_start_sample"] == (36 if reverse else 18)
    assert result["raw_end_sample"] == (54 if reverse else 36)
    assert result["maximum_base_dwell_fraction"] == pytest.approx(1 / 3)


@pytest.mark.parametrize(
    "column,value,reason",
    [(0, -1, "not_fully"), (1, 10, "base_quality"), (2, 0, "sequence_mismatch")],
)
def test_failures_are_recorded_instead_of_substituting_window(column, value, reason):
    """Fixed-window filtering does not silently choose a favorable replacement."""
    aligned = mapping(8)
    aligned[2, column] = value
    with pytest.raises(ValueError, match=reason):
        probe.window_metrics(aligned, np.arange(9) * 6, False, 1, 4)


def test_insertion_and_shared_move_edges_rejected():
    """Indels and a boundary splitting one move remain explicit failures."""
    aligned = mapping(8)
    aligned[3:, 0] += 1
    with pytest.raises(ValueError, match="query_insertion"):
        probe.window_metrics(aligned, np.arange(10) * 6, False, 1, 4)
    positions = np.arange(9) * 6
    positions[1] = positions[0]
    with pytest.raises(ValueError, match="shares_move"):
        probe.window_metrics(mapping(8), positions, False, 1, 4)


def test_internal_multiple_move_is_descriptive_not_silent_trimming():
    """Internal zero allocated dwell is retained; all window samples are counted."""
    positions = np.array([0, 6, 12, 12, 24, 30, 36, 42, 48])
    result = probe.window_metrics(mapping(8), positions, False, 1, 5)
    assert result["samples_per_base"] == 6
    assert result["zero_allocated_dwell_bases"] == 1
    assert result["maximum_base_dwell_fraction"] == 0.5


def test_motif_catalog_uses_unique_matches_and_trims_context():
    """Exact shared strings come only from references, with matching flanks kept."""
    motif = "ACTGATCGTACGATGCTAGCT"
    heads = {"one": "C" * 80 + motif + "A" * 500, "two": "G" * 90 + motif + "T" * 500}
    motifs = probe.shared_motifs(heads)
    assert any(m["sequence"] == motif for m in motifs)
    windows = probe.reference_windows(heads, motifs)
    matched = [w for w in windows["one"] if w["kind"] == "shared_motif_core"]
    assert matched[0]["end"] - matched[0]["start"] == len(motif) - 8
    for name in heads:
        fixed = [w for w in windows[name] if w["kind"] == "fixed_interior"]
        assert len(fixed) == 4
        ordered = sorted(fixed, key=lambda w: w["start"])
        assert all(
            a["end"] < b["start"]
            for a, b in zip(ordered[:-1], ordered[1:], strict=True)
        )


@pytest.mark.parametrize("reverse", [False, True])
def test_expanded_moves_match_production_coordinates(reverse):
    """Optimized expansion agrees with production moves, including multi-base blocks."""
    from holypoly.datasets.prepare import move_bounds

    class Record:
        is_reverse = reverse
        query_length = 8
        tags = {"mv": [6, 1, 2, 0, 1, 1, 1, 1, 1], "ts": 12, "ns": 60}

        def has_tag(self, key):
            return key in self.tags

        def get_tag(self, key):
            return self.tags[key]

    record = Record()
    positions = probe.move_positions(record)
    for start in range(8):
        for end in range(start, 9):
            low, high = (8 - end, 8 - start) if reverse else (start, end)
            assert (int(positions[low]), int(positions[high])) == move_bounds(
                record, start, end
            )

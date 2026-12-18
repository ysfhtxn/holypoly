"""Check hard/soft clips and orientation using synthetic metadata only."""

import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "boundary_interpretation",
    Path(__file__).with_name("interpret_boundary_evidence.py"),
)
assert spec is not None and spec.loader is not None
interpretation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(interpretation)


@pytest.mark.parametrize(
    ("cigar", "reverse", "primary_reverse", "expected"),
    [
        ("10H20M70H", False, False, (10, 30)),
        ("10H20M70H", True, False, (70, 90)),
        ("10H20M70H", True, True, (10, 30)),
        ("5H5S20M70H", False, False, (10, 30)),
        ("10S10M2I8M3D70S", False, False, (10, 30)),
    ],
)
def test_project_to_primary_coordinates(cigar, reverse, primary_reverse, expected):
    """Only query-consuming operations, clips and relative direction move offsets."""
    record = {"cigar": cigar, "flag": 2048 | (16 if reverse else 0)}
    assert (
        interpretation.primary_query_interval(record, primary_reverse, 100) == expected
    )


def test_inconsistent_lengths_fail_explicitly():
    """Inconsistent metadata cannot silently produce an overlap."""
    with pytest.raises(ValueError, match="primary length"):
        interpretation.primary_query_interval({"cigar": "20M", "flag": 0}, False, 100)


@pytest.mark.parametrize("tail", [(65, 100), (0, 60)])
def test_supplementary_is_projected_before_tail_overlap(tail):
    """A supplementary alignment before the suffix must not flag suffix content."""
    evidence = {
        "query_tail_interval": tail,
        "dorado_alignments": [
            {"flag": 0, "query_length": 100},
            {
                "flag": 2064,
                "cigar": "10H20M70H",
                "reference_name": "synthetic_other",
                "mapping_quality": 60,
                "tags": {"NM": 1},
            },
        ],
    }
    result = interpretation.supplement_overlaps(evidence)[0]
    assert result["primary_query_interval"] == [70, 90]
    assert result["head_suffix_overlap_bases"] == (20 if tail[0] == 65 else 0)

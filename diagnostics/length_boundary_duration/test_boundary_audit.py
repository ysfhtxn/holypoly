"""Synthetic sequence and move-coordinate checks; no external sequencing data."""

import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "temporary_boundary_audit", Path(__file__).with_name("audit_construct_boundary.py")
)
assert spec is not None and spec.loader is not None
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


@pytest.mark.parametrize(
    ("sequence", "base", "expected"),
    [
        ("CCAAAACAAA", "A", (2, 6)),
        ("AAAACAAAA", "A", (0, 4)),
        ("CGTC", "A", (0, 0)),
        ("TTATTT", "T", (3, 6)),
        ("", "A", (0, 0)),
    ],
)
def test_longest_run_is_descriptive_and_half_open(sequence, base, expected) -> None:
    """Exact A/T statistics do not redefine weak nominal labels."""
    assert audit.longest_exact_run(sequence, base) == expected


def test_exact_anchor_hits_include_overlap_and_reject_empty() -> None:
    """Ambiguous anchors remain ambiguous rather than silently selecting one."""
    assert audit.exact_hits("AAAA", "AAA") == [0, 1]
    with pytest.raises(ValueError, match="empty"):
        audit.exact_hits("ACGT", "")


class SyntheticRecord:
    """Minimal reference-oriented record with valid acquisition-order move tags."""

    is_unmapped = False
    is_secondary = False
    is_supplementary = False
    mapping_quality = 60
    reference_start = 0
    flag = 0
    query_name = "synthetic-read"
    reference_name = "synthetic_20A"

    def __init__(self, reverse=False):
        self.head = "CGTACGTG"
        self.query_sequence = self.head + "A" * 20 + "CGTC"
        self.query_length = len(self.query_sequence)
        self.reference_end = len(self.head)
        self.cigarstring = f"{len(self.head)}M24S"
        self.is_reverse = reverse
        self.tags = {
            "mv": [6] + [1] * self.query_length,
            "ts": 12,
            "ns": 12 + self.query_length * 6,
            "NM": 0,
        }

    def has_tag(self, key):
        return key in self.tags

    def get_tag(self, key):
        return self.tags[key]

    def get_aligned_pairs(self):
        return [
            (i, i if i < len(self.head) else None) for i in range(self.query_length)
        ]


def source_row(record):
    """Build a matching synthetic raw-edge manifest row in either orientation."""
    boundary = (
        12
        + (
            record.query_length - len(record.head)
            if record.is_reverse
            else len(record.head)
        )
        * 6
    )
    raw = record.tags["ns"] + 2
    start, end = (0, boundary) if record.is_reverse else (boundary, raw)
    return {
        "read_id": record.query_name,
        "nominal_length_nt": "20",
        "reference_name": record.reference_name,
        "candidate_samples": str(end - start),
        "raw_signal_length": str(raw),
        "model_input_samples": "1200",
        "head_end_base": str(len(record.head)),
        "head_boundary_sample": str(boundary),
        "chunk_start_sample": str(start),
        "chunk_end_sample": str(end),
    }


@pytest.mark.parametrize("reverse", [False, True])
def test_provisional_boundary_reproduces_in_both_orientations(reverse) -> None:
    """BAM reference-oriented A remains A even when acquisition orientation is T."""
    record = SyntheticRecord(reverse)
    result, details = audit.audit_read(
        source_row(record), [record], [record], record.head, 4, 0.1
    )
    assert result["candidate_interval_reproduced"]
    assert result["head_boundary_delta_samples"] == 0
    assert result["longest_exact_A_bases"] == 20
    assert result["longest_A_samples"] == 120
    assert result["terminal_unique_anchor_agrees"]
    assert result["assessment"] == "provenance_reproduced_completeness_unverified"
    assert details["tail_sequence"] == "A" * 20 + "CGTC"


def test_multiple_primary_records_are_not_silently_selected() -> None:
    """Duplicate evidence is surfaced before any read-level boundary claim."""
    record = SyntheticRecord()
    result, _ = audit.audit_read(
        source_row(record), [record], [record, record], record.head, 4, 0.1
    )
    assert result["assessment"] == "missing_or_ambiguous_dorado_primary"


def test_boundary_difference_is_reported_without_relabeling() -> None:
    """An inconsistent historical boundary remains visible in the audit output."""
    record = SyntheticRecord()
    source = source_row(record)
    source["chunk_start_sample"] = str(int(source["chunk_start_sample"]) + 6)
    result, _ = audit.audit_read(source, [record], [record], record.head, 4, 0.1)
    assert not result["candidate_interval_reproduced"]
    assert result["assessment"] == "provenance_disagreement"
    assert result["nominal_length_nt"] == 20

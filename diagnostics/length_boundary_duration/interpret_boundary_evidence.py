"""Project saved supplementary alignments without rereading BAM or raw signal."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def primary_query_interval(
    alignment: dict, primary_reverse: bool, primary_length: int
) -> tuple[int, int]:
    """Return [start, end) bases in primary BAM SEQ, including hard-clip offsets.

    CIGAR describes the supplementary record's own orientation. Reverse its
    query coordinates when that orientation differs from the primary record.
    This maps alignment spans, not signal samples or biological Poly boundaries.
    """
    cigar = alignment["cigar"] or ""
    tokens = re.findall(r"(\d+)([MIDNSHP=X])", cigar)
    if not tokens or "".join(n + op for n, op in tokens) != cigar:
        raise ValueError("missing or invalid CIGAR")
    operations = [(int(n), op) for n, op in tokens]
    length = sum(n for n, op in operations if op in "MISH=X")
    if length != primary_length:
        raise ValueError("CIGAR including hard clips differs from primary length")
    left = right = 0
    for count, operation in operations:
        if operation not in "HS":
            break
        left += count
    for count, operation in reversed(operations):
        if operation not in "HS":
            break
        right += count
    start, end = left, length - right
    if bool(alignment["flag"] & 16) != primary_reverse:
        start, end = length - end, length - start
    if not 0 <= start < end <= primary_length:
        raise ValueError("invalid projected interval")
    return start, end


def supplement_overlaps(evidence: dict) -> list[dict]:
    """Describe all supplementary spans and their overlap with the head suffix."""
    records = evidence["dorado_alignments"]
    primary = [r for r in records if not r["flag"] & (256 | 2048)]
    if len(primary) != 1 or "query_tail_interval" not in evidence:
        return []
    primary = primary[0]
    tail_start, tail_end = evidence["query_tail_interval"]
    rows = []
    for record in records:
        if not record["flag"] & 2048:
            continue
        start, end = primary_query_interval(
            record, bool(primary["flag"] & 16), primary["query_length"]
        )
        rows.append(
            {
                "reference_name": record["reference_name"],
                "mapping_quality": record["mapping_quality"],
                "NM": record["tags"].get("NM"),
                "primary_query_interval": [start, end],
                "head_suffix_overlap_bases": max(
                    0, min(end, tail_end) - max(start, tail_start)
                ),
            }
        )
    return rows


def main() -> None:
    """Export supplementary overlap evidence inside the disposable output tree."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", required=True, type=Path)
    args = parser.parse_args()
    directory = args.audit_dir.resolve()
    allowed = Path(__file__).resolve().parent / "outputs"
    if not directory.is_relative_to(allowed):
        raise ValueError("audit directory must be inside diagnostic outputs/")
    evidence = json.loads((directory / "selected_sequence_evidence.json").read_text())
    rows = [
        {"read_id": row["read_id"], "supplementary": supplement_overlaps(row)}
        for row in evidence
    ]
    with (directory / "supplementary_overlap.json").open("x") as stream:
        json.dump(rows, stream, indent=2)
        stream.write("\n")
    print(json.dumps({"reads": len(rows), "output": str(directory)}))


if __name__ == "__main__":
    main()

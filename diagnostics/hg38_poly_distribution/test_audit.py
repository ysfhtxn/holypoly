"""Regression checks with wrapped, lowercase and ambiguous synthetic DNA."""

import csv
import json
import re
from collections import Counter
from pathlib import Path

from audit import main
from replot import _group_short_lengths

from holypoly.inference.candidates import terminal_candidates


def test_distribution_matches_candidate_rules(tmp_path: Path) -> None:
    """Count whole-contig runs across wraps and split them at ambiguous symbols."""
    records = [
        ["aaaaaaTc", "aaaaaaNaaaaaGGGaaaaa"],
        ["AAAAAAcAAAggAAA", "rTTTTTccTTTTT"],
        ["tttttNtttttRRttttt", "Gttttt"],
    ]
    input_dir = tmp_path / "inputs"
    input_dir.mkdir()
    fasta = input_dir / "test.fa"
    fasta.write_bytes(
        "\r\n".join(
            line
            for index, lines in enumerate(records)
            for line in [f">rec{index}", *lines]
        ).encode("ascii")
    )
    output_dir = tmp_path / "outputs"
    main(["--fasta", str(fasta), "--output-dir", str(output_dir)])
    with (output_dir / "poly_length_distribution.tsv").open() as table:
        rows = list(csv.DictReader(table, delimiter="\t"))
    sequences = ["".join(lines).upper() for lines in records]
    candidates = [
        run
        for sequence in sequences
        for block in re.findall(r"[ACGT]+", sequence)
        for run in terminal_candidates(block, end_margin_bases=len(block))
    ]
    for base in ("A", "T"):
        expected_exact = Counter(
            len(run)
            for sequence in sequences
            for run in re.findall(base + "+", sequence)
        )
        expected_candidates = Counter(
            run.span_bases for run in candidates if run.poly_type == f"poly{base}"
        )
        for method, expected in (
            ("exact", expected_exact),
            ("candidate", expected_candidates),
        ):
            column = f"{method}_poly{base}_count"
            actual = {
                int(row["length_nt"]): int(row[column])
                for row in rows
                if int(row[column])
            }
            assert actual == expected

    summary = json.loads((output_dir / "summary.json").read_text())
    assert summary["record_count"] == len(records)
    assert summary["sequence_bases"] == sum(map(len, sequences))
    assert summary["ambiguous_bases"] == 5
    assert (
        (output_dir / "poly_length_distribution.png")
        .read_bytes()
        .startswith(b"\x89PNG")
    )
    assert (
        "Candidates allowing interruptions"
        in (output_dir / "poly_length_distribution.svg").read_text()
    )


def test_group_short_lengths_preserves_cutoff_and_series() -> None:
    """The cutoff stays in its original bin and each series has its own sum."""
    rows = [
        {"length_nt": 1, "exact_polyA_count": 5, "exact_polyT_count": 6},
        {"length_nt": 4, "exact_polyA_count": 3, "exact_polyT_count": 4},
        {"length_nt": 5, "exact_polyA_count": 7, "exact_polyT_count": 4},
    ]
    assert _group_short_lengths(
        rows, ["exact_polyA_count", "exact_polyT_count"], 5
    ) == [
        {"length_nt": 0, "exact_polyA_count": 8, "exact_polyT_count": 10},
        rows[2],
    ]

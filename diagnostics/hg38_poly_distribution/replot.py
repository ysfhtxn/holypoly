"""Replot an audited distribution with short lengths grouped at 0 nt."""

import argparse
import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from audit import _plot


def _group_short_lengths(
    rows: list[dict[str, int]], count_columns: list[str], cutoff_nt: int
) -> list[dict[str, int]]:
    """Sum each series below the cutoff and keep all other length bins."""
    short = [row for row in rows if row["length_nt"] < cutoff_nt]
    zero_bin = {"length_nt": 0}
    for column in count_columns:
        zero_bin[column] = sum(row[column] for row in short)
    return [zero_bin, *(row for row in rows if row["length_nt"] >= cutoff_nt)]


def main() -> None:
    """Write the rebinned counts and both figure formats from prior audit outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--zero-below-nt", required=True, type=int)
    args = parser.parse_args()
    if args.zero_below_nt < 1:
        parser.error("--zero-below-nt must be positive")

    table_name = "poly_length_distribution.tsv"
    summary = json.loads((args.input_dir / "summary.json").read_text())
    with (args.input_dir / table_name).open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        columns = reader.fieldnames or []
        rows = [{key: int(value) for key, value in row.items()} for row in reader]
    grouped = _group_short_lengths(rows, columns[1:], args.zero_below_nt)

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=False)
    with (output_dir / table_name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, columns, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(grouped)
    rules = summary["candidate_rules"]
    with TemporaryDirectory(prefix=".plot-", dir=output_dir) as cache:
        os.environ.setdefault("MPLCONFIGDIR", cache)
        _plot(
            grouped,
            output_dir,
            Path(summary["reference_filename"]).stem,
            rules["max_interruption_nt"],
            rules["min_target_nt"],
            rules["min_target_fraction"],
            zero_below_nt=args.zero_below_nt,
        )


if __name__ == "__main__":
    main()

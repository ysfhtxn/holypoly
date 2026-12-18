"""Audit continuous A/T runs and interrupted candidates in a reference FASTA."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory


def _summarize(rows: list[dict[str, int]], column: str) -> dict[str, int | None]:
    """Summarize the nonzero length bins of one count series."""
    counts = [(row["length_nt"], row[column]) for row in rows if row[column]]
    return {
        "run_count": sum(count for _, count in counts),
        "runs_ge_10_nt": sum(count for length, count in counts if length >= 10),
        "runs_ge_20_nt": sum(count for length, count in counts if length >= 20),
        "runs_ge_50_nt": sum(count for length, count in counts if length >= 50),
        "max_length_nt": counts[-1][0] if counts else None,
        "total_span_nt": sum(length * count for length, count in counts),
    }


def _plot(
    rows: list[dict[str, int]],
    output_dir: Path,
    reference_name: str,
    max_gap: int,
    min_target: int,
    min_fraction: float,
    *,
    zero_below_nt: int | None = None,
) -> None:
    """Render grouped integer-length bars on logarithmic count axes."""
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    methods = (
        ("exact", "Continuous runs", "Run length (nt)"),
        ("candidate", "Candidates allowing interruptions", "Candidate span (nt)"),
    )
    channels = (
        ("polyA", "Poly(A)", "#3467A1", -0.21),
        ("polyT", "Poly(T)", "#AE551D", 0.21),
    )
    baseline = 0.5
    with mpl.rc_context(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "legend.frameon": False,
            "svg.fonttype": "none",
        }
    ):
        figure, axes = plt.subplots(2, 1, figsize=(7.2, 5.0), layout="constrained")
        figure_title = f"{reference_name} genomic poly length distribution"
        if zero_below_nt is not None:
            figure_title += f"\nLengths <{zero_below_nt} nt grouped at 0 nt"
        figure.suptitle(figure_title, weight="bold")
        for axis, (method, title, xlabel) in zip(axes, methods, strict=True):
            observed_lengths = []
            max_count = 1
            for poly_type, label, color, offset in channels:
                column = f"{method}_{poly_type}_count"
                bins = [(row["length_nt"], row[column]) for row in rows if row[column]]
                if not bins:
                    continue
                lengths, counts = zip(*bins, strict=True)
                observed_lengths.extend(lengths)
                max_count = max(max_count, max(counts))
                axis.bar(
                    [length + offset for length in lengths],
                    [count - baseline for count in counts],
                    bottom=baseline,
                    width=0.42,
                    color=color,
                    linewidth=0,
                    label=label,
                )
            if not observed_lengths:
                axis.text(
                    0.5,
                    0.5,
                    "No observed runs",
                    transform=axis.transAxes,
                    ha="center",
                    va="center",
                )
            axis.set_title(title, loc="left", fontsize=10, weight="bold")
            axis.set_xlabel(xlabel)
            axis.set_ylabel("Count (log scale)")
            axis.set_yscale("log")
            axis.set_ylim(baseline, 10 ** math.ceil(math.log10(max_count * 1.1)))
            axis.set_axisbelow(True)
            axis.grid(axis="y", color="#E1E5E9", linewidth=0.7)
            first = min(observed_lengths, default=1)
            last = max(observed_lengths, default=1)
            x_min = first - 0.7
            x_max = last + max(0.7, (last - first) * 0.015)
            ticks = MaxNLocator(nbins=10, integer=True).tick_values(x_min, x_max)
            tick_gap = ticks[1] - ticks[0]
            axis.set_xticks(
                [
                    first,
                    *(
                        tick
                        for tick in ticks
                        if first + 0.45 * tick_gap < tick <= x_max
                    ),
                ]
            )
            axis.set_xlim(x_min, x_max)

        if axes[0].containers:
            axes[0].legend(loc="upper right", ncols=2)
        axes[1].text(
            0.99,
            0.98,
            f"Max gap {max_gap} nt  ·  ≥{min_target} target nt"
            f"  ·  ≥{min_fraction:.0%} target bases",
            transform=axes[1].transAxes,
            ha="right",
            va="top",
            fontsize=8,
        )
        figure.savefig(output_dir / "poly_length_distribution.png", dpi=300)
        figure.savefig(output_dir / "poly_length_distribution.svg")
        plt.close(figure)


def main(argv: list[str] | None = None) -> None:
    """Scan the input once and write the histograms, source metadata and plot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fasta", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--max-interruption-nt", type=int, default=2)
    parser.add_argument("--min-target-nt", type=int, default=10)
    parser.add_argument("--min-target-fraction", type=float, default=0.8)
    args = parser.parse_args(argv)
    if (
        args.max_interruption_nt < 0
        or args.min_target_nt < 1
        or not 0 < args.min_target_fraction <= 1
    ):
        parser.error("invalid interruption or target thresholds")

    fasta = args.fasta.resolve(strict=True)
    output_dir = args.output_dir.resolve()
    raw_roots = [fasta.parent, args.fasta.absolute().parent]
    if data_root := os.environ.get("HOLYPOLY_DATA_ROOT"):
        raw_roots.append(Path(data_root).resolve())
    if any(output_dir.is_relative_to(root) for root in raw_roots):
        parser.error("output directory must be outside the raw data directories")
    if not fasta.is_file():
        parser.error("FASTA path must be a regular file")

    source_stat = fasta.stat()
    output_dir.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(prefix=".audit-", dir=output_dir) as work:
        scanner = Path(work) / "scan"
        subprocess.run(
            [
                "c++",
                "-O3",
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-pedantic",
                str(Path(__file__).with_name("scan.cpp")),
                "-o",
                str(scanner),
            ],
            check=True,
        )
        started_at = datetime.now(UTC)
        start = time.perf_counter()
        result = subprocess.run(
            [
                str(scanner),
                str(fasta),
                str(args.max_interruption_nt),
                str(args.min_target_nt),
                str(args.min_target_fraction),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        scan_seconds = time.perf_counter() - start
        if result.returncode:
            raise RuntimeError(result.stderr.strip())
        end_stat = fasta.stat()
        if (source_stat.st_size, source_stat.st_mtime_ns) != (
            end_stat.st_size,
            end_stat.st_mtime_ns,
        ):
            raise RuntimeError("the FASTA changed during the scan")

        metrics = {
            key: int(value)
            for key, value in csv.reader(result.stderr.splitlines(), delimiter="\t")
        }
        reader = csv.DictReader(result.stdout.splitlines(), delimiter="\t")
        rows = [{key: int(value) for key, value in row.items()} for row in reader]
        columns = reader.fieldnames or []
        distributions = {column: _summarize(rows, column) for column in columns[1:]}
        for base in ("A", "T"):
            if (
                distributions[f"exact_poly{base}_count"]["total_span_nt"]
                != metrics[f"{base}_bases"]
            ):
                raise RuntimeError(
                    f"continuous run counts do not cover every {base} base"
                )

        summary = {
            "reference_filename": fasta.name,
            "reference_file_size_bytes": source_stat.st_size,
            "reference_file_mtime_utc": datetime.fromtimestamp(
                source_stat.st_mtime, UTC
            ).isoformat(),
            "scan_started_at_utc": started_at.isoformat(),
            "scan_elapsed_seconds": round(scan_seconds, 3),
            **metrics,
            "candidate_rules": {
                "max_interruption_nt": args.max_interruption_nt,
                "min_target_nt": args.min_target_nt,
                "min_target_fraction": args.min_target_fraction,
                "length_nt": "span from first through last target base",
            },
            "distributions": distributions,
        }
        (output_dir / "poly_length_distribution.tsv").write_text(result.stdout)
        (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        os.environ.setdefault("MPLCONFIGDIR", str(Path(work) / "matplotlib"))
        _plot(
            rows,
            output_dir,
            fasta.stem,
            args.max_interruption_nt,
            args.min_target_nt,
            args.min_target_fraction,
        )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

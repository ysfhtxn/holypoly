"""Plot paired cDNA outputs alongside the independent sources of a reference figure."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
from pathlib import Path

from holypoly.core.config import load_config
from holypoly.evaluation.cdna import TOOLS
from holypoly.evaluation.fixed_len import fingerprint, read_unique

LENGTH_FIELDS = tuple(f"{tool}_positive_length_nt" for tool in TOOLS)


def read_local_pairs(
    path: Path, *, common_reads: int, common_positive_reads: int
) -> list[dict[str, str | float]]:
    """Keep the same local read IDs with a finite positive length from both tools."""
    rows = read_unique(path)
    if len(rows) != common_reads:
        raise ValueError("local table and summary disagree on shared read count")
    pairs = []
    for read_id, row in rows.items():
        lengths = {field: float(row[field]) for field in LENGTH_FIELDS if row[field]}
        if any(not math.isfinite(value) or value <= 0 for value in lengths.values()):
            raise ValueError("invalid positive length in the local comparison table")
        if len(lengths) == len(LENGTH_FIELDS):
            pairs.append({"read_id": read_id, **lengths})
    if not pairs or len(pairs) != common_positive_reads:
        raise ValueError("local table and summary disagree on paired positive reads")
    return pairs


def verified_input(inputs: list[dict], suffix: str, work: Path) -> tuple[Path, dict]:
    """Resolve and verify exactly one previously recorded source under work_root."""
    matches = [item for item in inputs if item["path"].endswith(suffix)]
    if len(matches) != 1:
        raise ValueError(f"expected one recorded input ending in {suffix}")
    recorded = matches[0]
    path = Path(recorded["path"]).resolve(strict=True)
    if not path.is_file() or not path.is_relative_to(work):
        raise ValueError("recorded source must be a file inside work_root")
    current = fingerprint(path)
    keys = ("bytes", "sha256")
    if any(current[key] != recorded[key] for key in keys):
        raise ValueError(f"recorded source fingerprint changed for {suffix}")
    return path, {key: current[key] for key in keys}


def main() -> None:
    """Read a completed Holypoly–Dorado comparison and render four distributions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/local.yaml"))
    parser.add_argument("--paired-comparison", type=Path, required=True)
    parser.add_argument("--reference-comparison", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    if config.paths.work_root is None or config.paths.data_root is None:
        raise ValueError("configure work_root and data_root")
    work = config.paths.work_root.resolve(strict=True)
    data = config.paths.data_root.resolve()
    local, reference = (
        (work / path).resolve(strict=True)
        for path in (args.paired_comparison, args.reference_comparison)
    )
    for directory in (local, reference):
        if not directory.is_dir() or not directory.is_relative_to(work):
            raise ValueError("comparison inputs must be directories inside work_root")
    output_arg = work / args.output
    output = output_arg.resolve()
    project = Path(__file__).resolve().parents[1]
    if (
        output == work
        or not output.is_relative_to(work)
        or output.is_relative_to(data)
        or output.is_relative_to(project)
        or output.exists()
        or output_arg.is_symlink()
    ):
        raise ValueError("output must be a new external work-root directory")

    local_summary = json.loads((local / "summary.json").read_text())
    prediction_summary, prediction_digest = verified_input(
        local_summary["inputs"], "/prediction/summary.json", work
    )
    prediction = json.loads(prediction_summary.read_text())
    epoch = int(prediction["epoch"])
    common_reads = local_summary["common_reads"]
    pair_table = local / "common_read_comparison.tsv"
    pairs = read_local_pairs(
        pair_table,
        common_reads=common_reads,
        common_positive_reads=local_summary["common_positive_reads"],
    )

    contract = json.loads((reference / "figure_contract_and_qa.json").read_text())
    reference_inputs = contract.get("relocated_inputs") or contract["inputs"]
    hela, hela_digest = verified_input(
        reference_inputs, "/nano3pseq_hela_fig3d.tsv", work
    )
    shuyi, shuyi_digest = verified_input(reference_inputs, ".xlsx", work)
    historical_shuyi = json.loads((reference / "source_audit.json").read_text())[
        "shuyi"
    ]
    scope = {
        "holypoly_epoch": epoch,
        "selected_holypoly_reads": prediction["selected_primary_bam_reads"],
        "common_reads": common_reads,
        "common_positive_reads": len(pairs),
        "independent_source_bytes": hela_digest["bytes"] + shuyi_digest["bytes"],
    }
    print(json.dumps({**scope, "output": str(output)}, indent=2), flush=True)
    if args.dry_run:
        return

    cache = (work / "cache" / "matplotlib").resolve()
    if not cache.is_relative_to(work) or cache.is_relative_to(data):
        raise ValueError(
            "Matplotlib cache must be inside work_root and outside data_root"
        )
    os.environ["MPLCONFIGDIR"] = str(cache)
    import matplotlib
    from refresh_tool_comparison import (
        NANO3P_HELA,
        SHUYI_293T,
        group_audit,
        read_hela_lengths,
        read_shuyi,
        render_shuyi_context,
        write_json,
        write_table,
    )

    hela_lengths, zeros = read_hela_lengths(hela)
    replicates, shuyi_audit = read_shuyi(
        shuyi, truncated_policy=historical_shuyi["truncated_policy"]
    )
    shuyi_lengths = [
        value for group in replicates.values() for value in group["values"]
    ]
    independent = {NANO3P_HELA: hela_lengths, SHUYI_293T: shuyi_lengths}
    reference_counts = {
        row["series"]: row["positive_entries"]
        for row in contract["image_context_series"]
    }
    if shuyi_audit["count_mismatches"] or any(
        len(values) != reference_counts[series]
        for series, values in independent.items()
    ):
        raise ValueError("independent source counts differ from the reference figure")

    series = {
        tool: [float(row[field]) for row in pairs]
        for tool, field in zip(TOOLS, LENGTH_FIELDS, strict=True)
    }
    output.mkdir(parents=True, exist_ok=False)
    matplotlib.rcParams.update(
        {
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "legend.frameon": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    stats = render_shuyi_context(
        {**series, **independent},
        output,
        zeros,
        shuyi_audit,
        local_cohort_note=(
            f"Holypoly and Dorado both returned positive lengths for {len(pairs):,} "
            f"of {common_reads:,} shared HEK293T reads."
        ),
        holypoly_label=f"Holypoly (epoch {epoch})",
    )
    write_table(output / "local_shared_positive.tsv", pairs)
    write_json(
        output / "figure_contract_and_qa.json",
        {
            **scope,
            "claim": "Paired positive local poly(A) outputs with independent context.",
            "archetype": "quantitative grid",
            "backend": "python/matplotlib",
            "histogram_bin_width_nt": 5,
            "histogram_focus_nt": [0, 300],
            "cdf": "all positive lengths in each displayed series",
            "exports": ["PNG 300 dpi", "PDF", "editable-text SVG"],
            "independent_source_counts_verified": True,
            "nano3p_native_zeros": zeros,
            "shuyi_truncation_policy": shuyi_audit["truncated_policy"],
            "shuyi_replicates": group_audit(replicates),
            "series": stats,
            "input_fingerprints": {
                "local comparison table": {
                    key: value
                    for key, value in fingerprint(pair_table).items()
                    if key != "path"
                },
                "Holypoly prediction summary": prediction_digest,
                NANO3P_HELA: hela_digest,
                SHUYI_293T: shuyi_digest,
            },
            "git_commit": subprocess.check_output(
                ["git", "-C", str(project), "rev-parse", "HEAD"], text=True
            ).strip(),
        },
    )


if __name__ == "__main__":
    main()

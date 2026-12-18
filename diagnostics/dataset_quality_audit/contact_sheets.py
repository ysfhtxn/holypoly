"""Render all fixed audit strata for wave-shape review without external I/O."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

from audit import ROOT, read_table, save_json, stratum


def main() -> None:
    """Plot each sampled read once; hide nominal labels on the review sheets."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args()
    run = args.run_dir.resolve(strict=True)
    if not run.is_relative_to(ROOT / "outputs"):
        raise ValueError("run must remain in diagnostic outputs")
    output = run / "contact-sheets"
    output.mkdir(exist_ok=False)
    os.environ["MPLCONFIGDIR"] = str(ROOT / "outputs/cache/matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = defaultdict(list)
    for row in read_table(run / "read_audit.tsv"):
        groups[row["cohort"], stratum(row)].append(row)
    profiles = {
        row["audit_key"]: row
        for row in json.loads((run / "waveforms.json").read_text())
    }
    index = []
    for number, (group, rows) in enumerate(sorted(groups.items()), start=1):
        rows = sorted(rows, key=lambda row: row["audit_key"])
        fig, axes = plt.subplots(
            len(rows),
            3,
            figsize=(18, 1.25 * len(rows)),
            squeeze=False,
            layout="constrained",
        )
        for pair, row in zip(axes, rows, strict=True):
            for axis, kind in zip(pair, ("full", "boundary", "candidate"), strict=True):
                profile = profiles[row["audit_key"]][kind]
                axis.fill_between(
                    profile["sample"],
                    profile["min_pa"],
                    profile["max_pa"],
                    color="#94a3b8",
                    alpha=0.5,
                    lw=0,
                )
                axis.plot(
                    profile["sample"],
                    profile["median_pa"],
                    color="#334155",
                    lw=0.6,
                )
                axis.axvspan(
                    int(row["chunk_start_sample"]),
                    int(row["chunk_end_sample"]),
                    color="#0d9488",
                    alpha=0.16,
                )
                axis.axvline(
                    int(row["head_boundary_sample"]),
                    color="#d97706",
                    lw=0.7,
                )
                axis.set_xlim(min(profile["sample"]), max(profile["sample"]))
                axis.tick_params(labelsize=6, length=2, pad=1)
                if kind == "full":
                    axis.set_ylabel(row["audit_key"] + "\npA", fontsize=8)
        for axis, kind in zip(
            axes[0], ("Full read", "Head boundary", "Candidate"), strict=True
        ):
            axis.set_title(kind, fontsize=11)
        fig.suptitle(
            "Waveform overview; green = candidate, orange = provisional boundary; "
            "biological identity and completeness unverified",
            fontsize=11,
        )
        name = f"sheet_{number:02d}.png"
        fig.savefig(output / name, dpi=110)
        plt.close(fig)
        index.append(
            {
                "sheet": name,
                "cohort": group[0],
                "stratum": group[1],
                "audit_keys": [row["audit_key"] for row in rows],
            }
        )
    save_json(output / "index.json", index)
    print(f"{len(index)} sheets, {sum(len(g['audit_keys']) for g in index)} reads")


if __name__ == "__main__":
    main()

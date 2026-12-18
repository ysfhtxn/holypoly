"""Render extracted evidence summaries and illustrative cases, without raw I/O."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from audit import ROOT, read_table, save_json, stratum, write_table


def main() -> None:
    """Create charts from fixed tables; chosen examples do not estimate frequency."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args()
    run = args.run_dir.resolve(strict=True)
    if not run.is_relative_to(ROOT / "outputs"):
        raise ValueError("run must remain in diagnostic outputs")
    output = run / "interpretation"
    output.mkdir(exist_ok=False)
    rows = read_table(run / "read_audit.tsv")
    counts = Counter(
        (row["cohort"], stratum(row), row["automatic_assessment"]) for row in rows
    )
    write_table(
        output / "stratum_counts.tsv",
        [
            {"cohort": key[0], "stratum": key[1], "assessment": key[2], "n": n}
            for key, n in sorted(counts.items())
        ],
    )
    flags = Counter(
        (row["cohort"], flag)
        for row in rows
        for flag in row.get("automatic_flags", "").split(";")
        if flag
    )
    write_table(
        output / "risk_flags.tsv",
        [
            {"cohort": key[0], "flag": key[1], "n": n}
            for key, n in sorted(flags.items())
        ],
    )
    os.environ["MPLCONFIGDIR"] = str(ROOT / "outputs/cache/matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = sorted({row["cohort"] for row in rows})
    fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    fractions = []
    for name in names:
        selected = [row for row in rows if row["cohort"] == name]
        fractions.append(
            100
            * sum(row["automatic_assessment"] == "存疑" for row in selected)
            / len(selected)
        )
    bars = ax.bar(names, fractions, color="#d97706")
    for bar, fraction in zip(bars, fractions, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            fraction + 0.8,
            f"{fraction:.1f}%",
            ha="center",
        )
    ax.set(
        ylim=(0, max(fractions) + 8),
        ylabel="Automatically flagged reads (%)",
        title="Stratified audit: risk flags, not label-error rates",
    )
    fig.savefig(output / "risk_summary.png", dpi=150)
    plt.close(fig)
    # A small illustrative set, selected AFTER the random cohort was fixed.
    cases = {}
    for cohort in names:
        group = [row for row in rows if row["cohort"] == cohort]
        flagged = [row for row in group if row["automatic_assessment"] == "存疑"]
        positive = [row for row in group if float(row["nominal_length_nt"]) >= 100]
        for row in sorted(
            flagged, key=lambda r: len(r["automatic_flags"]), reverse=True
        )[:2]:
            cases[row["audit_key"]] = row
        if positive:
            row = min(positive, key=lambda r: int(r["candidate_samples"]))
            cases[row["audit_key"]] = row
        zero = [row for row in group if float(row["nominal_length_nt"]) == 0]
        if zero:
            row = zero[len(zero) // 2]
            cases[row["audit_key"]] = row
    save_json(
        output / "illustrative_case_selection.json",
        {
            "selection": (
                "two flagged, shortest >=100nt, one zero per cohort; illustrative only"
            ),
            "audit_keys": list(cases),
        },
    )
    profiles = {
        row["audit_key"]: row
        for row in json.loads((run / "waveforms.json").read_text())
    }
    chosen = list(cases.values())
    for offset in range(0, len(chosen), 6):
        group = chosen[offset : offset + 6]
        fig, axes = plt.subplots(
            len(group),
            2,
            figsize=(15, len(group) * 2.5),
            squeeze=False,
            layout="constrained",
        )
        for pair, row in zip(axes, group, strict=True):
            for axis, kind in zip(pair, ("full", "candidate"), strict=True):
                p = profiles[row["audit_key"]][kind]
                axis.fill_between(
                    p["sample"],
                    p["min_pa"],
                    p["max_pa"],
                    color="#94a3b8",
                    alpha=0.5,
                    lw=0,
                )
                axis.plot(p["sample"], p["median_pa"], color="#334155", lw=0.7)
                axis.axvspan(
                    int(row["chunk_start_sample"]),
                    int(row["chunk_end_sample"]),
                    color="#0d9488",
                    alpha=0.15,
                )
                axis.set(
                    xlim=(min(p["sample"]), max(p["sample"])),
                    xlabel="Raw sample",
                    ylabel="Current (pA)",
                )
            pair[0].set_title(
                f"{row['audit_key']} | {row['cohort']} | "
                f"nominal {row['nominal_length_nt']} nt | {row['poly_type']}",
                fontsize=9,
            )
            pair[1].set_title(
                f"Candidate {row['candidate_samples']} samples; "
                f"called longest A {row.get('observed_sequence_length_nt', '?')} "
                "(not truth)",
                fontsize=9,
            )
        fig.suptitle("Illustrative signal cases; no endpoint/length truth assigned")
        fig.savefig(output / f"illustrative_cases_{offset // 6 + 1}.png", dpi=140)
        plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()

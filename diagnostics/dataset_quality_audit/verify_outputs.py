"""Check local audit completeness and provenance without reopening raw inputs."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from audit import ROOT, digest, read_table, save_json, stratum


def main() -> None:
    """Fail explicitly when selected reads, plots or provenance do not agree."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args()
    run = args.run_dir.resolve(strict=True)
    if not run.is_relative_to(ROOT / "outputs"):
        raise ValueError("run must remain in diagnostic outputs")
    plan = json.loads((run / "plan.json").read_text())
    summary = json.loads((run / "extraction_summary.json").read_text())
    rows = read_table(run / "read_audit.tsv")
    expected = plan["selected_rows"]
    keys = {row["audit_key"] for row in rows}
    assert len(rows) == len(keys) == expected
    assert len({row["read_id"] for row in rows}) == plan["unique_raw_reads"]
    assert summary["status"] == "complete" and summary["rows"] == expected
    assert all(row["signal_status"] == "ok" for row in rows)
    assert all(row["head_boundary_delta_samples"] == "0" for row in rows)
    assert all(row["independent_length_status"] == "not_available" for row in rows)
    assert all(row["low_variance_rejected"] == "False" for row in rows)
    assert {row["split"] for row in rows} == {"train", "validation"}
    groups = Counter((row["cohort"], stratum(row)) for row in rows)
    assert all(count == plan["per_group"] for count in groups.values())
    profiles = json.loads((run / "waveforms.json").read_text())
    assert len(profiles) == expected
    assert {row["audit_key"] for row in profiles} == keys
    plots = list((run / "analysis").rglob("*.svg"))
    assert len(plots) == expected
    sheets = json.loads((run / "contact-sheets/index.json").read_text())
    sheet_keys = [key for sheet in sheets for key in sheet["audit_keys"]]
    assert len(sheet_keys) == expected and set(sheet_keys) == keys
    assert all((run / "contact-sheets" / sheet["sheet"]).is_file() for sheet in sheets)
    before_after = summary["bam_scans"] + summary["pod5_read_only_checks"]
    assert all(source["before"] == source["after"] for source in before_after)
    for name, sha256 in plan["code_sha256"].items():
        assert digest(run / "code_snapshot" / f"{name}.txt") == sha256
    reviewed = read_table(run / "visual-review/review_counts.tsv")
    totals = {
        key: sum(int(row[key]) for row in reviewed)
        for key in ("n", "manually_reviewed", "credible", "suspect", "undetermined")
    }
    assert totals["n"] == expected
    assert (
        sum(totals[key] for key in ("credible", "suspect", "undetermined")) == expected
    )
    result = {
        "status": "passed",
        "reads": expected,
        "unique_reads": plan["unique_raw_reads"],
        "strata": len(groups),
        "per_stratum": plan["per_group"],
        "svg_plots": len(plots),
        "contact_sheets": len(sheets),
        "automatic_assessments": dict(Counter(r["automatic_assessment"] for r in rows)),
        "detailed_review_merged_totals": totals,
        "recorded_input_fingerprints_unchanged": True,
        "extraction_snapshot_hashes_verified": True,
        "external_data_reopened_by_verification": False,
        "gpu_or_model_used": False,
    }
    save_json(run / "verification.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Verify completed local artifacts and original input fingerprints."""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

from common import ROOT, fingerprint, read_table, save_json, sha256


def verify(output: Path) -> dict:
    """Check identities, head exclusion, pairing and source stability."""
    from holypoly.training.data import load_training_manifest
    from holypoly.training.sequence_data import load_sequence_manifest

    plan = json.loads((output / "plan.json").read_text())
    summary = json.loads((output / "export_summary.json").read_text())
    catalog = json.loads((output / "catalog_summary.json").read_text())
    signal = json.loads((output / "signal_summary.json").read_text())
    evidence = read_table(output / "read_evidence.tsv")
    ids = {r["read_id"] for r in evidence}
    if len(ids) != len(evidence) or len(ids) != catalog["selected_for_signal"]:
        raise ValueError("audit UUID identity/count mismatch")
    if any(r["split"] not in {"train", "validation"} for r in evidence):
        raise ValueError("test/conflicting split entered sampled signals")
    if any(r["metadata_status"] != "metadata_eligible" for r in evidence):
        raise ValueError("invalidated metadata entered signal sample")
    manifest = output / "length_manifest.tsv"
    records = load_training_manifest(manifest) if summary["main_weak_reads"] else ()
    main_ids = {r.read_id for r in records}
    if main_ids != {r["read_id"] for r in evidence if r["pool"] == "main_weak"}:
        raise ValueError("main manifest and evidence differ")
    for row in records:
        if (
            not row.head_excluded
            or row.poly_is_complete is not None
            or row.poly_start_sample is not None
            or row.poly_end_sample is not None
            or row.true_length_nt != row.nominal_length_nt
        ):
            raise ValueError("weak-label provenance/unknown-boundary contract violated")
        if not 0 < row.chunk_length_samples <= row.input_length_samples:
            raise ValueError("truncated or invalid length input")
    sequence_path = output / "sequence_manifest.tsv"
    paired = read_table(sequence_path)
    if paired:
        load_sequence_manifest(
            sequence_path,
            records,
            source_manifest_sha256=sha256(manifest),
            data_root=Path(plan["data_root"]),
        )
    if sha256(manifest) != summary["length_manifest_sha256"]:
        raise ValueError("exported length manifest changed")
    if sha256(sequence_path) != summary["sequence_manifest_sha256"]:
        raise ValueError("exported sequence manifest changed")
    if sha256(Path(plan["reference"])) != plan["reference_sha256"]:
        raise ValueError("original reference changed")
    for path, expected in plan["input_fingerprints"].items():
        if fingerprint(Path(path)) != expected:
            raise ValueError("original BAM fingerprint changed")
    for check in signal["source_checks"]:
        if (
            check["before"] != check["after"]
            or fingerprint(Path(check["path"])) != check["before"]
        ):
            raise ValueError("original POD5 fingerprint changed")
    with sqlite3.connect(f"file:{output / 'catalog.sqlite'}?mode=ro", uri=True) as db:
        selected = {r[0] for r in db.execute("SELECT read_id FROM sample_records")}
        if selected != ids:
            raise ValueError("catalog/sample evidence mismatch")
        selected_metadata = db.execute(
            "SELECT COUNT(*) FROM signal_evidence"
        ).fetchone()[0]
        if selected_metadata != len(evidence):
            raise ValueError("signal evidence table count mismatch")
    if len(json.loads((output / "waveforms.json").read_text())) != signal[
        "signal_status"
    ].get("ok", 0):
        raise ValueError("waveform count mismatch")
    return {
        "checks_passed": True,
        "sampled_reads": len(evidence),
        "length_records": len(records),
        "paired_sequence_records": len(paired),
        "original_BAM_files_stable": len(plan["input_fingerprints"]),
        "original_POD5_files_stable": len(signal["source_checks"]),
        "GPU_used": False,
        "model_used": False,
        "limitations": (
            "Structural and fingerprint checks only; no read-level truth certification"
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve(strict=True)
    if not output.is_relative_to(ROOT / "outputs"):
        raise ValueError("verification must use a local experiment output")
    result = verify(output)
    if args.report:
        save_json(output / "verification.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))

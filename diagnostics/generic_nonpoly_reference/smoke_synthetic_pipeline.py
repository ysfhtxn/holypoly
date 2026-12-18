"""Exercise preflight, synthetic BAM extraction and CPU fits end to end."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from array import array
from datetime import UTC, datetime

from common import ROOT, digest, save_json


def main() -> None:
    """Use the existing Bonito Python for synthetic IO; never access real reads."""
    import pysam

    root = (
        ROOT
        / "outputs"
        / (f"synthetic-smoke-{datetime.now(UTC):%Y%m%d-%H%M%S}-{os.getpid()}")
    )
    root.mkdir(parents=True, exist_ok=False)
    inputs = root / "fixtures"
    inputs.mkdir()
    bam = inputs / "synthetic.bam"
    cohort = inputs / "cohort.tsv"
    rows = []
    with pysam.AlignmentFile(str(bam), "wb", header={"HD": {"VN": "1.6"}}) as stream:
        for split in ("train", "validation"):
            for nominal in (0, 20, 40, 60, 80, 100, 150):
                for index in range(4):
                    name = f"synthetic-{split}-{nominal}-{index}"
                    sequence = "ACGT" * 130 + "A" * (12 + nominal // 2)
                    if nominal == 0:
                        sequence = "ACGT" * 130
                    # Vary generic dwell independently of split and construct identity.
                    blocks_per_base = 2 + index % 2
                    moves = [6] + ([1] + [0] * (blocks_per_base - 1)) * len(sequence)
                    record = pysam.AlignedSegment()
                    record.query_name = name
                    record.query_sequence = sequence
                    record.flag = 4
                    record.query_qualities = array("B", [30] * len(sequence))
                    record.set_tag("mv", array("b", moves))
                    record.set_tag("ts", 0)
                    record.set_tag("ns", len(sequence) * blocks_per_base * 6)
                    stream.write(record)
                    rows.append(
                        {
                            "read_id": name,
                            "split": split,
                            "nominal_length_nt": nominal,
                            "candidate_samples": (nominal + 15) * 12 + index * 13,
                            "old_head_predictor_must_not_be_imported": 9999,
                        }
                    )
    with cohort.open("x") as stream:
        writer = csv.DictWriter(stream, rows[0], delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    original = digest(bam)
    env = {
        **os.environ,
        "PYTHONPATH": str(ROOT.parent.parent / "src"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "TMPDIR": str(root),
    }
    analysis_python = ROOT.parent.parent / ".venv/bin/python"
    base_args = ["--cohort", str(cohort), "--source-name", "synthetic-only"]
    # An invalid BAM proves that metadata-only preflight does not parse records.
    placeholder = inputs / "not-a-real-bam.bam"
    placeholder.write_bytes(b"synthetic preflight placeholder\n")
    commands = [
        [
            str(analysis_python),
            str(ROOT / "prepare.py"),
            *base_args,
            "--bam",
            str(placeholder),
            "--output-dir",
            str(root / "preflight"),
        ],
        [
            sys.executable,
            str(ROOT / "prepare.py"),
            *base_args,
            "--bam",
            str(bam),
            "--output-dir",
            str(root / "scan"),
            "--scan-bam",
        ],
        [
            str(analysis_python),
            str(ROOT / "fit.py"),
            "--audit-dir",
            str(root / "scan"),
            "--bootstrap-repeats",
            "20",
            "--shuffle-repeats",
            "3",
        ],
    ]
    for index, command in enumerate(commands):
        with (root / f"stage-{index}.log").open("x") as log:
            subprocess.run(
                command,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                cwd=ROOT.parent.parent,
            )
    assert not (root / "preflight/features.tsv").exists()
    scan = json.loads((root / "scan/scan_summary.json").read_text())
    assert scan["cohort_rows_retained"] == len(rows) == 56
    assert scan["selected_primary_found"] == 56
    assert scan["source_unchanged"]
    summary_path = root / "scan/fit-seed-20260923/summary.json"
    summary = json.loads(summary_path.read_text())
    assert summary["validation_rows"] == summary["train_rows"] == 28
    assert len(summary["validation_metrics"]) == 4
    assert not summary["gpu_used"] and not summary["test_used"]
    assert digest(bam) == original
    # Existing output protection must fail before changing the original plan.
    plan_path = root / "scan/plan.json"
    plan_hash = digest(plan_path)
    with (root / "refuse-overwrite.log").open("x") as log:
        repeated = subprocess.run(
            commands[1], env=env, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT.parent.parent
        )
    assert repeated.returncode != 0 and digest(plan_path) == plan_hash
    save_json(
        root / "TEST_RESULT.json",
        {
            "status": "passed",
            "synthetic_only": True,
            "preflight_did_not_parse_bam": True,
            "source_bam_unchanged": True,
            "cohort_reads_retained": 56,
            "no_old_head_predictors": True,
            "fits": list(summary["validation_metrics"]),
            "overwrite_refused": True,
            "gpu_used": False,
            "commands": commands,
        },
    )
    print(json.dumps({"synthetic_pipeline": "passed", "output_dir": str(root)}))


if __name__ == "__main__":
    main()

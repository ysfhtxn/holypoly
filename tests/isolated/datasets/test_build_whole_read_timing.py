"""Exercise whole-read timing derivation and the launcher on synthetic inputs."""

from __future__ import annotations

import array
import csv
import math
import os
import subprocess

import pysam
import pytest

from holypoly.datasets import build_head_free_platform_qc_from_raw as head_free
from holypoly.datasets import build_whole_read_timing as derived
from holypoly.datasets import prepare_timing_reference
from holypoly.inference.timing_reference import (
    WHOLE_READ_TIMING_SCHEMA,
    missing_whole_read_timing,
    whole_read_timing_from_record,
)
from holypoly.training.data import load_training_manifest
from holypoly.training.dataset_bundle import resolve_dataset_bundle
from holypoly.training.timing_reference import load_timing_references
from tests.isolated.datasets.test_build_strict_poly_dataset import (
    strict_fixture as strict_fixture,
)
from tests.isolated.datasets.test_build_strict_poly_from_raw import (
    raw_fixture as raw_fixture,
)


@pytest.mark.parametrize("flag", [0, 16])
def test_whole_read_uses_called_span_in_original_samples(flag: int) -> None:
    """Skip leading empty moves, respect the clipped final move, keep orientation."""
    row = pysam.AlignedSegment()
    row.query_sequence = "ACG"
    row.flag = flag
    row.set_tag("mv", array.array("b", [4, 0, 1, 0, 2, 0]))
    row.set_tag("ts", 3)
    row.set_tag("ns", 22)
    assert whole_read_timing_from_record(row) == {
        "reference_available": 1,
        "reference_status": "ok",
        "reference_samples_per_base": 5.0,
        "called_start_sample": 7,
        "called_end_sample": 22,
        "called_bases": 3,
    }


def test_derived_dataset_binds_same_reads_and_auto_enables_tcn(
    raw_fixture, monkeypatch
):
    """Publish metadata copies and cover a missing timer without dropping the read."""
    parent_args, data, work = raw_fixture
    parent_args.run = True
    parent_args.target_per_group = 3
    head_free.run(parent_args)
    parent = work / parent_args.output_dir / "head_free_qc"
    parent_length = parent / "length/manifest.tsv"
    parent_sequence = parent / "sequence/sequence_manifest.tsv"
    records = load_training_manifest(parent_length)
    missing_id = next(r.read_id for r in records if r.training_length_nt == 0)

    def extract(record):
        if record.query_name == missing_id:
            return missing_whole_read_timing("missing_move_tags")
        return whole_read_timing_from_record(record)

    monkeypatch.setattr(
        prepare_timing_reference, "whole_read_timing_from_record", extract
    )
    args = derived.build_parser().parse_args(
        [
            "--data-root",
            str(data),
            "--work-root",
            str(work),
            "--dataset-dir",
            str(parent_args.output_dir),
            "--output-dir",
            "metadata/derived",
        ]
    )
    output = work / args.output_dir
    assert derived.run(args)["status"] == "planned"
    assert not output.exists()
    args.run = True
    summary = derived.run(args)
    assert summary["status"] == "complete"
    assert summary["selected_reads"] == summary["records_scanned"] == 12
    assert summary["timing_status_counts"] == {"ok": 11, "missing_move_tags": 1}
    length, sequence = (
        output / "length/manifest.tsv",
        output / "sequence/sequence_manifest.tsv",
    )
    assert length.read_bytes() == parent_length.read_bytes()
    assert sequence.read_bytes() == parent_sequence.read_bytes()
    table = output / "timing/whole_read_timing.tsv"
    with table.open(newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    assert [row["read_id"] for row in rows] == [row.read_id for row in records]
    assert {row["called_bases"] for row in rows} == {"", "500"}
    mapping = load_timing_references(
        table, records, source_manifest=length, whole_read=True
    )
    assert mapping[missing_id] == (0, 0, 0)
    assert mapping[next(r.read_id for r in records if r.read_id != missing_id)] == (
        math.log1p(10),
        0,
        1,
    )
    with pytest.raises(ValueError, match="provenance"):
        load_timing_references(table, records, source_manifest=length)

    model = work / "synthetic-model"
    model.mkdir()
    (model / "config.toml").write_text(
        "[model.encoder.transformer_encoder]\ndepth=2\n[model.seqdist]\nstate_len=3\n"
    )
    config = work / "synthetic.yaml"
    config.write_text(
        f"paths:\n  data_root: {data}\n  work_root: {work}\n"
        f"training:\n  bonito_model: {model}\n"
    )
    environment = {
        **os.environ,
        "GPU_ID": "0",
        "EXPERIMENT_ID": "synthetic-whole-read",
        "RESUME": "0",
        "INITIALIZE_FROM": "",
        "RESUME_FROM": "",
        "HEAD_TYPE": "",
        "USE_TIMING_REFERENCE": "",
        "TIMING_REFERENCE_MANIFEST": "",
    }
    completed = subprocess.run(
        [
            "bash",
            "scripts/run_joint_training.sh",
            "--dataset-dir",
            str(args.output_dir),
            str(config),
            "--dry-run",
        ],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert (
        f'"timing_reference_schema": "{WHOLE_READ_TIMING_SCHEMA}"' in completed.stdout
    )
    assert str(table) in completed.stdout
    assert not (work / "models/synthetic-whole-read").exists()

    table.write_bytes(table.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        resolve_dataset_bundle(output, work_root=work, data_root=data)

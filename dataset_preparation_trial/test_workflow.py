"""Synthetic tests: order independence, split isolation and bounded signal views."""

from __future__ import annotations

import sqlite3

import pytest
from catalog import StratifiedReservoir, build_catalog
from common import historical_splits, new_split, rank_read, write_table


def test_bottom_k_is_independent_of_record_order():
    """Reversed BAM order yields the same selected UUIDs."""
    expected = None
    for ids in (range(100), reversed(range(100))):
        sample = StratifiedReservoir(10)
        for number in ids:
            row = {"read_id": str(number), "rank": rank_read(str(number), 7)}
            sample.consider(("sample", 150, "reverse", "train"), row, lambda: "SAM")
        found = {r[0]["read_id"] for r in sample.rows()}
        if expected is None:
            expected = found
        assert found == expected
    assert len(expected) == 10


def test_split_conflicts_are_quarantined(tmp_path):
    """An old validation/train overlap cannot silently become fresh evaluation."""
    paths = [tmp_path / "a.tsv", tmp_path / "b.tsv"]
    write_table(
        paths[0],
        [{"read_id": "a", "split": "train"}, {"read_id": "b", "split": "test"}],
    )
    write_table(paths[1], [{"read_id": "a", "split": "validation"}])
    history, inputs = historical_splits(paths)
    assert history == {"a": "conflict", "b": "test"}
    assert len(inputs) == 2
    assert new_split("constant-UUID", 9) == new_split("constant-UUID", 9)


def synthetic_bams(tmp_path):
    """Create tiny synthetic BAMs; they contain no external read data."""
    import array
    import random
    import uuid

    import pysam

    rng = random.Random(23)
    heads = {n: "".join(rng.choices("ACGT", k=240)) for n in ("x_0A", "y_150A")}
    header = {
        "HD": {"VN": "1.6"},
        "SQ": [{"SN": n, "LN": len(s)} for n, s in heads.items()],
    }
    bon, dor = tmp_path / "bonito.bam", tmp_path / "dorado.bam"
    ids = []
    with (
        pysam.AlignmentFile(str(bon), "wb", header=header) as b,
        pysam.AlignmentFile(str(dor), "wb", header=header) as d,
    ):
        for i in range(80):
            read_id = str(uuid.UUID(int=i + 1))
            ids.append(read_id)
            r = pysam.AlignedSegment(b.header)
            r.query_name = read_id
            r.reference_id = i % 2
            r.reference_start = 0
            r.mapping_quality = 60
            r.flag = 16 if i % 4 >= 2 else 0
            r.query_sequence = list(heads.values())[i % 2] + "A" * 10
            r.query_qualities = pysam.qualitystring_to_array("I" * 250)
            r.cigartuples = [(0, 240), (4, 10)]
            r.set_tag("mv", array.array("b", [6] + [1] * 250))
            r.set_tag("ts", 12)
            r.set_tag("ns", 1512)
            r.set_tag("fn", "synthetic.pod5")
            b.write(r)
            d.write(r)
    return heads, bon, dor, ids


def test_catalog_keeps_all_metadata_but_only_bounded_signals(tmp_path):
    """Both zero orientations survive; heldout/conflicting IDs are not sampled."""
    heads, bon, dor, ids = synthetic_bams(tmp_path)
    history = {key: "train" if i % 3 else "validation" for i, key in enumerate(ids)}
    history[ids[0]] = "test"
    history[ids[1]] = "conflict"
    settings = {"seed": 7, "per_stratum": 4, "min_mapping_quality": 20}
    plan = {
        "settings": settings,
        "max_records": 0,
        "sources": [
            {
                "name": "synthetic",
                "bonito_bam": str(bon),
                "dorado_bam": str(dor),
                "pod5_dir": str(tmp_path),
            }
        ],
    }
    result = build_catalog(plan, heads, history, tmp_path)
    db = sqlite3.connect(tmp_path / "catalog.sqlite")
    assert db.execute("SELECT COUNT(*) FROM reads").fetchone()[0] == 80
    sampled = {r[0] for r in db.execute("SELECT read_id FROM sample_records")}
    assert ids[0] not in sampled and ids[1] not in sampled
    assert len(sampled) == 16
    assert {
        r[0]
        for r in db.execute(
            "SELECT DISTINCT orientation FROM reads WHERE nominal_length_nt=0"
        )
    } == {"forward", "reverse"}
    assert result["scan_scope"] == "whole_declared_BAMs"
    db.close()


def test_historical_duplicate_rejected(tmp_path):
    """Duplicate historical UUID rows cannot silently overwrite each other."""
    p = tmp_path / "history.tsv"
    write_table(p, [{"read_id": "a", "split": "train"}] * 2)
    with pytest.raises(ValueError, match="duplicate"):
        historical_splits([p])


def test_signal_low_variance_and_invalid_values():
    """A flat homopolymer is retained; NaN and invalid intervals are rejected."""
    import numpy as np
    from inspect_signals import THRESHOLDS
    from signals import signal_metrics, supplementary_span

    adc = np.full(200, 100, dtype=np.int16)
    cfg = {**THRESHOLDS, "minimum_candidate_samples": 12}
    metrics, _ = signal_metrics(adc, adc.astype(float), 0, 200, cfg)
    assert metrics["signal_flags"] == ""
    assert metrics["candidate_std_pa"] == 0
    assert not metrics["low_variance_rejected"]
    bad = adc.astype(float)
    bad[5] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        signal_metrics(adc, bad, 0, 200, cfg)
    with pytest.raises(ValueError, match="coordinates"):
        signal_metrics(adc, adc.astype(float), 0, 201, cfg)
    assert supplementary_span([(5, 20), (0, 50), (4, 30)], False, False, 100) == (
        20,
        70,
    )
    assert supplementary_span([(5, 20), (0, 50), (4, 30)], True, False, 100) == (30, 80)
    assert supplementary_span([(0, 99)], False, False, 100) is None


def test_long_candidate_is_not_truncated(tmp_path):
    """Long raw-edge candidates stay in their pool, with their full sample count."""
    import json

    import numpy as np
    import pysam
    from inspect_signals import inspect_record

    heads, _, dor, _ = synthetic_bams(tmp_path)
    with pysam.AlignmentFile(str(dor), "rb") as stream:
        r = next(
            record
            for record in stream
            if record.reference_name == "y_150A" and not record.is_reverse
        )
    r.set_tag("ns", 15000)
    settings = json.loads(
        (__import__("pathlib").Path(__file__).parent / "settings.json").read_text()
    )
    source = {
        "read_id": r.query_name,
        "source": "synthetic",
        "reference_name": r.reference_name,
        "nominal_length_nt": 150,
        "split": "train",
        "pod5_path": "synthetic.pod5",
        "orientation": "forward",
    }
    adc = np.full(15000, 100, dtype=np.int16)
    evidence, _, _ = inspect_record(
        r, source, adc, adc.astype(float), heads, settings, []
    )
    assert evidence["pool"] == "long_candidate"
    assert evidence["candidate_samples"] == 15000 - (12 + 240 * 6)
    assert evidence["chunk_end_sample"] == 15000
    assert evidence["poly_is_complete"] == ""


def test_shared_move_boundary_rejected(tmp_path):
    """A head/downstream shared move block cannot silently leak head into input."""
    import array

    import pysam

    from holypoly.datasets.prepare import head_poly_bounds

    heads, _, dor, _ = synthetic_bams(tmp_path)
    with pysam.AlignmentFile(str(dor), "rb") as stream:
        record = next(stream)
    moves = [1] * 250
    moves[239], moves[240] = 2, 0
    record.set_tag("mv", array.array("b", [6] + moves))
    with pytest.raises(ValueError, match="share_move_block"):
        head_poly_bounds(record, len(heads[record.reference_name]), 1512, 12000)


def test_path_confinement_and_fresh_output(tmp_path):
    """Neither symlink escapes nor overwriting old outputs is allowed."""
    from common import fresh_output, within

    child = tmp_path / "raw"
    child.mkdir()
    link = child / "escape"
    link.symlink_to(tmp_path)
    with pytest.raises(ValueError, match="outside"):
        within(link, child)
    with pytest.raises(ValueError, match="new child"):
        fresh_output(tmp_path, child)


def test_synthetic_catalog_signal_export_and_real_consumer(tmp_path):
    """Exercise paired manifests, native data slicing, padding and failure isolation."""
    import json
    from pathlib import Path
    from types import SimpleNamespace

    import numpy as np
    import torch
    from common import sha256
    from export_views import export_views
    from inspect_signals import inspect_selected

    from holypoly.training.data import (
        PolyTrainingDataset,
        collate_poly_training_examples,
        load_training_manifest,
    )

    heads, bon, dor, ids = synthetic_bams(tmp_path)
    reference = tmp_path / "ref.fa"
    reference.write_text("".join(f">{n}\n{s}\n" for n, s in heads.items()))
    pod = tmp_path / "synthetic.pod5"
    pod.touch()
    settings = json.loads((Path(__file__).parent / "settings.json").read_text())
    settings.update(seed=7, per_stratum=4)
    plan = {
        "settings": settings,
        "max_records": 0,
        "data_root": str(tmp_path),
        "reference": str(reference),
        "reference_sha256": sha256(reference),
        "sources": [
            {
                "name": "synthetic",
                "bonito_bam": str(bon),
                "dorado_bam": str(dor),
                "pod5_dir": str(tmp_path),
            }
        ],
    }
    history = {key: "train" if i % 3 else "validation" for i, key in enumerate(ids)}
    build_catalog(plan, heads, history, tmp_path)
    requested = []

    class Reader:
        def __init__(self, path):
            assert path == pod

        def reads(self, selection, missing_ok):
            requested.extend(selection)
            yield SimpleNamespace(
                signal=np.full(1512, 100, dtype=np.int16),
                calibration=SimpleNamespace(offset=0, scale=1),
                run_info=SimpleNamespace(
                    sample_rate=5000,
                    acquisition_id="synthetic",
                    protocol_run_id="synthetic",
                ),
                pore=SimpleNamespace(channel=1),
            )

        def close(self):
            pass

    summary = inspect_selected(plan, tmp_path, Reader)
    assert summary["reads"] == len(set(requested)) == 16
    assert summary["pools"] == {"main_weak": 16}
    assert summary["head_sequence_reads"] == 16
    result = export_views(plan, tmp_path)
    assert result["main_weak_reads"] == result["paired_sequence_reads"] == 16
    records = load_training_manifest(tmp_path / "length_manifest.tsv")
    assert {r.orientation for r in records if r.true_length_nt == 0} == {
        "forward",
        "reverse",
    }
    dataset = PolyTrainingDataset(
        records, lambda path, rid: torch.arange(1512, dtype=torch.float32)
    )
    examples = [dataset[i] for i in range(len(dataset))]
    for example in examples:
        r = example.record
        actual = r.chunk_length_samples
        assert torch.equal(
            example.signal[:actual],
            torch.arange(r.chunk_start_sample, r.chunk_end_sample, dtype=torch.float32),
        )
        assert example.signal[actual:].count_nonzero() == 0
        assert actual < len(example.signal) == 12000
    batch = collate_poly_training_examples(examples)
    assert int((~batch.raw_padding_mask).sum()) == sum(
        r.chunk_length_samples for r in records
    )
    assert not any(r.split.value == "test" for r in records)
    with pytest.raises(FileExistsError):
        export_views(plan, tmp_path)


def test_preflight_does_not_open_sequencing_records_or_write(tmp_path, monkeypatch):
    """Planning only stats BAM/POD5 paths and reads small metadata/reference."""
    import argparse
    import json
    from pathlib import Path

    import common
    import pysam
    from prepare import preflight

    raw, work, trial = (tmp_path / name for name in ("raw", "work", "trial"))
    for path in (raw, work, trial):
        path.mkdir()
    heads = raw / "ref.fa"
    heads.write_text(">synthetic_0A\nACGTACGTACGTACGT\n")
    for name in ("a.bam", "b.bam"):
        (raw / name).touch()
    (raw / "pod5").mkdir()
    config = tmp_path / "config.yaml"
    config.write_text(f"paths:\n  data_root: {raw}\n  work_root: {work}\n")
    settings = json.loads((Path(__file__).parent / "settings.json").read_text())
    settings.update(
        reference="ref.fa",
        split_manifests=[],
        sources=[
            {
                "name": "synthetic",
                "bonito_bam": "a.bam",
                "dorado_bam": "b.bam",
                "pod5_dir": "pod5",
            }
        ],
    )
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(settings))
    monkeypatch.setattr(common, "ROOT", trial)
    for variable in ("HOLYPOLY_DATA_ROOT", "HOLYPOLY_WORK_ROOT"):
        monkeypatch.delenv(variable, raising=False)

    def forbidden(*args, **kwargs):
        raise AssertionError("preflight opened BAM")

    monkeypatch.setattr(pysam, "AlignmentFile", forbidden)
    output = trial / "outputs" / "new"
    args = argparse.Namespace(
        config=config, settings=path, output_dir=output, max_records=0
    )
    result = preflight(args)
    assert result["resources"]["signals_upper_bound"] == 40
    assert not output.exists() and list(trial.iterdir()) == []


def test_duplicate_primary_cannot_survive_sampling(tmp_path):
    """Repeated primary alignment invalidates an otherwise sampled UUID."""
    import pysam

    heads, bon, dor, ids = synthetic_bams(tmp_path)
    duplicate = tmp_path / "duplicates.bam"
    with pysam.AlignmentFile(str(dor), "rb") as original:
        records = list(original)
        header = original.header
    with pysam.AlignmentFile(str(duplicate), "wb", header=header) as stream:
        for record in records:
            stream.write(record)
        stream.write(records[0])
    plan = {
        "settings": {"seed": 7, "per_stratum": 4, "min_mapping_quality": 20},
        "max_records": 0,
        "sources": [
            {
                "name": "synthetic",
                "bonito_bam": str(bon),
                "dorado_bam": str(duplicate),
                "pod5_dir": str(tmp_path),
            }
        ],
    }
    build_catalog(plan, heads, {key: "train" for key in ids}, tmp_path)
    with sqlite3.connect(tmp_path / "catalog.sqlite") as db:
        status, count = db.execute(
            "SELECT metadata_status,primary_count FROM reads WHERE read_id=?", (ids[0],)
        ).fetchone()
        assert (status, count) == ("duplicate_primary", 2)
        assert (
            db.execute(
                "SELECT COUNT(*) FROM sample_records WHERE read_id=?", (ids[0],)
            ).fetchone()[0]
            == 0
        )

"""Verify and freeze only the archived polyA2p5per split and paired heads."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from collect import ARCHIVE, check_output, now, rank, source_dirs, write
from locked import digest, fixed_config, load_rows, read
from replay import reader_for

from holypoly.training.data import (
    ManifestSplit,
    PolyTrainingDataset,
    _parse_manifest_row,
)
from holypoly.training.sequence_data import SequenceDataset, SequenceRecord

HERE = Path(__file__).resolve().parent
CFG = read(HERE / "design.json")
PLAN = HERE.parent / "encoder_position/ABLATION.md"


def signature(items):
    """Hash a sequence unambiguously, retaining ordering and number of entries."""
    return hashlib.sha256(json.dumps(items, separators=(",", ":")).encode()).hexdigest()


def link(row, rec, cfg):
    """Keep the original 96-base provisional reference-head sequence and raw span."""
    assert (
        row["split"] == rec.split.value
        and row["orientation"] == rec.orientation == "forward"
    )
    assert row["manifest_version"] == "reference-head-sequence-v1"
    for field, key in [
        ("source_manifest_sha256", "length_manifest_sha256"),
        ("reference_sha256", "reference_sha256"),
        ("label_source", "sequence_label_source"),
        ("boundary_source", "boundary_source"),
    ]:
        assert row[field] == cfg[key]
    a, b = int(row["chunk_start_sample"]), int(row["chunk_end_sample"])
    target = row["sequence_target"]
    assert int(row["raw_signal_length"]) == rec.raw_signal_length
    assert Path(row["pod5_path"]).resolve() == rec.pod5_path.resolve()
    assert 0 <= a < b <= rec.chunk_start_sample and set(target) <= set("ACGT")
    assert (
        int(row["reference_end_base"]) - int(row["reference_start_base"])
        == len(target)
        == 96
    )
    return SequenceRecord(
        rec.read_id,
        rec.pod5_path,
        rec.split,
        rec.raw_signal_length,
        a,
        b,
        target,
        row["source_manifest_sha256"],
        row["reference_sha256"],
    )


def selection():
    """Check both split maps and training median before deterministic sampling."""
    prov, s0, clamp = fixed_config(ARCHIVE)
    _, _, pod, _ = source_dirs()
    cfg = prov["joint_config"]
    assert CFG["source"] in prov["run"] and s0 == CFG["s0"] and clamp == [4.0, 60.0]
    for key in ("length_manifest", "sequence_manifest"):
        assert digest(prov["files"][key]) == prov["sha256"][key] == cfg[key + "_sha256"]
    path = Path(prov["files"]["length_manifest"])
    splitmap = {}
    pools = {(s, n): [] for s in ("train", "validation") for n in CFG["nt"]}
    for i, row in enumerate(load_rows(path), 2):
        uid = row["read_id"]
        assert uid not in splitmap and row["orientation"] == "forward"
        assert (
            row["label_source"] == prov["labels"]
            and row["manifest_version"] == prov["manifest_schema"]
        )
        splitmap[uid] = row["split"]
        if row["split"] != "test":
            pools[row["split"], int(row["nominal_length_nt"])].append(
                (rank(CFG["selection"], uid), i, row)
            )
    speeds = [
        float(row["s_local"])
        for (s, _), items in pools.items()
        if s == "train"
        for _, _, row in items
    ]
    assert len(speeds) == 55990 and abs(np.median(speeds) - s0) <= np.spacing(s0)
    samples = {}
    for (s, n), items in pools.items():
        count = CFG["n_" + s]
        assert len(items) >= count
        for _, line, row in sorted(items)[:count]:
            rec = _parse_manifest_row(row, line, path)
            assert rec.nominal_length_nt == rec.true_length_nt == n
            assert rec.pod5_path.resolve(strict=True).parent == pod
            assert (
                rec.head_boundary_sample == rec.chunk_start_sample
                and rec.chunk_end_sample == rec.raw_signal_length
            )
            assert (
                rec.input_length_samples == CFG["width"]
                and 0 < rec.chunk_length_samples <= CFG["width"]
            )
            assert rec.s_local and 4 <= rec.s_local <= 60
            samples[rec.read_id] = rec
    sequences = {}
    seen = set()
    for row in load_rows(prov["files"]["sequence_manifest"]):
        uid = row["read_id"]
        assert uid not in seen and splitmap[uid] == row["split"]
        assert row["source_manifest_sha256"] == cfg["length_manifest_sha256"]
        seen.add(uid)
        if uid in samples:
            sequences[uid] = link(row, samples[uid], cfg)
    assert len(samples) == 2492 and len(splitmap) == 69985
    assert len(seen) == 69701
    return samples, sequences, prov


def data(out, create=False):
    """Use one standardized whole-read fetch per selected ID for both tasks."""
    folder = check_output(out)
    records, seqs, prov = selection()
    selected = [
        dict(
            read_id=r.read_id,
            split=r.split.value,
            nominal_length_nt=r.nominal_length_nt,
            label_source=r.label_source,
            status=r.label_status.value,
            source_file=r.pod5_path.name,
            start_sample=r.chunk_start_sample,
            end_sample=r.chunk_end_sample,
            s_local=r.s_local,
            has_sequence=r.read_id in seqs,
        )
        for r in records.values()
    ]
    key = signature(selected)
    if create:
        assert not folder.exists()
        folder.mkdir()
        write(folder / "selection.tsv", selected)
        with (folder / "lock.json").open("x") as f:
            json.dump(
                dict(
                    created=now(),
                    selection=key,
                    table=digest(folder / "selection.tsv"),
                    archive=digest(ARCHIVE / "provenance.json"),
                    design=digest(HERE / "design.json"),
                    plan=digest(PLAN),
                    script=digest(__file__),
                    source=prov["sha256"],
                ),
                f,
                indent=2,
            )
    info = read(folder / "lock.json")
    assert info["selection"] == key and info["table"] == digest(
        folder / "selection.tsv"
    )
    assert info["design"] == digest(HERE / "design.json") and info["plan"] == digest(
        PLAN
    )
    assert info["source"] == prov["sha256"] and info["script"] == digest(__file__)
    assert info["archive"] == digest(ARCHIVE / "provenance.json")
    signals = {}
    with reader_for(prov) as reader:
        for r in sorted(records.values(), key=lambda x: str(x.pod5_path)):
            signals[r.read_id] = reader(r.pod5_path, r.read_id)

    def cached(path, uid):
        """Return previously calibrated read with matching path only."""
        assert records[uid].pod5_path == path
        return signals[uid]

    datasets = []
    for split in [ManifestSplit.TRAIN, ManifestSplit.VALIDATION]:
        ds = PolyTrainingDataset(list(records.values()), cached, split=split)
        examples = [ds[i] for i in range(len(ds))]
        seq = SequenceDataset(list(seqs.values()), cached, split=split)
        heads = [seq[i] for i in range(len(seq))]
        assert all(torch.isfinite(x.signal).all() for x in examples + heads)
        if split == ManifestSplit.VALIDATION:
            heads = sorted(
                heads, key=lambda e: rank(CFG["selection"], e.record.read_id)
            )[: CFG["seq_validation"]]
        datasets.extend((examples, heads))
    assert len(datasets[0]) == 1792 and len(datasets[1]) >= 224
    assert len(datasets[2]) == 700 and len(datasets[3]) == 100
    print(now(), "pools", list(map(len, datasets)), flush=True)
    return datasets

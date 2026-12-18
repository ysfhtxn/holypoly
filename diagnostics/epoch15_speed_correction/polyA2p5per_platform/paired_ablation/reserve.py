"""Lock previously unused polyA2p5per file 13 without evaluating any model."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import pandas as pd
from collect import (
    ARCHIVE,
    HOME,
    QC,
    RULES,
    SETTINGS,
    check_output,
    now,
    select,
    source_dirs,
    write,
)
from holdout import Pool, complete, validate_inputs
from locked import digest, load_rows, read
from paired_data import CFG, HERE

from holypoly.datasets.build_strict_poly_dataset import _load_rules
from holypoly.datasets.platform_quality import PlatformQualityConfig
from holypoly.datasets.prepare import load_heads


def main():
    """Apply locked bounded selection, blinded measurements and lineage checks."""
    start = now()
    src, root = [check_output(Path(x)) for x in sys.argv[1:3]]
    out = check_output(root / "reserve")
    assert not out.exists()
    assert read(root / "lock.json")["design"] == digest(HERE / "design.json")
    old = validate_inputs()
    parent = read(src / "holdout.json")
    assert parent["evidence"] == digest(src / "evidence.tsv")
    assert parent["config"]["files"] == [7, 9, 11]
    _, base, pod, prov = source_dirs()
    assert prov["sha256"]["checkpoint"] == read(src / "02.json")["checkpoint"]
    ref = base / "fixed_len_ref.fa"
    files = base / "source_bams.txt"
    assert digest(files) == old["hashes"][files.name]
    assert digest(ref) == prov["joint_config"]["reference_sha256"]
    index = CFG["challenge_file"]
    bam = Path(files.read_text().splitlines()[index]).resolve(strict=True)
    assert "polya2p5per" in str(bam).lower() and bam.name.endswith(f"_{index}.bam")
    forbidden = set()
    names = set()
    for key in ["length_manifest", "sequence_manifest"]:
        path = Path(prov["files"][key])
        assert digest(path) == prov["sha256"][key]
        for r in load_rows(path):
            forbidden.add(r["read_id"])
            names.add(Path(r["pod5_path"]).name)
    previous = HOME.parent / "outputs/05_transfer_qc/A_audit.tsv"
    assert digest(previous) == old["hashes"][previous.name]
    for path in [previous, HOME / "outputs/evidence.tsv", src / "evidence.tsv"]:
        for r in load_rows(path):
            forbidden.add(r["read_id"])
            names.add(r.get("pod5_file", r.get("pod5_file_id")))
    assert bam.with_suffix(".pod5").name not in names
    assert SETTINGS["prefix"] == 60000 and SETTINGS["per_group"] == 100
    assert SETTINGS["seed"] == CFG["selection"] and SETTINGS["lengths"] == CFG["nt"]
    records = []
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as pool:
        rows, tasks, rejected, labels, info = select(
            index,
            bam,
            pod,
            forbidden,
            load_heads(ref),
            Pool(pool),
            _load_rules(RULES),
            PlatformQualityConfig(**read(QC)),
        )
        assert not forbidden.intersection(rows)
        assert info["acquisition"] == parent["files"]["7"]["acquisition"]
        for uid, (r, _) in rows.items():
            records.append(complete(r, tasks[uid].result(), parent["threshold"]))
    assert len(records) == len(labels) == len(set(rows)) == 700
    assert all("nominal_length_nt" not in r for r in records)
    assert [r["read_id"] for r in records] == [r["read_id"] for r in labels]
    evidence = pd.DataFrame(records)
    evidence["status"] = evidence.timing.map(lambda t: "ok" if t == "ok" else "failure")
    evidence["failure_reason"] = evidence.timing.where(evidence.timing.ne("ok"), "")
    out.mkdir()
    meta = dict(
        start=start,
        command=sys.argv,
        script=digest(__file__),
        selection=SETTINGS,
        source=digest(src / "holdout.json"),
        archive=digest(ARCHIVE / "provenance.json"),
        design=digest(HERE / "design.json"),
        blocked=len(forbidden),
        overlap=0,
        threshold=parent["threshold"],
        files={str(index): info},
    )
    for key, tab in [
        ("evidence", evidence),
        ("labels", labels),
        ("excluded", rejected),
    ]:
        path = out / (key + ".tsv")
        write(path, tab)
        meta[key] = digest(path)
    meta.update(end=now(), timing=evidence.timing.value_counts().to_dict())
    with (out / "holdout.json").open("x") as f:
        json.dump(meta, f, indent=2)
    print(
        "locked",
        index,
        len(records),
        meta["timing"],
        len(forbidden),
        "excluded ids",
        flush=True,
    )


if __name__ == "__main__":
    main()

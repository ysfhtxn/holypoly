"""Relocate a head-free QC bundle and its local speed table into a new work folder."""

import argparse
import csv
import json
import shutil
from pathlib import Path

import yaml

from holypoly.datasets.prepare_sequence import sha256
from holypoly.training.dataset_bundle import resolve_dataset_bundle


def relocate(
    data: Path, work: Path, model: Path, dataset: Path, speed: Path, out: Path
) -> None:
    """Verify original checksums and change only paths and their dependent hashes."""
    data, work, model = (p.resolve(strict=True) for p in (data, work, model))
    dataset, speed, out = ((work / p).resolve() for p in (dataset, speed, out))
    if (
        not data.is_dir()
        or work.is_relative_to(data)
        or data.is_relative_to(work)
        or work.is_relative_to(Path(__file__).resolve().parents[3])
        or any(not p.is_relative_to(work) for p in (dataset, speed, out))
        or any(out.is_relative_to(p) for p in (dataset, speed, model))
    ):
        raise ValueError("Use separate raw data and external work directories")
    for name in ("config.toml", "weights_1.tar"):
        if not (model / name).is_file():
            raise FileNotFoundError(model / name)
    raw = Path("head_free_qc_raw_dataset.json")
    final = Path("head_free_qc/head_free_qc_dataset.json")
    summaries = {p: json.loads((dataset / p).read_text()) for p in (raw, final)}
    timing = json.loads((speed / "summary.json").read_text())
    table = speed / "timing_reference.tsv"
    files = {
        "length_manifest": Path("head_free_qc/length/manifest.tsv"),
        "sequence_manifest": Path("head_free_qc/sequence/sequence_manifest.tsv"),
    }
    hashes = {key: sha256(dataset / rel) for key, rel in files.items()}
    for summary in summaries.values():
        if summary["status"] != "complete" or any(
            summary["artifacts"][key]["sha256"] != digest
            for key, digest in hashes.items()
        ):
            raise ValueError("Incomplete dataset or source manifest checksum mismatch")
    old = hashes["length_manifest"]
    if timing["source_manifest_sha256"] != old or timing[
        "timing_table_sha256"
    ] != sha256(table):
        raise ValueError("Source timing table mismatch")

    out.mkdir(parents=True, exist_ok=False)
    mapped: dict[Path, Path] = {}
    length = out / files["length_manifest"]
    for key, rel in files.items():
        target = out / rel
        target.parent.mkdir(parents=True)
        with (
            (dataset / rel).open(newline="") as src,
            target.open("x", newline="") as dst,
        ):
            rows = csv.DictReader(src, delimiter="\t")
            writer = csv.DictWriter(
                dst,
                fieldnames=rows.fieldnames or [],
                delimiter="\t",
                lineterminator="\n",
            )
            writer.writeheader()
            for row in rows:
                path = Path(row["pod5_path"])
                if path not in mapped:
                    if path.parent.parent.name != "pod5":
                        raise ValueError(f"Unexpected POD5 layout: {path}")
                    new = (data / "pod5" / path.parent.name / path.name).resolve()
                    if (
                        not new.is_relative_to(data)
                        or not new.is_file()
                        or new in mapped.values()
                    ):
                        raise ValueError(f"Missing, unsafe or ambiguous POD5: {new}")
                    mapped[path] = new
                row["pod5_path"] = str(mapped[path])
                if key == "sequence_manifest":
                    if row["source_manifest_sha256"] != old:
                        raise ValueError("Unpaired sequence row")
                    row["source_manifest_sha256"] = hashes["length_manifest"]
                writer.writerow(row)
        hashes[key] = sha256(target)
    summaries[raw]["training_dataset_dir"] = str(out / "head_free_qc")
    for summary_path, summary in summaries.items():
        for key, rel in files.items():
            summary["artifacts"][key].update(path=str(out / rel), sha256=hashes[key])
        (out / summary_path).write_text(json.dumps(summary, indent=2))
    dest = out / "speed" / table.name
    dest.parent.mkdir()
    shutil.copyfile(table, dest)
    timing.update(
        source_manifest=str(length), source_manifest_sha256=hashes["length_manifest"]
    )
    (dest.parent / "summary.json").write_text(json.dumps(timing, indent=2))
    config = {
        "paths": {"data_root": str(data), "work_root": str(work)},
        "training": {"bonito_model": str(model)},
        "joint_training": {
            "s_local_manifests": {
                str(length.relative_to(work)): str(dest.relative_to(work))
            }
        },
    }
    resolve_dataset_bundle(out, work_root=work, data_root=data)
    (out / "bfs.yaml").write_text(yaml.safe_dump(config))
    print(f"Verified bundle with {len(mapped)} POD5 paths: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("data", "work", "model", "dataset", "speed", "out"):
        parser.add_argument("--" + option, type=Path, required=True)
    relocate(**vars(parser.parse_args()))

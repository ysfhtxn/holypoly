"""Rebuild the audited C streams after a change of filesystem mount points."""

import csv
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

from cohort import check, read_json, relocated, sha

from holypoly.training.v5b_sampling import fingerprint


def input_paths(args, parent, meta, work, data, raw):
    """Bind all input files on this host, preserving their archived relative paths."""
    dataset = (work / args.dataset_dir).resolve(strict=True)
    length = Path(meta["files"]["length_manifest"])
    previous = Path(parent["result_dir"]).parents[2]
    files = dict(
        length_manifest=length,
        sequence_manifest=relocated(meta["files"]["sequence_manifest"], previous, work),
        parent=length.parent / "summary.json",
        quality=dataset / "quality.tsv",
        read_audit=dataset / "read_audit.tsv",
        v5_a_dataset=dataset / "v5_a_dataset.json",
        model_config=Path(meta["files"]["model_config"]),
        bonito_weights=Path(meta["files"]["bonito_weights"]),
    )
    for path in files.values():
        check(
            path.resolve(strict=True) == path
            and path.is_file()
            and path.is_relative_to(work)
            and not any(path.is_relative_to(root) for root in (raw, data)),
            f"unsafe or missing portable input {path}",
        )
    return files


def sequence_rows(path, cache, previous, raw, mapper, records, digest, data):
    """Validate relocated references against the original length-manifest hash."""
    from holypoly.training.sequence_data import load_sequence_manifest

    def parse(source):
        """Use the production reader for split, sequence and coordinate checks."""
        return load_sequence_manifest(
            source,
            records,
            source_manifest_sha256=digest,
            data_root=data,
            pod5_root=raw,
        )

    if previous == raw:
        return parse(path)
    with (
        path.open(newline="") as stream,
        NamedTemporaryFile(mode="w", newline="", suffix=".tsv", dir=cache) as transient,
    ):
        rows = csv.DictReader(stream, delimiter="\t")
        check(rows.fieldnames and "pod5_path" in rows.fieldnames, "missing POD5 column")
        writer = csv.DictWriter(transient, fieldnames=rows.fieldnames, delimiter="\t")
        writer.writeheader()
        for row in rows:
            row["pod5_path"] = str(mapper(Path(row["pod5_path"])))
            writer.writerow(row)
        transient.flush()
        return parse(Path(transient.name))


def replay_inputs(parent, files, data, raw, cache):
    """Verify the original artifact hashes and both recorded epoch orders."""
    from diagnostics.v5b_d1.train import Replay
    from holypoly.training.data import load_training_manifest
    from holypoly.training.v5b_inputs import Inputs, join_audit

    cfg = parent["joint_config"]
    paired = cfg["v5b"]
    digests = paired["inputs"]
    for name, path in files.items():
        check(sha(path) == digests[name], f"changed {name}: {path}")
    info = read_json(files["v5_a_dataset"])
    timing = read_json(files["parent"])
    check(
        info["status"] == "complete"
        and info["workflow"] == "head-poly-v5-a"
        and cfg["s_local_source"] == "manifest_s_local"
        and cfg["unfreeze_last_layers"] == 1
        and not cfg["use_exit_bias"]
        and cfg["length_head_type"] == "gated_rate_integral",
        "unexpected C inputs",
    )
    for key in ("length_manifest", "sequence_manifest", "model_config"):
        check(cfg[key + "_sha256"] == digests[key], f"inconsistent {key}")
    inputs = Inputs(
        dataset=files["quality"].parent,
        length=files["length_manifest"],
        sequence=files["sequence_manifest"],
        model=files["model_config"].parent,
        weights=files["bonito_weights"],
        hashes=digests,
        excluded=timing["excluded_missing_s_local"],
        total=info["counts"]["all"]["reads"],
        split_counts=timing["length_split_counts"],
        pod5_root=raw,
    )
    previous = Path(parent["pod5_root"])

    @lru_cache(maxsize=64)
    def mapper(original):
        """Permit only files under the explicitly remapped POD5 root."""
        return relocated(original, previous, raw)

    records = tuple(
        replace(row, pod5_path=mapper(row.pod5_path))
        for row in load_training_manifest(inputs.length)
    )
    sequences = sequence_rows(
        inputs.sequence,
        cache,
        previous,
        raw,
        mapper,
        records,
        digests["length_manifest"],
        data,
    )
    study = Replay(
        inputs,
        ("C",),
        cfg["random_seed"],
        5,
        cfg["length_batch_size"],
        paired["variable_weight"],
        0,
    )
    study.records = records
    study.sequences = sequences
    study.members, excluded = join_audit(inputs, records)
    check(excluded == paired["excluded_timing"], "unexpected timing exclusions")
    study.raw_samples = {r.read_id: r.raw_signal_length for r in records}
    study.draws = dict(paired["draws_per_epoch"])
    for key, source in (("length", records), ("sequence", sequences)):
        valid = [r.read_id for r in source if r.split == "validation"]
        check(
            fingerprint(valid) == paired["validation_sha256"][key],
            f"unexpected {key} validation IDs",
        )
        study.training[key] = [
            study.members[r.read_id] for r in source if r.split == "train"
        ]
    for epoch, order in zip(
        paired["schedule_epochs"], paired["order_sha256"], strict=True
    ):
        audit = study._generate("C", epoch)
        check(
            {key: row["index_sha256"] for key, row in audit.items()} == order,
            f"epoch {epoch} training schedule differs",
        )
    return study

"""Independent, bounded replication of the locked 2p5per evidence rules."""

import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

import collect
import numpy as np
import pandas as pd
import pod5
import pysam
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
from levels_p0 import assess
from locked import digest, load_rows, read
from measure import CFG, RULE, continuity
from morphology import Evidence, gap_spans

from holypoly.datasets.build_strict_poly_dataset import _load_rules
from holypoly.datasets.platform_quality import PlatformQualityConfig, assess_platform
from holypoly.datasets.prepare import load_heads

HERE = Path(__file__).resolve().parent
LOCK = read(HERE / "lock.json")
P0 = HOME / "p0_studies"
BAND = read(P0 / "tables/levels.json")["bands"]


def validate_inputs():
    """Reject any change to prior selection, rule code or calibration."""
    prior = check_output(HOME / "outputs")
    run = read(P0 / "outputs/run.json")
    old = read(prior / "collection.json")
    level_info = read(P0 / "tables/levels.json")
    assert digest(P0 / "tables/levels.json") == LOCK["levels_sha256"]
    assert digest(prior / "integrals.json") == LOCK["timing_sha256"]
    assert digest(P0 / "levels_p0.py") == level_info["script"]
    assert digest(P0 / "outputs/run.json") == level_info["inputs"]
    assert digest(prior / "collection.json") == run["hashes"]["collection.json"]
    assert digest(prior / "evidence.tsv") == old["evidence"]
    for name in ("design.json", "morphology.py", "measure.py"):
        assert digest(P0 / name) == run["hashes"][name]
    for path in (
        RULES,
        QC,
        HOME / "settings.json",
        HOME / "scripts/collect.py",
        Path("src/holypoly/datasets/platform_quality.py"),
        Path("src/holypoly/datasets/strict_poly_candidates.py"),
        ARCHIVE / "provenance.json",
    ):
        assert digest(path) == old["hashes"][path.name]
    return old


def blind(signal, fs, start, end, positions, detector, quality):
    """Measure signal before looking up ordinary timing, labels or model scores."""
    out = assess_platform(signal, fs, start, end, detector=detector, quality=quality)
    seeds = [
        [max(start, a), min(end, b)]
        for a, b in out["intervals"] + out["crossings"]
        if min(end, b) > max(start, a)
    ]
    scale = max(
        np.ptp(np.quantile(signal, [0.25, 0.75])) / 1.349, RULE["normalization_floor"]
    )
    evidence = Evidence(signal, start, end, fs, scale, CFG, RULE)
    variants = continuity(evidence, seeds, None)
    row = SimpleNamespace(start=start, end=end, fs=fs)
    out.update(n_seed=variants["n_seed"], rescued=variants["researched"])
    for group in ["original", "veto"]:
        spans = variants[group + "_spans"]
        out[group + "_spans"] = spans
        scores = assess(signal, row, json.loads(spans), BAND)
        out[group + "_duration"] = bool(scores["duration"])
        for key in ["pa", "relative"]:
            value = scores[key]
            out[group + "_" + key] = value <= LOCK["band_width"]
            out[group + "_" + key + "_distance"] = value
    for key in ["intervals", "crossings"]:
        out[key] = json.dumps(out[key])
    if out["support_count"] == 1:
        anchors = np.unique(positions[:-1])
        anchors = anchors[(anchors >= out["left"]) & (anchors < out["right"])]
        out["anchors"] = len(anchors)
        out["anchored_samples"] = (
            int(anchors[-1] - anchors[0]) if len(anchors) > 1 else 0
        )
        # Apply the absolute minimum here. The second threshold uses s_local later.
        out["stable"] = out.get("stable", False)
        out["gap_candidates"] = gap_spans(signal, anchors, scale, fs, 1.0, CFG, RULE)[
            "main"
        ]
    return out


class Pool:
    """Use the original sampler with a signal-only measurement worker."""

    def __init__(self, jobs):
        """Share the bounded process queue."""
        self.jobs = jobs

    def submit(self, func, *args):
        """Keep the verified selection contract for worker arguments."""
        assert func is collect.measure
        return self.jobs.submit(blind, *args)


def complete(row, fields, threshold):
    """Apply timing-dependent markers without altering the recovery scores."""
    gaps = fields.pop("gap_candidates", [])
    row.update(fields)
    if fields["support_count"] == 1 and row["timing"] == "ok":
        s = row["s_local"]
        dur = fields["right"] - fields["left"]
        qualifying = [(a, b) for a, b in gaps if b - a >= CFG["risk"]["main"][1] * s]
        row.update(
            is_long=dur / s >= threshold,
            gap_count=len(qualifying),
            gap_fraction=sum(b - a for a, b in qualifying) / dur,
            anchor_fraction=fields["anchored_samples"] / dur,
            gap_spans=json.dumps(qualifying),
        )
    return row


def main():
    """Check disjoint files and IDs, then create new external evidence tables."""
    started = now()
    old = validate_inputs()
    dest = check_output(Path(sys.argv[1]))
    assert not dest.exists()
    _, base, pod, prov = source_dirs()
    bams = base / "source_bams.txt"
    ref = base / "fixed_len_ref.fa"
    assert digest(ref) == prov["joint_config"]["reference_sha256"]
    heads = load_heads(ref)
    previous = HOME.parent / "outputs/05_transfer_qc/A_audit.tsv"
    assert digest(previous) == old["hashes"][previous.name]
    assert digest(bams) == old["hashes"][bams.name]
    blocked = set()
    excluded = set()
    for name in ("length_manifest", "sequence_manifest"):
        path = Path(prov["files"][name])
        assert digest(path) == prov["sha256"][name]
        for row in load_rows(path):
            blocked.add(row["read_id"])
            excluded.add(Path(row["pod5_path"]).name)
    for path in (HOME / "outputs/evidence.tsv", previous):
        for row in load_rows(path):
            blocked.add(row["read_id"])
            excluded.add(row.get("pod5_file", row.get("pod5_file_id")))
    threshold = read(HOME / "outputs/integrals.json")["threshold"]
    meta = dict(
        start=started,
        command=sys.argv,
        config=LOCK,
        band=BAND,
        threshold=threshold,
        blocked_ids=len(blocked),
        excluded_files=sorted(excluded - {None, ""}),
        version=dict(
            python=sys.version,
            pandas=pd.__version__,
            numpy=np.__version__,
            pod5=pod5.__version__,
            pysam=pysam.__version__,
        ),
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        bonito=subprocess.check_output(
            ["git", "-C", "src/bonito", "rev-parse", "HEAD"], text=True
        ).strip(),
        hashes={
            p.name: digest(p)
            for p in [
                Path(__file__),
                HERE / "lock.json",
                HERE / "PROTOCOL.md",
                ARCHIVE / "provenance.json",
                HOME / "outputs/collection.json",
                P0 / "outputs/run.json",
            ]
        },
        files={},
    )
    records, labels, excluded_rows = [], [], []
    with ProcessPoolExecutor(
        max_workers=SETTINGS["workers"], mp_context=get_context("spawn")
    ) as jobs:
        for index in LOCK["files"]:
            bam = Path(bams.read_text().splitlines()[index]).resolve(strict=True)
            assert "polya2p5per" in str(bam).lower() and bam.name.endswith(
                f"_{index}.bam"
            )
            assert bam.with_suffix(".pod5").name not in excluded
            rows, tasks, reject, targets, info = select(
                index,
                bam,
                pod,
                blocked,
                heads,
                Pool(jobs),
                _load_rules(RULES),
                PlatformQualityConfig(**read(QC)),
            )
            assert not blocked.intersection(rows)
            assert info["acquisition"] == old["files"]["6"]["acquisition"]
            blocked.update(rows)
            meta["files"][index] = info
            labels.extend(targets)
            excluded_rows.extend(reject)
            for uid, (item, _) in rows.items():
                records.append(complete(item, tasks[uid].result(), threshold))
            print(now(), index, len(records), flush=True)
    assert len(records) == len({r["read_id"] for r in records}) == len(labels) == 2100
    assert all("nominal_length_nt" not in r for r in records)
    dest.mkdir()
    for key, values in [
        ("evidence", records),
        ("labels", labels),
        ("excluded", excluded_rows),
    ]:
        write(dest / (key + ".tsv"), values)
        meta[key] = digest(dest / (key + ".tsv"))
    meta["end"] = now()
    with (dest / "holdout.json").open("x") as stream:
        json.dump(meta, stream, indent=2)
    print("step 1 collection complete", now())


if __name__ == "__main__":
    main()

"""Bounded, forward-only sampling and blind signal review for polyA2p5per."""

import hashlib
import heapq
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from itertools import islice
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import pod5
import pysam
from locked import digest, fixed_config, load_rows, read

from holypoly.datasets import prepare as prep
from holypoly.datasets.build_strict_poly_dataset import _fingerprint, _load_rules
from holypoly.datasets.platform_quality import PlatformQualityConfig, assess_platform
from holypoly.datasets.signal_metadata import signal_lengths_agree
from holypoly.datasets.strict_poly_candidates import (
    detect_strict_poly_platforms,
    estimate_external_speed,
)
from holypoly.inference.timing_reference import timing_reference_from_record

HOME = Path(__file__).resolve().parents[1]
ARCHIVE = HOME.parent / "outputs/01_validation"
RULES = Path("configs/head_free_platform_qc_v1.json")
QC = Path("configs/platform_quality_v1.json")
SETTINGS = read(HOME / "settings.json")


def now():
    """Record UTC execution times."""
    return datetime.now(UTC).isoformat()


def write(path, rows):
    """Create TSV without overwriting previous diagnostics."""
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False, mode="x", na_rep="NA")


def source_dirs():
    """Derive the exact corpus from the verified training archive."""
    prov, _, _ = fixed_config(ARCHIVE)
    assert "polyA2p5per" in prov["run"]
    work = Path(os.environ["HOLYPOLY_WORK_ROOT"]).resolve(strict=True)
    run = Path(prov["files"]["length_manifest"]).parent.name.removesuffix(
        "-s-local-valid"
    )
    base = work / "inputs" / run
    assert "polya2p5per" in str(base).lower()
    pod = (base / "pod5").resolve(strict=True)
    assert "polyA2p5per" in pod.parts
    return work, base, pod, prov


def check_output(out):
    """Keep individual IDs and all computation under the external work root."""
    work, base, pod, _ = source_dirs()
    path = out.resolve()
    assert (
        path.is_relative_to(work / "results/training_evaluation")
        and path != work / "results/training_evaluation"
    )
    assert not any(
        path.is_relative_to(p)
        for p in (
            pod,
            base,
            Path(os.environ["HOLYPOLY_DATA_ROOT"]).resolve(strict=True),
        )
    )
    return path


def rank(seed, uid):
    """Return a seeded, order-independent hash for reservoir selection."""
    return int.from_bytes(hashlib.sha256(f"{seed}/{uid}".encode()).digest(), "big")


def scan(bam, heads, blocked, config):
    """Bounded per-reference reservoirs with duplicate-primary checks."""
    pool = defaultdict(list)
    seen = set()
    duplicates = set()
    scanned = 0
    with pysam.AlignmentFile(bam, "rb", check_sq=False) as stream:
        assert set(stream.references) == set(heads)
        for r in islice(stream, config["prefix"]):
            scanned += 1
            if r.is_secondary or r.is_supplementary:
                continue
            uid = r.query_name
            if uid in seen:
                duplicates.add(uid)
                continue
            seen.add(uid)
            if (
                uid in blocked
                or r.is_unmapped
                or r.is_reverse
                or not prep._is_read_uuid(uid)
            ):
                continue
            queue = pool[r.reference_name]
            item = (-rank(config["seed"], uid), uid, r)
            if len(queue) < config["per_group"] * 10:
                heapq.heappush(queue, item)
            elif item[0] > queue[0][0]:
                heapq.heapreplace(queue, item)
        bytes_read = stream.tell() >> 16
    assert scanned == config["prefix"] and bytes_read < bam.stat().st_size
    order = sorted(
        (x for q in pool.values() for x in q if x[1] not in duplicates), reverse=True
    )
    return order, dict(
        prefix=scanned,
        bytes=bytes_read,
        duplicate=len(duplicates),
        excluded_overlap=len(seen.intersection(blocked)),
    )


def measure(signal, fs, start, end, positions, detector, quality):
    """Call the blind grader before computing independent legacy timing evidence."""
    result = assess_platform(signal, fs, start, end, detector=detector, quality=quality)
    for field in ("intervals", "crossings"):
        result[field] = json.dumps(result[field])
    if result["support_count"] == 1:
        all_regions = detect_strict_poly_platforms(signal, fs, "forward", detector)[
            "regions"
        ]
        old = estimate_external_speed(positions, all_regions, fs, detector)
        result["legacy_speed"] = old.get("samples_per_nt")
        left, right = result["left"], result["right"]
        pauses = np.diff(positions)
        overlapped = np.maximum(
            0, np.minimum(positions[1:], right) - np.maximum(positions[:-1], left)
        )
        result["largest_move_gap_fraction"] = (
            float(np.max(overlapped) / (right - left)) if len(pauses) else None
        )
        result["uncovered_tail_fraction"] = max(
            0, right - max(left, int(positions[-1]))
        ) / (right - left)
        result["called_steps"] = int((overlapped > 0).sum())
    return result


def select(file_index, bam, pod, blocked, heads, jobs, detector, quality):
    """Keep balanced weak-label groups, including 0 nt, without platform screening."""
    before = _fingerprint(bam)
    candidates, stats = scan(bam, heads, blocked, SETTINGS)
    assert before == _fingerprint(bam)
    podfile = (pod / bam.with_suffix(".pod5").name).resolve(strict=True)
    assert podfile.parent == pod
    counters = Counter()
    accepted = []
    rejected = []
    labels = []
    with pod5.Reader(podfile) as reader:
        ids = [uid for _, uid, _ in candidates]
        counts = prep._pod5_sample_counts(reader, ids)
        for _, uid, r in candidates:
            n = prep.parse_nominal_length_nt(r.reference_name)
            if counters[n] >= SETTINGS["per_group"]:
                continue
            try:
                raw = counts.get(uid)
                if (
                    not isinstance(raw, int)
                    or not 0 < raw <= SETTINGS["max_signal_samples"]
                ):
                    raise ValueError("missing_or_invalid_raw_count")
                if r.get_tag("fn") != podfile.name:
                    raise ValueError("wrong_source")
                moves = prep.MoveTable.from_record(r)
                if not signal_lengths_agree(raw, moves.samples, moves.stride):
                    raise ValueError("signal_length_disagreement")
                head = prep.head_boundary(r, heads[r.reference_name], 24, 0.10)
                left, end, _ = prep._head_poly_bounds(moves, head, raw, 12000, 12)
            except (ValueError, KeyError, IndexError) as exc:
                rejected.append(dict(file=file_index, read_id=uid, reason=str(exc)))
                continue
            counters[n] += 1
            timing, _ = timing_reference_from_record(r)
            accepted.append(
                (
                    dict(
                        file=file_index,
                        read_id=uid,
                        pod5_file=podfile.name,
                        start=left,
                        end=end,
                        raw_samples=end - left,
                        timing=timing["reference_status"],
                        s_local=timing["reference_samples_per_base"],
                        log_sd=timing["reference_log_rate_sd"],
                        mean_q=float(np.mean(r.query_qualities))
                        if r.query_qualities
                        else None,
                    ),
                    moves.positions,
                )
            )
            labels.append(
                dict(
                    read_id=uid,
                    nominal_length_nt=n,
                    label_source="construct_nominal_weak_supervision",
                )
            )
            if len(accepted) == len(SETTINGS["lengths"]) * SETTINGS["per_group"]:
                break
        assert (
            set(counters) == set(SETTINGS["lengths"])
            and min(counters.values()) == SETTINGS["per_group"]
        ), counters
        print(
            now(),
            file_index,
            "selected",
            dict(counters),
            "prefix bytes",
            stats["bytes"],
            flush=True,
        )
        meta = {row["read_id"]: (row, positions) for row, positions in accepted}
        futures = {}
        runs = set()
        for rec in reader.reads(selection=list(meta), missing_ok=False):
            uid = str(rec.read_id)
            row, positions = meta[uid]
            fs = float(rec.run_info.sample_rate)
            runs.add(rec.run_info.acquisition_id)
            assert rec.num_samples == row["end"] and uid not in futures
            row.update(fs=fs, second=rec.start_sample / fs)
            futures[uid] = jobs.submit(
                measure,
                rec.signal_pa,
                fs,
                row["start"],
                row["end"],
                positions,
                detector,
                quality,
            )
        assert set(futures) == set(meta) and len(runs) == 1
    stats.update(
        bam=str(bam),
        bam_fingerprint=before,
        pod_fingerprint=_fingerprint(podfile),
        acquisition=next(iter(runs)),
        rejections=len(rejected),
    )
    return meta, futures, rejected, labels, stats


def main():
    """Create blind evidence, timing and separate post-hoc weak labels."""
    out = check_output(Path(sys.argv[1]))
    work, base, pod, prov = source_dirs()
    assert not out.exists()
    source = base / "source_bams.txt"
    files = source.read_text().splitlines()
    ref = base / "fixed_len_ref.fa"
    assert digest(ref) == prov["joint_config"]["reference_sha256"]
    heads = prep.load_heads(ref)
    blocked = set()
    train_files = set()
    for name in ("length_manifest", "sequence_manifest"):
        path = Path(prov["files"][name])
        assert path.is_relative_to(work) and digest(path) == prov["sha256"][name]
        for row in load_rows(path):
            blocked.add(row["read_id"])
            train_files.add(
                row["pod5_file_id"]
                if name == "length_manifest"
                else Path(row["pod5_path"]).name
            )
    previous = HOME.parent / "outputs/05_transfer_qc/A_audit.tsv"
    blocked.update(row["read_id"] for row in load_rows(previous))
    detector = _load_rules(RULES)
    quality = PlatformQualityConfig(**read(QC))
    inputs = [
        HOME / "settings.json",
        HOME / "PROTOCOL.md",
        Path(__file__),
        RULES,
        QC,
        Path("src/holypoly/datasets/platform_quality.py"),
        Path("src/holypoly/datasets/strict_poly_candidates.py"),
        ARCHIVE / "provenance.json",
        previous,
        source,
    ]
    meta = dict(
        start=now(),
        command=sys.argv,
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        bonito=subprocess.check_output(
            ["git", "-C", "src/bonito", "rev-parse", "HEAD"], text=True
        ).strip(),
        versions=dict(
            python=sys.version,
            numpy=np.__version__,
            pod5=pod5.__version__,
            pysam=pysam.__version__,
        ),
        settings=SETTINGS,
        hashes={p.name: digest(p) for p in inputs},
        excluded_ids=len(blocked),
        files={},
    )
    out.mkdir()
    rows = []
    labels = []
    rejected = []
    with ProcessPoolExecutor(
        max_workers=SETTINGS["workers"], mp_context=get_context("spawn")
    ) as jobs:
        for i in SETTINGS["files"]:
            bam = Path(files[i]).resolve(strict=True)
            assert (
                "polya2p5per" in str(bam).lower()
                and bam.with_suffix(".pod5").name not in train_files
            )
            selected, futures, reject, target, stats = select(
                i, bam, pod, blocked, heads, jobs, detector, quality
            )
            assert not blocked.intersection(selected)
            blocked.update(selected)
            meta["files"][i] = stats
            labels.extend(target)
            rejected.extend(reject)
            batch = []
            for uid, (row, _) in selected.items():
                try:
                    row.update(futures[uid].result())
                except (ValueError, KeyError, IndexError) as exc:
                    row.update(
                        grade="failure", reason=str(exc), accepted=False, stable=False
                    )
                batch.append(row)
            rows.extend(batch)
            print(now(), i, Counter(r["grade"] for r in batch), flush=True)
    assert len({f["acquisition"] for f in meta["files"].values()}) == 1
    assert len(set(r["read_id"] for r in rows)) == len(rows) == len(labels)
    for name, records in [
        ("evidence", rows),
        ("labels", labels),
        ("excluded", rejected),
    ]:
        write(out / (name + ".tsv"), records)
        meta[name] = digest(out / (name + ".tsv"))
    meta["end"] = now()
    with (out / "collection.json").open("x") as f:
        json.dump(meta, f, indent=2)
    print("completed", len(rows), now())


if __name__ == "__main__":
    main()

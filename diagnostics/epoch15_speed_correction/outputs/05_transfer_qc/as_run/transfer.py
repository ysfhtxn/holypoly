"""Matched raw-edge cohorts, independent timing centres and platform review."""

import argparse
import hashlib
import json
import os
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
from holypoly.datasets.build_strict_poly_dataset import (
    Pod5ReaderCache,
    _analyze_strict_signal,
    _load_rules,
    _load_signal,
    restrict_platforms_to_interval,
)
from holypoly.datasets.prepare_sequence import select_head_window
from holypoly.inference.timing_reference import timing_reference_from_record

SEED = 20261215
LIMIT = 300000
PER_GROUP = 120
LENGTHS = (0, 20, 40, 60, 80, 100, 150)


def key(uid):
    """Give each UUID a stable order independent of its reference and timing."""
    return hashlib.sha256(f"{SEED}/{uid}".encode()).digest()


def now():
    """Return a UTC timestamp."""
    return datetime.now(UTC).isoformat()


def locations(meta, alt):
    """Resolve the input directories from the original metadata."""
    cfg = read(meta / "metadata_pool/length/summary.json")["arguments"]
    base = Path(cfg["data_root"])
    inputs = read(alt / "summary.json")["inputs"]
    return {
        "A": (base / cfg["dorado_bam"], base / cfg["reference"], Path(cfg["pod5_dir"])),
        "B": tuple(map(Path, inputs[1:4])),
    }


def scan(bam, heads, blocked, old):
    """Bounded prefix. Retain the smallest hashes per construct plus all old tests."""
    import heapq

    queues = defaultdict(list)
    seen = set()
    duplicate = set()
    prior = {}
    with pysam.AlignmentFile(bam, "rb", check_sq=False) as stream:
        for i, r in enumerate(islice(stream, LIMIT), 1):
            if r.is_secondary or r.is_supplementary:
                continue
            uid = r.query_name
            if uid in seen:
                duplicate.add(uid)
                continue
            seen.add(uid)
            if uid in old:
                prior[uid] = r
            if (
                uid in blocked
                or r.is_unmapped
                or r.is_reverse
                or r.reference_name not in heads
                or not prep._is_read_uuid(uid)
            ):
                continue
            queue = queues[r.reference_name]
            item = (-int.from_bytes(key(uid), "big"), uid, r)
            if len(queue) < 1600:
                heapq.heappush(queue, item)
            elif item[0] > queue[0][0]:
                heapq.heapreplace(queue, item)
        byte_pos = stream.tell() >> 16
    assert i == LIMIT and set(prior) == set(old) and not duplicate.intersection(old)
    pool = sorted(
        [
            (h, uid, r)
            for q in queues.values()
            for h, uid, r in q
            if uid not in duplicate
        ],
        reverse=True,
    )
    print(
        "prefix", i, "bytes", byte_pos, "old", len(prior), "heap", len(pool), flush=True
    )
    return (
        pool,
        prior,
        dict(
            records=i,
            bytes=byte_pos,
            duplicate_primaries=len(duplicate),
            unique=len(seen),
            bam_size=bam.stat().st_size,
            mtime=bam.stat().st_mtime_ns,
        ),
    )


def timing(r):
    """Measure generic 96-base timing without construct-specific adjustments."""
    t, _ = timing_reference_from_record(r)
    return dict(
        s_local=t["reference_samples_per_base"],
        log_sd=t["reference_log_rate_sd"],
        timing=t["reference_status"],
        n_windows=t["window_valid_count"],
    )


def measure(values, fs, positions, n, start, end, rules):
    """Run production morphology and duration rules on raw 0-based [start,end)."""
    info = _analyze_strict_signal(
        values, fs, "forward", positions, n, start, end, rules
    )
    regions = restrict_platforms_to_interval(info["detection"], start, end)["regions"]
    supported = [x for x in regions if x["morphology_supported"]]
    decision = info["decision"]
    fields = dict(
        platform=decision["status"],
        duration_ratio=decision.get("duration_ratio"),
        external_speed=info["speed"]["samples_per_nt"],
        eligible=len(regions),
        supported=len(supported),
        fs=fs,
        boundaries=json.dumps(
            [[int(x["start"]), int(x["end"]), x["boundary_status"]] for x in supported]
        ),
    )
    if len(supported) == 1:
        x = supported[0]
        fields.update(
            left=x["start"],
            right=x["end"],
            boundary=x["boundary_status"],
            near_edge=x["near_raw_edge"],
        )
    return fields


def candidate(r, pod, heads):
    """Reuse v4 24-base head anchor and raw-edge metadata preparation."""
    name = r.reference_name
    n = prep.parse_nominal_length_nt(name)
    head = prep.head_boundary(r, heads[name], 24, 0.1)
    filename = str(r.get_tag("fn"))
    path = (pod / filename).resolve(strict=True)
    assert path.parent == pod.resolve() and Path(filename).name == filename
    return prep._MetadataCandidate(
        r, r.query_name, name, n, head, None, "", (0, 0, 0), (0, 0), filename, path
    )


def review(source, c, raw, bam, heads, cohort):
    """Prepare one v4 row in memory, keeping only diagnostic fields in output."""
    r = c.record
    row = prep._manifest_row(
        c, raw, bam, head_poly=True, model_input_samples=12000, min_candidate_samples=12
    )
    start, end = row["chunk_start_sample"], row["chunk_end_sample"]
    n = c.nominal_length_nt
    moves = prep.MoveTable.from_record(r)
    entry = dict(
        source=source,
        cohort=cohort,
        read_id=c.read_id,
        nominal_length_nt=n,
        pod5_file_id=c.pod5_filename,
        start=start,
        end=end,
        raw_samples=end - start,
        label_source=row["label_source"],
        mapq=r.mapping_quality,
        mean_q=float(np.mean(r.query_qualities)) if r.query_qualities else None,
        **timing(r),
    )
    try:
        if r.mapping_quality == 255:
            raise ValueError("unknown_mapq")
        window = select_head_window(r, heads[r.reference_name], move_table=moves)
        a, b = window["chunk_start_sample"], window["chunk_end_sample"]
        if not (0 <= a < b <= start and b - a <= 4096):
            raise ValueError("invalid_window_extent")
        entry["sequence"] = "ok"
    except (ValueError, KeyError, IndexError) as exc:
        entry["sequence"] = str(exc)
    return row, entry, moves


def collect(source, pool, prior, old, bam, pod, heads, cache, jobs, rules, blocked):
    """Use the same UUID sampling and QC for both sources. Preserve all old test IDs."""
    out = []
    rejects = []
    counters = Counter()
    for _, uid, r in pool[:700]:
        out.append(dict(source=source, cohort="calibration", read_id=uid, **timing(r)))
    todo = [(uid, r, "old") for uid, r in prior.items()]
    todo.extend((uid, r, "fresh") for _, uid, r in pool[700:])
    futures = []
    for uid, r, cohort in todo:
        n = prep.parse_nominal_length_nt(r.reference_name)
        if cohort == "fresh" and counters[n] >= PER_GROUP:
            continue
        try:
            c = candidate(r, pod, heads)
            count = prep._pod5_sample_counts(cache.get(c.pod5_path), [uid]).get(
                uid, "absent"
            )
            if not isinstance(count, int):
                raise ValueError(count)
            row, e, moves = review(source, c, count, bam, heads, cohort)
        except (ValueError, KeyError, IndexError, FileNotFoundError) as exc:
            if cohort == "old":
                raise
            rejects.append(
                dict(source=source, read_id=uid, nominal_length_nt=n, reason=str(exc))
            )
            continue
        if cohort == "old":
            for name in [
                "chunk_start_sample",
                "chunk_end_sample",
                "reference_name",
                "pod5_file_id",
                "nominal_length_nt",
                "label_source",
            ]:
                assert str(row[name]) == old[uid][name]
        else:
            counters[n] += 1
        out.append(e)
        if n == 0:
            e["platform"] = "weak_zero_metadata_only"
        else:
            try:
                values, fs, _ = _load_signal(
                    row, pod, 120000, reader_cache=cache, pod5_root=pod
                )
                futures.append(
                    (
                        e,
                        jobs.submit(
                            measure,
                            values,
                            fs,
                            moves.positions,
                            n,
                            e["start"],
                            e["end"],
                            rules,
                        ),
                    )
                )
            except (ValueError, OSError) as exc:
                e.update(platform="signal_failure", qc_failure=str(exc))
        if len(out) % 200 == 0:
            print(now(), source, len(out), "queued", flush=True)
    print("raw counts", source, counters, "rejections", len(rejects), flush=True)
    assert all(counters[n] == PER_GROUP for n in LENGTHS)
    for i, (e, future) in enumerate(futures):
        e.update(future.result())
        if i % 200 == 0:
            print(now(), source, i, "of", len(futures), "reviewed", flush=True)
    for e in out:
        if e["cohort"] == "calibration":
            continue
        e["seq_pass"] = e["nominal_length_nt"] == 0 or e["sequence"] == "ok"
        e["qc_pass"] = e["seq_pass"] and e["platform"] in (
            "weak_zero_metadata_only",
            "preferred_suspected_poly",
        )
    assert not blocked.intersection(x["read_id"] for x in out if x["cohort"] != "old")
    return out, rejects


def main():
    """Write ID-level reviews without storing raw signal, sequences or training inputs."""
    parser = argparse.ArgumentParser()
    for arg in ("out", "meta", "alt"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    out = args.out.resolve(strict=True)
    assert not out.is_relative_to(
        Path(os.environ["HOLYPOLY_DATA_ROOT"]).resolve(strict=True)
    )
    archive = out.parent / "01_validation"
    prov, _, _ = fixed_config(archive)
    rules_path = Path("configs/head_free_platform_qc_v1.json")
    assert (
        read(rules_path)
        == read(args.meta / "head_free_qc/head_free_qc_dataset.json")["candidate_rules"]
    )
    rules = _load_rules(rules_path)
    cfg = prov["joint_config"]
    blocked = set()
    for label in ("length_manifest", "sequence_manifest"):
        assert digest(cfg[label]) == cfg[label + "_sha256"]
        blocked.update(r["read_id"] for r in load_rows(cfg[label]))
    oldpath = args.alt / "manifest.tsv"
    assert (
        digest(oldpath) == read(out.parent / "03_other_run/timing.json")["source_sha"]
    )
    b = {r["read_id"]: r for r in load_rows(oldpath)}
    assert not blocked.intersection(b)
    blocked.update(b)
    evidence = dict(
        start=now(),
        seed=SEED,
        command=sys.argv,
        blocked=len(blocked),
        source_sha=digest(oldpath),
        rules_sha=digest(rules_path),
        script_sha=digest(__file__),
        protocol_sha=digest(out.parents[1] / "FOLLOWUP_PROTOCOL.md"),
        provenance_sha=digest(archive / "provenance.json"),
        reference_sha=cfg["reference_sha256"],
        schema=prov["manifest_schema"],
    )
    cache = Pod5ReaderCache(4)
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as jobs:
        for source, (bam, ref, pod) in locations(args.meta, args.alt).items():
            assert digest(ref) == cfg["reference_sha256"] and not out.is_relative_to(
                pod.resolve()
            )
            old = (
                {uid: r for uid, r in b.items() if r["split"] == "test"}
                if source == "B"
                else {}
            )
            heads = prep.load_heads(ref)
            pool, prior, stats = scan(bam, heads, blocked, old)
            rows, rejects = collect(
                source, pool, prior, old, bam, pod, heads, cache, jobs, rules, blocked
            )
            df = pd.DataFrame(rows)
            assert df.read_id.is_unique
            blocked.update(df.read_id)
            cal = df[df.cohort.eq("calibration") & df.timing.eq("ok")]
            stats.update(
                calibration_n=len(cal),
                median=float(cal.s_local.median()),
                qc=int(df.qc_pass.eq(True).sum()),
                bam=str(bam),
                pod=str(pod),
            )
            print(source, stats, flush=True)
            filename = out / f"{source}_audit.tsv"
            df.to_csv(filename, sep="\t", index=False, mode="x")
            pd.DataFrame(rejects).to_csv(
                out / f"{source}_excluded.tsv", sep="\t", index=False, mode="x"
            )
            evidence[source] = dict(stats, sha=digest(filename))
    cache.close()
    evidence["end"] = now()
    with (out / "collection.json").open("x") as stream:
        json.dump(evidence, stream, indent=2)


if __name__ == "__main__":
    main()

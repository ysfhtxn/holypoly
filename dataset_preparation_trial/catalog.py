"""Stream whole BAM metadata into SQLite and retain bounded random audit reads."""

from __future__ import annotations

import heapq
import json
import sqlite3
import time
from collections import Counter
from itertools import islice
from pathlib import Path

from common import fingerprint, new_split, rank_read, save_json

from holypoly.datasets.length_groups import parse_nominal_length_nt
from holypoly.datasets.prepare import read_uuid

SCHEMA = """
CREATE TABLE reads (
 source TEXT NOT NULL, read_id TEXT NOT NULL, reference_name TEXT,
 nominal_length_nt INTEGER, orientation TEXT, poly_type TEXT,
 split TEXT NOT NULL, split_origin TEXT NOT NULL,
 metadata_status TEXT NOT NULL, primary_count INTEGER NOT NULL,
 pod5_path TEXT, dorado_ns INTEGER, trim_start_samples INTEGER,
 move_stride INTEGER, mapping_quality INTEGER, rank TEXT NOT NULL,
 signal_status TEXT NOT NULL DEFAULT 'not_audited',
 candidate_start_sample INTEGER, candidate_end_sample INTEGER,
 pool TEXT NOT NULL DEFAULT 'not_audited',
 PRIMARY KEY (source, read_id)
);
CREATE INDEX read_uuid_index ON reads(read_id);
CREATE TABLE supplementary (
 source TEXT NOT NULL, read_id TEXT NOT NULL, alignment TEXT NOT NULL
);
CREATE TABLE sample_records (
 source TEXT NOT NULL, read_id TEXT NOT NULL, sam TEXT NOT NULL,
 PRIMARY KEY(source, read_id)
);
CREATE TABLE source_headers (source TEXT PRIMARY KEY, header TEXT NOT NULL);
CREATE TABLE signal_evidence (
 source TEXT NOT NULL, read_id TEXT NOT NULL, evidence TEXT NOT NULL,
 PRIMARY KEY(source, read_id)
);
"""


class StratifiedReservoir:
    """Keep bottom-k hash ranks; selection is independent of BAM order."""

    def __init__(self, per_split: int) -> None:
        self.per_split = per_split
        self.groups: dict[tuple, list] = {}

    def consider(self, group: tuple, row: dict, sam_factory) -> None:
        """Serialize a SAM record only if it enters the bounded bottom-k set."""
        heap = self.groups.setdefault(group, [])
        rank = int(row["rank"], 16)
        if len(heap) < self.per_split or rank < -heap[0][0]:
            item = (-rank, row["read_id"], dict(row), sam_factory())
            if len(heap) < self.per_split:
                heapq.heappush(heap, item)
            else:
                heapq.heapreplace(heap, item)

    def rows(self) -> list[tuple[dict, str]]:
        """Return deterministic sample order, without pretending QC has passed."""
        return [
            (item[2], item[3])
            for group in sorted(self.groups)
            for item in sorted(self.groups[group], key=lambda item: -item[0])
        ]


def records(path: Path, cap: int):
    """Read a declared BAM once; never build an index or write to the source."""
    import pysam

    with pysam.AlignmentFile(str(path), "rb", check_sq=False) as bam:
        stream = bam.fetch(until_eof=True)
        yield from stream if cap == 0 else islice(stream, cap)


def collect_assignments(path: Path, heads: dict, cap: int) -> tuple[dict, set, dict]:
    """Restore Bonito chunk UUIDs, preserving all conflicting construct links."""
    assigned, conflicts, counts = {}, set(), Counter()
    start = last = time.monotonic()
    for record in records(path, cap):
        counts["records"] += 1
        if record.is_secondary or record.is_supplementary:
            continue
        try:
            read_id = read_uuid(record.query_name)
        except ValueError:
            counts["invalid_chunk_name"] += 1
            continue
        reference = record.reference_name or ""
        if read_id in assigned and assigned[read_id] != reference:
            conflicts.add(read_id)
        assigned[read_id] = reference
        if time.monotonic() - last > 20:
            print(
                f"Bonito {path.parent.name}: {counts['records']:,} records", flush=True
            )
            last = time.monotonic()
    counts.update(unique_UUIDs=len(assigned), conflicting_UUIDs=len(conflicts))
    counts["seconds"] = round(time.monotonic() - start, 3)
    return assigned, conflicts, dict(counts)


def metadata_row(
    record,
    source: dict,
    assigned: dict,
    conflicts: set,
    heads: dict,
    history: dict,
    settings: dict,
) -> dict:
    """Record basic metadata eligibility; head-anchor and signal QC remain pending."""
    read_id = record.query_name
    historical = history.get(read_id)
    split = historical or new_split(read_id, settings["seed"])
    reference = record.reference_name or ""
    nominal = parse_nominal_length_nt(reference) if reference in heads else None
    orientation = "reverse" if record.is_reverse else "forward"
    reason = "metadata_eligible"
    if read_id in conflicts:
        reason = "bonito_construct_conflict"
    elif read_id not in assigned or assigned[read_id] not in heads:
        reason = "unassigned_bonito_construct"
    elif reference != assigned[read_id]:
        reason = "bonito_dorado_construct_disagreement"
    elif record.is_unmapped or record.reference_end != len(heads[reference]):
        reason = "head_end_not_covered"
    elif record.mapping_quality < settings["min_mapping_quality"]:
        reason = "low_mapping_quality"
    elif record.has_tag("pi") or (record.has_tag("dx") and record.get_tag("dx") != 0):
        reason = "split_or_duplex_unsupported"
    elif not all(record.has_tag(tag) for tag in ("mv", "ts", "ns", "fn")):
        reason = "missing_move_or_source_tags"
    elif split == "conflict":
        reason = "historical_split_conflict"
    filename = str(record.get_tag("fn")) if record.has_tag("fn") else ""
    if filename and Path(filename).name != filename:
        reason = "invalid_POD5_filename"
    moves = record.get_tag("mv") if record.has_tag("mv") else []
    return {
        "source": source["name"],
        "read_id": read_id,
        "reference_name": reference,
        "nominal_length_nt": nominal,
        "orientation": orientation,
        "poly_type": ("polyT" if record.is_reverse else "polyA") if nominal else "none",
        "split": split,
        "split_origin": "declared_history" if historical else "stable_UUID_hash",
        "metadata_status": reason,
        "primary_count": 1,
        "pod5_path": str(Path(source["pod5_dir"]) / filename) if filename else "",
        "dorado_ns": int(record.get_tag("ns")) if record.has_tag("ns") else None,
        "trim_start_samples": int(record.get_tag("ts"))
        if record.has_tag("ts")
        else None,
        "move_stride": int(moves[0]) if len(moves) else None,
        "mapping_quality": record.mapping_quality,
        "rank": rank_read(read_id, settings["seed"]),
    }


def build_catalog(plan: dict, heads: dict, history: dict, output: Path) -> dict:
    """Scan declared metadata, keep a bounded sample and preserve failures."""
    import pysam

    db = sqlite3.connect(output / "catalog.sqlite")
    db.row_factory = sqlite3.Row
    db.executescript(SCHEMA)
    db.execute("PRAGMA temp_store=MEMORY")
    db.execute("PRAGMA cache_size=-65536")
    settings = plan["settings"]
    reservoir = StratifiedReservoir(settings["per_stratum"] // 2)
    scans = []
    for source in plan["sources"]:
        bonito, dorado = Path(source["bonito_bam"]), Path(source["dorado_bam"])
        before_bonito, before_dorado = fingerprint(bonito), fingerprint(dorado)
        planned = plan.get("input_fingerprints", {})
        if planned and (
            before_bonito != planned[str(bonito)]
            or before_dorado != planned[str(dorado)]
        ):
            raise ValueError("BAM changed since preflight")
        assigned, conflicts, bonito_counts = collect_assignments(
            bonito, heads, plan["max_records"]
        )
        if before_bonito != fingerprint(bonito):
            raise ValueError("Bonito BAM changed during scan")
        with pysam.AlignmentFile(str(dorado), "rb", check_sq=False) as bam:
            header = bam.header.to_dict()
        db.execute(
            "INSERT INTO source_headers VALUES (?,?)",
            (source["name"], json.dumps(header)),
        )
        count, last = 0, time.monotonic()
        start = last
        fields = None
        for record in records(dorado, plan["max_records"]):
            count += 1
            if record.is_supplementary:
                db.execute(
                    "INSERT INTO supplementary VALUES (?,?,?)",
                    (
                        source["name"],
                        record.query_name,
                        json.dumps(
                            {
                                "cigar": record.cigartuples,
                                "reverse": bool(record.is_reverse),
                                "mapq": int(record.mapping_quality),
                            }
                        ),
                    ),
                )
            elif not record.is_secondary:
                row = metadata_row(
                    record, source, assigned, conflicts, heads, history, settings
                )
                if fields is None:
                    fields = list(row)
                cursor = db.execute(
                    f"INSERT OR IGNORE INTO reads ({','.join(fields)}) "
                    f"VALUES ({','.join('?' for _ in fields)})",
                    tuple(row[key] for key in fields),
                )
                if cursor.rowcount == 0:
                    db.execute(
                        "UPDATE reads SET primary_count=primary_count+1, "
                        "metadata_status='duplicate_primary' "
                        "WHERE source=? AND read_id=?",
                        (source["name"], record.query_name),
                    )
                elif row["metadata_status"] == "metadata_eligible" and row["split"] in {
                    "train",
                    "validation",
                }:
                    group = (
                        row["source"],
                        row["nominal_length_nt"],
                        row["orientation"],
                        row["split"],
                    )
                    reservoir.consider(group, row, record.to_string)
            if count % 5000 == 0:
                db.commit()
            if time.monotonic() - last > 20:
                print(
                    f"Dorado {source['name']}: {count:,} records; hash reservoir",
                    flush=True,
                )
                last = time.monotonic()
        db.commit()
        if before_dorado != fingerprint(dorado):
            raise ValueError("Dorado BAM changed during scan")
        scans.append(
            {
                "source": source["name"],
                "bonito": bonito_counts,
                "dorado_records": count,
                "dorado_seconds": time.monotonic() - start,
                "bonito_before": before_bonito,
                "bonito_after": fingerprint(bonito),
                "dorado_before": before_dorado,
                "dorado_after": fingerprint(dorado),
            }
        )
        del assigned, conflicts
    db.execute(
        "UPDATE reads SET metadata_status='UUID_in_multiple_sources' "
        "WHERE read_id IN (SELECT read_id FROM reads "
        "GROUP BY read_id HAVING COUNT(*)>1)"
    )
    selected = []
    for row, sam in reservoir.rows():
        current = dict(
            db.execute(
                "SELECT * FROM reads WHERE source=? AND read_id=?",
                (row["source"], row["read_id"]),
            ).fetchone()
        )
        if current["metadata_status"] == "metadata_eligible":
            db.execute(
                "INSERT INTO sample_records VALUES (?,?,?)",
                (row["source"], row["read_id"], sam),
            )
            selected.append(current)
    db.commit()
    totals = [
        dict(row)
        for row in db.execute(
            "SELECT source,metadata_status,COUNT(*) n FROM reads "
            "GROUP BY source,metadata_status"
        )
    ]
    strata = [
        dict(row)
        for row in db.execute(
            "SELECT source,nominal_length_nt,orientation,split,COUNT(*) n "
            "FROM reads WHERE metadata_status='metadata_eligible' "
            "GROUP BY source,nominal_length_nt,orientation,split"
        )
    ]
    db.close()
    summary = {
        "scans": scans,
        "metadata_counts": totals,
        "eligible_strata": strata,
        "selected_for_signal": len(selected),
        "scan_scope": "whole_declared_BAMs"
        if plan["max_records"] == 0
        else "bounded_BAM_prefix",
        "signal_QC_scope": "selected_UUIDs_only",
        "uniform_sampling_frame": (
            "basic_metadata_eligible_train_validation_before_anchor_and_signal_QC"
        ),
        "duplicate_invalidation": "no replacement; any quota deficits are explicit",
    }
    save_json(output / "catalog_summary.json", summary)
    return summary

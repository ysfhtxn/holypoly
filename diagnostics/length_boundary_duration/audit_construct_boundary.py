"""Audit selected validation reads without changing weak labels or boundaries."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read_table(path: Path) -> list[dict[str, str]]:
    """Load a bounded metadata TSV rather than any sequencing file."""
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def longest_exact_run(sequence: str, base: str) -> tuple[int, int]:
    """Return the first longest exact run as [start, end) in sequence bases."""
    best_start = best_end = current_start = 0
    for position, letter in enumerate(sequence):
        if letter != base:
            current_start = position + 1
        elif position + 1 - current_start > best_end - best_start:
            best_start, best_end = current_start, position + 1
    return best_start, best_end


def exact_hits(sequence: str, anchor: str) -> list[int]:
    """Return all exact anchor starts, including overlapping occurrences."""
    if not anchor:
        raise ValueError("empty anchor")
    result, start = [], 0
    while (position := sequence.find(anchor, start)) != -1:
        result.append(position)
        start = position + 1
    return result


def reference_metadata(heads: dict[str, str], anchor_bases: int) -> dict:
    """Describe reference distinguishability without treating an anchor as truth."""
    from holypoly.datasets.length_groups import parse_nominal_length_nt

    rows = []
    for name, sequence in heads.items():
        anchor = sequence[-anchor_bases:]
        run_start, run_end = longest_exact_run(sequence[-96:], "A")
        rows.append(
            {
                "reference_name": name,
                "nominal_length_nt": parse_nominal_length_nt(name),
                "head_bases": len(sequence),
                "head_sha256": hashlib.sha256(sequence.encode()).hexdigest(),
                "last96_exact_A_max": run_end - run_start,
                "terminal_anchor_matching_references": [
                    other for other, head in heads.items() if anchor in head
                ],
            }
        )
    return {
        "reference_count": len(rows),
        "unique_full_heads": len({r["head_sha256"] for r in rows}),
        "anchor_bases": anchor_bases,
        "references": rows,
    }


def write_report(output: Path, rows: list[dict], summary: dict) -> None:
    """Explain provenance reproduction separately from biological completeness."""
    lines = [
        "# 第一步：构建匹配、head 边界与完整性核查",
        "",
        "本次只核查此前选定的 30 条 validation read，没有修改标签或模型。",
        "Bonito、Dorado 都比对到同一套参考；双方一致仍不是独立逐 read 真值。",
        "",
        f"核查状态：`{summary['assessment_counts']}`。",
        "",
        "| Read ID 后8位 | 标称 nt | 候选 samples | 构建双向一致 | "
        "原候选重现 | head坐标差 samples | head后序列 bases | 最长连续A bases |",
        "|---|---:|---:|---|---|---:|---:|---:|",
    ]
    for row in rows:
        agree = row["bonito_construct_matches"] and row["dorado_construct_matches"]
        lines.append(
            f"| {row['read_id'][-8:]} | {row['nominal_length_nt']:g} | "
            f"{row['candidate_samples']} | {agree} | "
            f"{row['candidate_interval_reproduced']} | "
            f"{row['head_boundary_delta_samples']} | "
            f"{row['tail_called_bases']} | {row['longest_exact_A_bases']} |"
        )
    lines += [
        "",
        "## 如何解释",
        "",
        "- 构建一致：Bonito 所有主 chunk 与 Dorado 主比对均支持原参考名称；"
        "不证明实际 Poly 完整或具有标称长度。",
        "- 候选重现：现有 BAM/moves 与旧清单一致；"
        "是数据来源核对，不能独立证明 head 端点正确。",
        "- 最长连续 A：参考方向 BAM SEQ 上的观察值；"
        "反向采集可表现为 T。未改变允许中断的 Poly 定义。",
        "- 连续 A 的信号区间仍来自同一 move table，属于 provisional 坐标。",
        "- 若长标称组只有很短的候选与 A 片段，支持完整性或标签适配风险；"
        "不能只凭 basecaller 观察长度给它重新贴标签。",
        "- 若长候选的 A 片段之外存在复杂信号，支持额外内容混入的风险；"
        "现有证据不足以独立确定 Poly 的终止位置。",
        "- 原始信号图沿用 ../current_epoch6/figures/，未重新读取全量 POD5。",
        "",
        "## 文件与范围",
        "",
        "- read_boundary_audit.tsv：逐 read 的构建、锚点、move 与尾部统计。",
        "- selected_sequence_evidence.json：仅指定 read 的序列和比对证据。",
        "- reference_metadata.json：参考和末端锚点的可区分性。",
        "- summary.json：实际扫描记录数、耗时和原 BAM 大小/修改时间。",
        "- 下一步仍是验证速度参照，本脚本没有启动第二步或第三步。",
        "",
    ]
    (output / "REPORT.md").write_text("\n".join(lines))


def scan_selected(path: Path, selected: set[str], label: str) -> tuple[dict, dict]:
    """Sequentially verify all occurrences, retaining only selected read records."""
    import pysam
    from tqdm import tqdm

    before = path.stat()
    matches = defaultdict(list)
    count = 0
    started = time.monotonic()
    with (
        pysam.AlignmentFile(str(path), "rb") as bam,
        tqdm(total=before.st_size, desc=label, unit="B", unit_scale=True) as progress,
    ):
        for count, record in enumerate(bam.fetch(until_eof=True), start=1):
            read_id = record.query_name.split(":", 1)[0]
            if read_id in selected:
                matches[read_id].append(record)
            if count % 10000 == 0:
                offset = min(bam.tell() >> 16, before.st_size)
                progress.update(max(0, offset - progress.n))
                progress.set_postfix(records=count, found=len(matches), refresh=False)
        progress.update(before.st_size - progress.n)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("BAM changed during read-only scan")
    return dict(matches), {
        "path": str(path),
        "bytes": before.st_size,
        "mtime_ns": before.st_mtime_ns,
        "records_scanned": count,
        "selected_reads_found": len(matches),
        "elapsed_seconds": time.monotonic() - started,
        "limitations": "Primary construct agreement is not independent read truth.",
    }


def record_metadata(record) -> dict:
    """Keep explicit alignment evidence; never dump arbitrary BAM tags."""
    return {
        "query_name": record.query_name,
        "reference_name": record.reference_name,
        "flag": record.flag,
        "mapping_quality": record.mapping_quality,
        "reference_start": record.reference_start,
        "reference_end": record.reference_end,
        "query_length": record.query_length,
        "cigar": record.cigarstring,
        "tags": {
            key: record.get_tag(key)
            for key in ("NM", "AS", "ts", "ns", "dx", "pt")
            if record.has_tag(key)
        },
    }


def audit_read(
    source: dict,
    bonito: list,
    dorado: list,
    head: str,
    anchor_bases: int,
    error_rate: float,
) -> tuple[dict, dict]:
    """Reproduce provisional boundaries and independently describe sequence tails."""
    from holypoly.datasets.prepare import head_boundary, head_poly_bounds, move_bounds

    nominal = float(source["nominal_length_nt"])
    primary_bonito = [
        r for r in bonito if not r.is_secondary and not r.is_supplementary
    ]
    primary_dorado = [
        r for r in dorado if not r.is_secondary and not r.is_supplementary
    ]
    bonito_refs = sorted({r.reference_name or "unmapped" for r in primary_bonito})
    expected = source["reference_name"]
    row = {
        "read_id": source["read_id"],
        "nominal_length_nt": nominal,
        "reference_name": expected,
        "candidate_samples": int(source["candidate_samples"]),
        "bonito_primary_records": len(primary_bonito),
        "bonito_primary_references": ",".join(bonito_refs),
        "bonito_construct_matches": bonito_refs == [expected],
        "dorado_primary_records": len(primary_dorado),
        "dorado_secondary_records": sum(r.is_secondary for r in dorado),
        "dorado_supplementary_records": sum(r.is_supplementary for r in dorado),
        "dorado_construct_matches": False,
        "dorado_mapq": None,
        "head_query_end_delta_bases": None,
        "head_boundary_delta_samples": None,
        "candidate_interval_reproduced": False,
        "terminal_exact_anchor_hits": None,
        "terminal_unique_anchor_agrees": None,
        "tail_called_bases": None,
        "tail_A_fraction": None,
        "longest_exact_A_bases": None,
        "longest_exact_T_bases": None,
        "longest_A_start_sample": None,
        "longest_A_end_sample": None,
        "longest_A_samples": None,
        "uncalled_raw_edge_samples": None,
        "boundary_error": "",
        "assessment": "pending",
    }
    details = {
        "read_id": source["read_id"],
        "bonito_alignments": [record_metadata(r) for r in bonito],
        "dorado_alignments": [record_metadata(r) for r in dorado],
    }
    if len(primary_dorado) != 1:
        row["assessment"] = "missing_or_ambiguous_dorado_primary"
        return row, details
    record = primary_dorado[0]
    row["dorado_construct_matches"] = record.reference_name == expected
    row["dorado_mapq"] = record.mapping_quality
    try:
        endpoint = head_boundary(record, head, anchor_bases, error_rate)
        start, end, boundary = head_poly_bounds(
            record,
            endpoint,
            int(source["raw_signal_length"]),
            int(source["model_input_samples"]),
        )
        row["head_query_end_delta_bases"] = endpoint - int(source["head_end_base"])
        row["head_boundary_delta_samples"] = boundary - int(
            source["head_boundary_sample"]
        )
        row["candidate_interval_reproduced"] = start == int(
            source["chunk_start_sample"]
        ) and end == int(source["chunk_end_sample"])
        sequence = record.query_sequence
        anchor_hits = exact_hits(sequence, head[-anchor_bases:])
        row["terminal_exact_anchor_hits"] = len(anchor_hits)
        row["terminal_unique_anchor_agrees"] = (
            anchor_hits[0] + anchor_bases == endpoint if len(anchor_hits) == 1 else None
        )
        tail = sequence[endpoint:]
        a_start, a_end = longest_exact_run(tail, "A")
        t_start, t_end = longest_exact_run(tail, "T")
        row.update(
            tail_called_bases=len(tail),
            tail_A_fraction=tail.count("A") / len(tail) if tail else None,
            longest_exact_A_bases=a_end - a_start,
            longest_exact_T_bases=t_end - t_start,
        )
        if a_end > a_start:
            a_raw_start, a_raw_end = move_bounds(
                record, endpoint + a_start, endpoint + a_end
            )
            row.update(
                longest_A_start_sample=a_raw_start,
                longest_A_end_sample=a_raw_end,
                longest_A_samples=a_raw_end - a_raw_start,
            )
        called_start, called_end = move_bounds(record, 0, len(sequence))
        uncalled = called_start - start if record.is_reverse else end - called_end
        row["uncalled_raw_edge_samples"] = max(0, uncalled)
        details.update(
            sequence_coordinate_system=(
                "BAM SEQ, reference oriented; A is T in reverse raw acquisition"
            ),
            tail_sequence=tail,
            terminal_head_query=sequence[max(0, endpoint - anchor_bases) : endpoint],
            terminal_head_reference=head[-anchor_bases:],
            all_called_raw_interval=[called_start, called_end],
            query_tail_interval=[endpoint, len(sequence)],
        )
        consistent = row["bonito_construct_matches"] and row["dorado_construct_matches"]
        consistent = consistent and row["candidate_interval_reproduced"]
        consistent = consistent and row["head_query_end_delta_bases"] == 0
        row["assessment"] = (
            "provenance_reproduced_completeness_unverified"
            if consistent
            else "provenance_disagreement"
        )
    except (ValueError, IndexError, TypeError) as error:
        row["boundary_error"] = str(error)
        row["assessment"] = "boundary_reproduction_failed"
    return row, details


def main() -> None:
    """Preflight metadata; scan BAM only with an explicit authorized flag."""
    from holypoly.datasets.length_groups import parse_nominal_length_nt
    from holypoly.datasets.prepare import load_heads

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--scan-bams", action="store_true")
    args = parser.parse_args()
    inputs, output, data = (
        p.resolve() for p in (args.input_dir, args.output_dir, args.data_root)
    )
    if not all(p.is_relative_to(ROOT / "outputs") for p in (inputs, output)):
        raise ValueError("all diagnostic inputs/outputs must be inside outputs/")
    if output.is_relative_to(data) or output.exists():
        raise ValueError("choose a new local output directory outside raw data")
    metadata = json.loads((inputs / "metadata_summary.json").read_text())
    manifest_path = Path(metadata["inputs"]["manifest"])
    sources = {r["read_id"]: r for r in read_table(manifest_path)}
    selected = read_table(inputs / "signal_selection.tsv")
    if not 1 <= len(selected) <= 60 or any(
        r["split"] != "validation" for r in selected
    ):
        raise ValueError("require 1..60 validation selections")
    if len({r["read_id"] for r in selected}) != len(selected):
        raise ValueError("duplicate selected read IDs")
    dataset_summary = json.loads((manifest_path.parent / "summary.json").read_text())
    input_paths = [Path(p).resolve() for p in dataset_summary["inputs"]]
    bonito_path, dorado_path, reference_path = input_paths[:3]
    if any(not p.is_relative_to(data) or not p.is_file() for p in input_paths[:3]):
        raise ValueError("expected BAM/reference inputs inside data root")
    heads = load_heads(reference_path)
    sequence_rows = {
        r["read_id"]: r
        for r in read_table(Path(metadata["inputs"]["sequence_manifest"]))
    }
    ref_hash = hashlib.sha256(reference_path.read_bytes()).hexdigest()
    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    merged = []
    for selection in selected:
        source = sources[selection["read_id"]]
        sequence = sequence_rows[selection["read_id"]]
        if source["split"] != "validation" or sequence["split"] != "validation":
            raise ValueError("split mismatch")
        if (
            sequence["reference_sha256"] != ref_hash
            or sequence["source_manifest_sha256"] != manifest_hash
        ):
            raise ValueError("reference/manifest hash mismatch")
        expected = source["reference_name"]
        if expected not in heads or parse_nominal_length_nt(expected) != float(
            source["nominal_length_nt"]
        ):
            raise ValueError("reference name/nominal length mismatch")
        merged.append({**source, **selection, "reference_name": expected})
    plan = {
        "read_count": len(merged),
        "selected_split": "validation",
        "bonito_bam": str(bonito_path),
        "dorado_bam": str(dorado_path),
        "bam_bytes": bonito_path.stat().st_size + dorado_path.stat().st_size,
        "reference_sha256": ref_hash,
        "manifest_sha256": manifest_hash,
        "label_policy": "unchanged_construct_nominal_weak_supervision",
        "scan_bams": args.scan_bams,
    }
    output.mkdir(parents=True)
    (output / "preflight.json").write_text(json.dumps(plan, indent=2) + "\n")
    anchor = int(dataset_summary["arguments"]["anchor_bases"])
    (output / "reference_metadata.json").write_text(
        json.dumps(reference_metadata(heads, anchor), indent=2) + "\n"
    )
    if not args.scan_bams:
        print(json.dumps(plan))
        return
    selected_ids = {r["read_id"] for r in merged}
    bonito, bonito_stats = scan_selected(
        bonito_path, selected_ids, "Bonito selected reads"
    )
    dorado, dorado_stats = scan_selected(
        dorado_path, selected_ids, "Dorado selected reads"
    )
    error_rate = float(dataset_summary["arguments"]["anchor_error_rate"])
    rows, details = [], []
    for source in merged:
        read_id = source["read_id"]
        row, detail = audit_read(
            source,
            bonito.get(read_id, []),
            dorado.get(read_id, []),
            heads[source["reference_name"]],
            anchor,
            error_rate,
        )
        rows.append(row)
        details.append(detail)
    with (output / "read_boundary_audit.tsv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    (output / "selected_sequence_evidence.json").write_text(
        json.dumps(details, indent=2) + "\n"
    )
    summary = {
        "plan": plan,
        "scans": [bonito_stats, dorado_stats],
        "assessment_counts": dict(Counter(r["assessment"] for r in rows)),
        "limitations": [
            "Same-basecaller provenance reproduction is not independent truth.",
            "Observed exact A length is descriptive, not a new Poly label.",
            "Construct agreement does not establish complete Poly signal.",
        ],
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_report(output, rows, summary)
    print(
        json.dumps(
            {
                "output_dir": str(output),
                "assessment_counts": summary["assessment_counts"],
            }
        )
    )


if __name__ == "__main__":
    main()

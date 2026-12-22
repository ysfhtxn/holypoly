"""Strictly separate external poly(A) evaluation on genuine long constructs."""

import csv

import numpy as np
import pandas as pd
from cohort import LABEL, check, sha, table
from measures import save_table
from run import write_json
from scoring import evaluate, summarize


def external_paths(args, out, work):
    """Require an explicit manifest and its own read-only signal root."""
    check(
        args.external_manifest and args.external_pod5_root,
        "P4 requires --external-manifest and --external-pod5-root",
    )
    raw = args.external_pod5_root.resolve(strict=True)
    check(
        raw.is_dir() and not out.is_relative_to(raw) and not work.is_relative_to(raw),
        "unsafe external POD5 root",
    )
    files = {"manifest": args.external_manifest.resolve(strict=True)}
    if args.verified_labels:
        files["labels"] = args.verified_labels.resolve(strict=True)
    audit = (work / args.dataset_dir / "read_audit.tsv").resolve(strict=True)
    check(audit.is_relative_to(work), "audit must be in work root")
    files["audit"] = audit
    check(all(p.is_file() for p in files.values()), "invalid external source")
    return raw, files


def external_frame(records, plan, raw, excluded, labels):
    """Reject overlap, truncated chunks and mixed cohorts before the first forward."""
    items = []
    seen = set()
    stride = plan["model_config"]["poly_stride"]
    for r in records:
        uid = r.read_id.strip().lower()
        check(uid not in excluded, "external ID overlaps the original V5-A cohort")
        check(uid and uid not in seen, "blank or duplicate external read ID")
        seen.add(uid)
        check(
            r.manifest_version == plan["manifest_schema"]
            and r.label_source == LABEL
            and r.split == "validation"
            and r.orientation == "forward"
            and r.poly_type == "polyA"
            and r.label_status == "poly_present"
            and r.nominal_length_nt > 150
            and r.true_length_nt == r.nominal_length_nt
            and r.s_local is not None
            and np.isfinite(r.s_local)
            and r.s_local > 0
            and r.head_boundary_sample == r.chunk_start_sample
            and r.chunk_end_sample == r.raw_signal_length
            and r.input_length_samples == plan["settings"]["chunk_size_samples"]
            and r.pod5_path.is_file()
            and r.pod5_path.resolve(strict=True).is_relative_to(raw),
            f"invalid external >150 nt polyA validation input {r.read_id}",
        )
        items.append(
            dict(
                read_id=r.read_id,
                nominal_length_nt=r.nominal_length_nt,
                label_source=r.label_source,
                label_status=r.label_status,
                pod5_file_id=r.pod5_file_id,
                s_local=r.s_local,
                chunk_start_sample=r.chunk_start_sample,
                chunk_end_sample=r.chunk_end_sample,
                valid_frames=(r.chunk_length_samples + stride - 1) // stride,
            )
        )
    frame = pd.DataFrame(items).set_index("read_id")
    frame["evaluation_source"] = LABEL
    if labels is not None:
        check(
            {"evidence_source", "label_source", "verified_length_nt"} <= set(labels)
            and labels.index.is_unique
            and set(labels.index) == set(frame.index)
            and labels.evidence_source.fillna("").str.strip().ne("").all()
            and labels.label_source.eq("independently_verified_read_length").all()
            and np.isfinite(labels.verified_length_nt).all()
            and labels.verified_length_nt.ge(0).all(),
            "invalid independent labels",
        )
        frame["evaluation_source"] = labels.label_source
        frame["evidence_source"] = labels.evidence_source
        frame["verified_length_nt"] = labels.verified_length_nt
        frame["verified_over_150"] = frame.verified_length_nt.gt(150)
    return frame


def run_external(out, inputs, plan, device):
    """Use the frozen best snapshot, leaving all original training thresholds intact."""
    from replay import restore

    from holypoly.training.data import (
        Pod5SignalReader,
        PolyTrainingDataset,
        load_training_manifest,
    )

    raw, files = inputs
    hashes = {k: sha(p) for k, p in files.items()}
    check(hashes["audit"] == plan["hashes"]["read_audit"], "V5-A audit digest changed")
    with files["audit"].open(newline="") as handle:
        excluded = {
            r["read_id"].strip().lower() for r in csv.DictReader(handle, delimiter="\t")
        }
    check(len(excluded) == plan["settings"]["max_reads"], "incomplete exclusion set")
    records = load_training_manifest(files["manifest"])
    labels = table(files["labels"]) if "labels" in files else None
    frame = external_frame(records, plan, raw, excluded, labels)
    folder = out / "p4"
    folder.mkdir()
    write_json(
        folder / "inputs.json",
        dict(
            files=files,
            sha256=hashes,
            n=len(records),
            excluded_ids=len(excluded),
            overlap=0,
            independent_labels=labels is not None,
        ),
    )
    model, _ = restore(plan, device)
    norm = plan["standardisation"]
    with Pod5SignalReader(
        signal_shift=norm["mean"], signal_scale=norm["stdev"]
    ) as reader:
        rows = evaluate(
            model,
            PolyTrainingDataset(records, reader),
            frame,
            plan,
            device,
            folder,
            plan["model"],
        )
    summary = summarize(rows, plan["model"])
    summary["evaluation_source"] = frame.evaluation_source.iloc[0]
    save_table(summary, folder / "comparison.tsv")
    print("P4 complete", folder)

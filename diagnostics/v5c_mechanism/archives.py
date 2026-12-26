"""Read small, verified result tables without touching signal or model data."""

from pathlib import Path

import numpy as np
import pandas as pd
from cap_compare import verify_training
from cap_effects import ablations, components, evidence, integrate, split_tables
from cohort import FILE, LABEL, NT, check, read_json, sha, table
from main import parent
from paired import MODELS
from probe import checked
from quick import FIELDS
from responses import contexts, extensions

from holypoly.training.v5b_sampling import fingerprint

PRIORITIES = tuple(f"p{i}" for i in range(6))
ANCESTORS = (
    "gate_plateau",
    "boundary_audit",
    "speed_validation",
    "speed_limits",
    "gate_transfer",
    "gate_context",
    "gate_physics",
    "block1",
    "tcn_probe",
    "gate_dependence",
    "length_limits",
    "length_followup",
    "length_mechanism",
)


def lineage(results, source):
    """Recover the paired validation and training lineage, allowing changed mounts."""
    root, receipt = parent(results, "v5b_gate_cap", source)
    cap = read_json(checked(root, "plan.json", receipt))
    plan = cap["input_plan"]
    head = plan["model_config"]
    check(
        not cap["smoke"]
        and not receipt["smoke"]
        and set(receipt["stages"]) == set(PRIORITIES)
        and not cap["test_evaluated"]
        and not plan["test_evaluated"]
        and plan["order"] == cap["paired_order"]
        and plan["label_source"] == LABEL
        and plan["coordinates"] == "raw sample [start,end)"
        and not head["use_exit_bias"]
        and head["rate_beta"] == 0.25
        and head["length_head_type"] == "gated_rate_integral",
        "expected a complete, non-smoke cap run with paired validation",
    )
    chain = {"cap": (root, receipt, cap)}
    prev = cap
    for key in ANCESTORS:
        path, done = parent(
            results, "v5b_" + key, prev["source"], prev["source_sha256"]
        )
        prev = read_json(checked(path, "plan.json", done))
        check(
            not prev.get("smoke")
            and not prev["test_evaluated"]
            and prev.get("input_plan", prev) == plan,
            f"incompatible source {key}",
        )
        chain[key] = (path, done, prev)
    src, rc, _ = chain["length_limits"]
    verify_training(src, rc, plan)
    for key, tag in zip(("original_sha256", "holdout_sha256"), MODELS, strict=True):
        check(
            rc["sha256"][f"training/{tag}/final.pt"] == cap[key], "checkpoint mismatch"
        )
    return chain


def verified(chain, key, name):
    """Resolve an archive input only through its own receipt."""
    folder, receipt, _ = chain[key]
    return checked(folder, name, receipt)


def validation(chain):
    """Join by unique IDs and verify masks, statuses and validation order."""
    cap = chain["cap"][2]
    plan = cap["input_plan"]
    paired = table(verified(chain, "cap", "p5_reads.tsv"))
    panel = table(verified(chain, "gate_dependence", "panel.tsv"))
    check(
        fingerprint(paired.index) == plan["order"]
        and paired.label_source.eq(LABEL).all()
        and fingerprint(panel.index) == cap["panel_order"]
        and panel.index.isin(paired.index).all(),
        "different validation or panel IDs",
    )
    refs = []
    for name, tag in zip(("original", "holdout"), MODELS, strict=True):
        ref = table(verified(chain, "length_limits", f"training/{tag}/reads.tsv"))
        check(
            ref.index.equals(paired.index)
            and ref.model.eq(tag).all()
            and ref.loc[panel.index, FIELDS].equals(panel[FIELDS])
            and ref[NT].equals(paired[NT])
            and ref.label_source.eq(LABEL).all()
            and ref.valid_frames.equals(paired.valid_frames)
            and ref.shared_status.equals(paired[name + "_status"])
            and np.allclose(ref.predicted_nt, paired[name + "_nt"], atol=1e-6, rtol=0)
            and np.allclose(ref.s_local, paired.s_local),
            f"different {tag} validation rows",
        )
        refs.append(ref)
    check(refs[0][FIELDS].equals(refs[1][FIELDS]), "validation coordinates changed")
    return panel, paired, refs


def read_long(path):
    """Retain repeated read IDs from frame or intervention tables."""
    return pd.read_csv(
        path, sep="\t", dtype={"read_id": str, FILE: str}, float_precision="round_trip"
    )


def diagnostics(chain, panel, paired, refs, stages):
    """Produce selected P tables in memory for either preflight or publication."""
    plan = chain["cap"][2]["input_plan"]
    head = plan["model_config"]
    ids = panel.index
    subset = paired.loc[ids]
    panel = panel.join(subset[["duration_band", "duration_ms"]])
    tables = {}

    def intervention(key):
        """Validate each archived counterfactual against its native prediction."""
        frame = read_long(verified(chain, "cap", key + "_reads.tsv"))
        expected = subset.loc[frame.read_id]
        check(
            set(frame.read_id) == set(ids)
            and np.array_equal(expected[NT], frame[NT])
            and np.allclose(expected.s_local, frame.s_local)
            and np.allclose(expected.original_nt, frame.native_nt, atol=0.01, rtol=0)
            and np.array_equal(expected.original_status, frame.native_status),
            f"different native controls {key}",
        )
        return frame

    if {"p0", "p1"}.intersection(stages):
        frames = read_long(verified(chain, "gate_dependence", "p0_frames.tsv"))
        swaps = table(verified(chain, "gate_dependence", "p3_reads.tsv"))
        check(swaps.index.equals(ids) and swaps[NT].equals(panel[NT]), "swaps unpaired")
        selection = [r.loc[ids] for r in refs]
        parts, totals, unit = integrate(panel, frames, selection, head, swaps)
        if "p0" in stages:
            tables.update(split_tables(panel, parts, totals))
        if "p1" in stages:
            tables.update(ablations(panel, frames, selection, unit, head))
    if "p2" in stages:
        tables.update(contexts(intervention("p0"), intervention("p1"), plan))
    if "p3" in stages:
        tables.update(extensions(intervention("p4"), plan))
    if "p4" in stages:
        cross = table(verified(chain, "gate_dependence", "p1_reads.tsv"))
        tables.update(components(panel, cross, subset, plan))
    if "p5" in stages:
        qc = table(
            verified(chain, "length_mechanism", "08_summary/read_decomposition.tsv")
        )
        check(
            qc.split.eq("validation").all() and qc[FIELDS].equals(refs[0][FIELDS]),
            "QC source differs from paired validation",
        )
        extra = ["has_platform", "endpoint", "evidence_reason"]
        tables.update(evidence(qc, qc[extra], paired, plan))
    for stage in stages:
        print(
            stage.upper(),
            len(tables[stage + "_reads"]),
            "rows,",
            len(tables[stage + "_summary"]),
            "groups",
        )
    return tables


def provenance(chain):
    """Store identifiers and parent receipt hashes for local reproducibility."""
    return {
        key: dict(source=Path(folder).name, sha256=sha(folder / "complete.json"))
        for key, (folder, _, _) in chain.items()
    }

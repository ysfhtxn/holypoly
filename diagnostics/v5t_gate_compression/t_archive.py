"""Validate V5-S validation results without loading any model or signal."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from cohort import CLASSES, FILE, LABEL, NT, check, table
from probe import checked

from holypoly.training.v5b_sampling import fingerprint

# The early readout may differ across training caps. Within an arm it is fixed.
IDENTITY = [
    FILE,
    NT,
    "label_source",
    "label_status",
    "quality_tier",
    "speed_reliability",
    "chunk_start_sample",
    "chunk_end_sample",
    "valid_frames",
    "focus",
]
PAIR_KEYS = [*IDENTITY, "s_used", "early_status"]


@dataclass
class Snapshot:
    """Rows indexed by read ID and their packed unpadded [sum(T)] probabilities."""

    rows: pd.DataFrame
    gate: np.ndarray
    offsets: np.ndarray

    def total(self, values):
        """Reduce each read independently, accumulating in float64."""
        return np.add.reduceat(values, self.offsets[:-1], dtype=np.float64)

    def subset(self, ids):
        """Gather by explicit ID, including odd tails and preserving requested order."""
        if self.rows.index.equals(ids):
            return self
        pos = self.rows.index.get_indexer(ids)
        check(
            ids.is_unique and len(ids) and (pos >= 0).all(),
            "missing or repeated panel ID",
        )
        rows = self.rows.loc[ids]
        counts = rows.valid_frames.to_numpy(np.int64)
        edges = np.r_[0, counts.cumsum()]
        idx = np.arange(edges[-1]) + np.repeat(self.offsets[pos] - edges[:-1], counts)
        return Snapshot(rows, self.gate[idx], edges)


def packed(rows, path):
    """Match the exact row order, lengths and original Gate sum to an NPZ archive."""
    edges = np.r_[0, rows.valid_frames.to_numpy(np.int64).cumsum()]
    with np.load(path, allow_pickle=False) as saved:
        check(
            np.array_equal(saved["read_ids"], rows.index)
            and np.array_equal(saved["offsets"], edges),
            "changed IDs or frame offsets",
        )
        gate = saved["gate"]
    check(
        gate.shape == (edges[-1],)
        and gate.dtype == np.float32
        and (gate >= 0).all()
        and (gate <= 1).all(),
        "invalid packed Gate",
    )
    snap = Snapshot(rows, gate.astype(float), edges)
    check(
        np.allclose(snap.total(snap.gate), rows.gate_sum, atol=1e-5, rtol=0),
        "Gate sum drift",
    )
    return snap


def load_step(job, tag, step):
    """Verify source hashes, metadata, status, speeds, and integral for one step."""
    name = f"{tag}/reads_{step:04d}.tsv"
    rows = table(checked(job.source, name, job.receipt))
    meta = job.meta
    spec = meta["arms"][tag]
    final = step == meta["steps"]
    width = meta["selected"] if final else meta["panel_n"]
    order = meta["validation_order"] if final else meta["panel_order"]
    check(
        len(rows) == width
        and fingerprint(rows.index) == order
        and rows.model.eq(tag).all()
        and rows.step.eq(step).all()
        and rows.cap_nt.eq(spec["cap_nt"]).all()
        and rows.gate_mode.eq(spec["gate_mode"]).all()
        and rows.rate_beta.eq(spec["rate_beta"]).all()
        and rows.label_source.eq(LABEL).all()
        and rows[NT].isin([0, 20, 40, 60, 80, 100, 150]).all()
        and rows.focus.dtype == bool
        and rows.loc[rows.focus, NT].eq(150).all()
        and rows[FILE].notna().all(),
        f"changed V5-S panel {name}",
    )
    stride = job.stride
    n = rows.valid_frames
    delta = rows.chunk_end_sample - rows.chunk_start_sample
    check(
        n.gt(0).all()
        and ((delta + stride - 1) // stride).equals(n)
        and rows.s_used.gt(0).all()
        and np.isfinite(rows.s_used).all()
        and rows.alpha.gt(0).all()
        and rows.alpha.nunique() == 1
        and np.allclose(rows.s_local.clip(*job.clamp), rows.s_used, atol=1e-5)
        and np.allclose(n * stride / rows.s_used, rows.duration_equiv_nt)
        and np.allclose(rows.gate_sum / n, rows.gate_coverage),
        "invalid Gate grid or speed",
    )
    failed = rows.shared_status.eq("failure")
    check(
        rows.shared_status.isin(CLASSES).all()
        and rows.early_status.isin(["zero_nt", "poly_present"]).all()
        and rows.status.equals(rows.early_status.mask(failed, "failure"))
        and rows.failure_reason.notna().equals(failed)
        and np.allclose(
            rows.combined_nt,
            rows.predicted_nt.mask(rows.status.eq("zero_nt"), 0).mask(failed),
            equal_nan=True,
        ),
        "inconsistent status, failure or zero policy",
    )
    base = stride * rows.alpha * rows.gate_sum / rows.s_used
    drift = (base + rows.rate_correction_nt - rows.predicted_nt).abs()
    check(
        np.isfinite(base).all()
        and np.allclose(base, rows.constant_rate_nt)
        and drift.le(0.001).all()
        and rows.rate_correction_nt.abs().le(base * spec["rate_beta"] + 0.001).all(),
        "inconsistent archived integral",
    )
    snap = packed(rows, checked(job.source, f"{tag}/gate_{step:04d}.npz", job.receipt))
    job.audit.append(
        dict(
            model=tag,
            step=step,
            n=len(rows),
            valid_frames=len(snap.gate),
            max_delta_nt=drift.max(),
        )
    )
    return snap


def load_arm(job, tag):
    """Match native grids across steps and retain the separate full endpoint."""
    snapshots = {step: load_step(job, tag, step) for step in job.steps}
    end = snapshots[job.steps[-1]]
    ref = snapshots[job.steps[0]].rows
    ids = ref.index
    check(
        ids.isin(end.rows.index).all()
        and end.rows.index[end.rows[NT].eq(150)].equals(ids[ref[NT].eq(150)])
        and ref.focus.any(),
        "incomplete 150 nt or prior-short panel",
    )
    for snap in snapshots.values():
        check(
            ref[PAIR_KEYS].equals(snap.rows.loc[ids, PAIR_KEYS]), "unmatched step panel"
        )
    if job.anchor is None:
        job.anchor = end.rows[IDENTITY]
    check(job.anchor.equals(end.rows[IDENTITY]), "different validation arms")
    if job.smoke:
        ids = ids[
            ids.isin(ref.groupby(NT).head(2).index.union(ref.index[ref.focus][:2]))
        ]
        extra = end.rows.groupby(NT).head(2).index
        small = end.rows.index[end.rows.index.isin(ids.union(extra))]
        end = end.subset(small)
    panel = {step: snap.subset(ids) for step, snap in snapshots.items()}
    return panel, end

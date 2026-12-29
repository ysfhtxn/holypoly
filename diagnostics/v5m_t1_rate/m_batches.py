"""Bind window evidence by read ID on the synchronous joint-engine data path."""

from functools import partial

import numpy as np
import pandas as pd
import torch
from cohort import CLASSES, check, sha
from d_metrics import combine
from mechanism_inputs import selected_rows
from timing import alternatives
from torch.utils.data import DataLoader

from holypoly.models.t1_rate import rate_batch
from holypoly.training.data import PolyTrainingDataset, collate_poly_training_examples


def nearest_windows(job, records, quality):
    """Reuse V5-B window QC for selected training IDs and all validation IDs."""
    check(sha(job.windows) == job.plan["windows_sha256"], "timing window audit drift")
    distinct = {r.read_id: r for r in records}
    groups = {uid: [] for uid in distinct}
    for window in selected_rows(job.windows, distinct):
        groups[window["read_id"]].append(window)
    audit = quality.loc[list(distinct)].copy()
    for field in ("raw_signal_length", "chunk_start_sample", "chunk_end_sample"):
        audit[field] = [getattr(r, field) for r in distinct.values()]
    check(
        audit.status.eq("ok").all()
        and audit.start_sample.eq(audit.chunk_start_sample).all()
        and audit.end_sample.eq(audit.chunk_end_sample).all(),
        "timing coordinates drift",
    )
    values = pd.DataFrame(
        [alternatives(groups[row.Index], row, job.plan) for row in audit.itertuples()],
        index=audit.index,
    )
    speed = values.s_nearest2
    expected = job.s_expected
    check(
        speed.gt(0).all()
        and np.isfinite(speed).all()
        and np.allclose(speed.loc[expected.index], expected, atol=1e-6, rtol=1e-7),
        "invalid nearest-window speed or V5-L drift",
    )
    return values[
        ["s_nearest2", "head_windows", "head_fallback", "nearest_gap_samples"]
    ]


class PolyBatches:
    """Provide one unshuffled batch at a time, including repeated training draws."""

    def __init__(self, model, records, reader, plan, spec, nearest, device):
        self.model = model
        self.spec = spec
        self.device = device
        self.clamp = plan["model_config"]["s_local_clamp"]
        self.nearest = nearest if spec["mode"] == "local_nearest" else None
        check(
            self.nearest is not None or spec["mode"] != "local_nearest",
            "missing timing evidence",
        )
        self.loader = DataLoader(
            PolyTrainingDataset(records, reader),
            batch_size=plan["batch"],
            generator=torch.Generator().manual_seed(plan["training_seed"] + 1),
            collate_fn=partial(
                collate_poly_training_examples,
                supervise_status=True,
                require_s_local=True,
            ),
        )

    def __len__(self):
        """Report actual paired optimizer steps for progress and audit."""
        return len(self.loader)

    def __iter__(self):
        """No prefetch. Scope T1 capture to the next Poly call on this thread."""
        # The joint engine calls train() at entry. Disable frozen TCN dropout in P4.
        if self.spec["fixed_gate"]:
            self.model.eval()
        for batch in self.loader:
            ratio = None
            if self.nearest is not None:
                near = torch.tensor(
                    [self.nearest[uid] for uid in batch.read_ids], dtype=torch.float32
                )
                ratio = (batch.s_local.clamp(*self.clamp) / near).log().to(self.device)
            with rate_batch(self.model, ratio):
                yield batch


@torch.no_grad()
def evaluate(job, tag, batches, speeds, timing):
    """Reconstruct each integral from valid frames and measure temporal Rate spread."""
    spec = job.arms[tag]
    model, device = batches.model, batches.device
    model.eval()
    frame = job.full
    head = job.plan["model_config"]
    alpha = model.length_head_scalars()["alpha"]
    offset = 0
    parts, gates = [], []
    for index, batch in enumerate(batches):
        rows = frame.iloc[offset : offset + len(batch.read_ids)]
        check(tuple(rows.index) == batch.read_ids, "unpaired validation IDs")
        offset += len(rows)
        if index % 100 == 0 or offset == len(frame):
            print(tag, "validation", offset, "/", len(frame))
        out = model.forward_poly(
            batch.signal.to(device),
            batch.raw_padding_mask.to(device),
            s_local=batch.s_local.to(device),
        )
        y = out.length
        mask = y.valid_mask
        check(
            torch.equal(mask, ~out.feature_padding_mask)
            and np.array_equal(
                mask.cpu().numpy(),
                np.arange(mask.shape[1])[None, :]
                < rows.valid_frames.to_numpy()[:, None],
            ),
            "validation frame mask drift",
        )
        gate = y.frame_poly_prob.float().cpu().numpy()
        rate = y.frame_rate.float().cpu().numpy().astype(float)
        valid = mask.cpu().numpy()
        gates.append(gate[valid])
        gate = np.where(valid, gate, 0).astype(float)
        used = batch.s_local.clamp(*head["s_local_clamp"]).numpy().astype(float)
        unit = head["poly_stride"] / used
        expected = unit * (gate * rate).sum(1)
        native = y.length_nt.float().cpu().numpy().astype(float)
        logits = (out.location.status_logits + y.status_logits).float().cpu().numpy()
        # Ignore padded entries even if every valid rate lies above/below alpha.
        span = np.where(valid, rate, -np.inf).max(1) - np.where(
            valid, rate, np.inf
        ).min(1)
        check(
            np.isfinite(logits).all()
            and np.isfinite(native).all()
            and np.allclose(expected, native, rtol=1e-5, atol=0.001)
            and (np.abs(rate[valid] / alpha - 1) <= spec["rate_beta"] + 1e-6).all()
            and (spec["mode"] not in ("constant", "global") or span.max() <= 1e-6)
            and np.allclose(batch.s_local.numpy(), speeds.loc[rows.index]),
            "validation integral, global Rate or speed mismatch",
        )
        base = alpha * unit * gate.sum(1)
        status = np.asarray(CLASSES)[logits.argmax(1)]
        parts.append(
            rows.assign(
                model=tag,
                step=job.steps,
                cap_nt=spec["cap_nt"],
                rate_beta=spec["rate_beta"],
                original_s_local=rows.s_local,
                s_local=speeds.loc[rows.index],
                s_used=used,
                gate_sum=gate.sum(1),
                gate_coverage=gate.sum(1) / rows.valid_frames,
                alpha=alpha,
                constant_rate_nt=base,
                rate_correction_nt=expected - base,
                rate_span=span,
                predicted_nt=native,
                shared_status=status,
                failure_reason=np.where(
                    status == "failure", "shared_status_failure", ""
                ),
            )
        )
    check(offset == len(frame), "incomplete validation")
    data = pd.concat(parts)
    if batches.nearest is not None:
        data = data.join(timing, validate="one_to_one")
        data["log_ratio"] = np.log(data.s_used / data.s_nearest2)
    return combine(data, job.calls[spec["cap_nt"]], job.focus), np.concatenate(gates)

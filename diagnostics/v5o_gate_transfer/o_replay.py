"""Share one native validation pass per D endpoint, retaining valid Gates only."""

import numpy as np
import torch
from cohort import check
from e_replay import restore, verify
from m_training import inputs
from mechanism import utc
from n_metrics import check_sampling
from n_training import evaluate, fit, projections
from o_metrics import validate_frames
from paired import cached_chunks
from perturb import native_forward
from portable import replay_inputs


@torch.no_grad()
def validation_only(job, base, model, x, device):
    """Use the archived chunk layout for Gate-only diagnostics without manifests."""
    ref = job.refs[base]
    stride = job.head["poly_stride"]
    width = job.plan["batch"]
    for start in range(0, len(ref), width):
        rows = ref.iloc[start : start + width]
        rows = rows.assign(nt_per_unit=stride / rows.s_used)
        output, _, _ = native_forward(
            model, rows, x[start : start + width], ref, device
        )
        verify(output, rows.valid_frames.to_numpy(), rows.alpha.iloc[0])
        if start % (100 * width) == 0:
            print(utc(), base, "Gate validation", start + len(rows), "/", len(ref))


def train_inputs(job):
    """Rebuild the D4 prefix with the same checks as the V5-N sweep."""
    study = replay_inputs(job.parent, job.files, job.data, job.raw, job.out / "cache")
    study.verify_weights()
    reader, prepared, timing = inputs(job, study)
    stream = prepared["original"]
    check_sampling(stream["audit"], 150, job.steps, job.plan["batch"])
    check(
        np.isclose(stream["median"], job.endpoints["d4"]["timing"]["train_median"])
        and all(
            np.allclose(
                stream["corrected"].loc[job.full.index], ref.s_local, rtol=1e-7, atol=0
            )
            for ref in job.refs.values()
        ),
        "different D4/D10 validation speeds",
    )
    return reader, stream, timing.s_nearest2.to_dict()


def gather(job, device, base, model, training, x):
    """Attach the temporary hook after training to exclude train and CRF frames."""
    parts = []
    arms = {}
    if training is not None:
        reader, stream, near = training
        if base == "d4":
            arms = projections(job, base, model, device)
            fit(job, base, model, stream, arms, reader, near, device)

    def capture(module, inputs, result):
        """Pack the valid prefixes as float32 in validation order."""
        if job.frames:
            parts.append(
                result.frame_poly_prob[result.valid_mask].detach().float().cpu().numpy()
            )

    with model.length_head.register_forward_hook(capture):
        if training is None:
            validation_only(job, base, model, x, device)
            scores = {}
        else:
            scores = evaluate(job, base, model, stream, arms, reader, near, device)
    return np.concatenate(parts) if parts else None, scores


def replay(job, device):
    """Use one cache reader for both endpoints and forbid baseline drift."""
    x = training = None
    if job.arms:
        training = train_inputs(job)
    else:
        x = cached_chunks(
            job.src, job.entries, job.full, job.plan["settings"]["chunk_size_samples"]
        )
    scores, gates = {}, {}
    for base in job.models:
        print(utc(), "restoring", base)
        model = restore(job, base, device)
        gates[base], result = gather(job, device, base, model, training, x)
        if base == "d4":
            scores = result
        del model
    if job.frames:
        edges = validate_frames(job.full, gates)
        for base, gate in gates.items():
            sums = np.add.reduceat(gate.astype(float), edges[:-1])
            check(
                np.allclose(sums, job.refs[base].gate_sum, rtol=0, atol=0.01),
                f"{base} packed Gate sum drift",
            )
        np.savez_compressed(
            job.out / "gates.npz",
            read_ids=np.asarray(job.full.index, dtype=str),
            offsets=edges,
            **gates,
        )
    return gates, scores

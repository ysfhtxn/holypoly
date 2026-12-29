"""Read-only endpoint reconstruction, duration probes and component swaps."""

import numpy as np
import pandas as pd
from backgrounds import DONOR_FRAMES, extend_signal
from cohort import NT, check
from d_metrics import ARMS
from interventions import streams
from paired import cached_chunks, contributions, cross_gate
from perturb import forward, native_forward
from phase_metrics import means, periodicity, split_gate
from probe import checked
from repeat_probe import COPIES, decompose
from replay import status

PAIR = ("d4", "d10")
PARTS = ["encoder", "tcn", "projection"]


def restore(job, tag, device):
    """Read a trusted, hashed V5-D checkpoint with its C2/C5 parent definition."""
    import torch
    from bonito.util import load_symbol, set_config_defaults
    from frames import serializable

    from holypoly.models.model import HolypolyModel, head_config_from_checkpoint

    path = checked(job.root, f"{tag}/final.pt", job.receipt)
    saved = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    head = head_config_from_checkpoint(saved)
    joint = saved["joint_config"]
    endpoint = job.endpoints[tag]
    spec = ARMS[tag]
    trajectory = joint["trajectory"]
    check(
        serializable(joint["v5d"]) == endpoint["timing"]
        and joint["v5d"]["tag"] == tag
        and trajectory["arm"] == spec["baseline"]
        and all(trajectory[k] == spec[k] for k in ("stream", "cap_nt", "rate_beta"))
        and trajectory["source_sha256"] == job.old["source_sha256"]
        and saved["global_step"] == trajectory["steps"] == endpoint["steps"]
        and saved["random_seed"] == job.plan["training_seed"]
        and saved["manifest_schema_version"] == job.plan["manifest_schema"]
        and serializable(saved["loss_config"]) == endpoint["loss"]
        and saved["model_config"]["standardisation"] == job.plan["standardisation"]
        and serializable(head) == job.head,
        f"invalid {tag} endpoint",
    )
    cfg = set_config_defaults(saved["model_config"])
    model = HolypolyModel(load_symbol(cfg, "Model")(cfg), **head)
    model.load_state_dict(saved["model_state_dict"], strict=True)
    check(
        model.basecaller.stride == job.head["poly_stride"]
        and model.basecaller.encoder.upsample.scale_factor == 2,
        "unexpected encoder grid",
    )
    return model.to(device).requires_grad_(False).eval()


def verify(output, counts, alpha):
    """Require contiguous valid prefixes, constant Rate and matched status logits."""
    import torch

    valid = output.length.valid_mask
    indices = np.arange(valid.shape[1])[None, :]
    check(
        torch.equal(valid, ~output.feature_padding_mask)
        and np.array_equal(valid.cpu().numpy(), indices < counts[:, None])
        and torch.isfinite(output.length.status_logits).all()
        and torch.isfinite(output.location.status_logits).all()
        and np.allclose(
            output.length.frame_rate[valid].cpu().numpy(), alpha, rtol=0, atol=1e-6
        ),
        "padding, global Rate or status drift",
    )


def aligned(job, rows, native):
    """Map D10 minus D4 onto the same 0-based raw sample intervals."""
    stride = job.head["poly_stride"]
    cut = job.plan["gate_cut"]
    frames = []
    for i, row in enumerate(rows.itertuples()):
        left, right = [native[tag][1][i][0] for tag in PAIR]
        idx = np.arange(row.valid_frames)
        start = row.chunk_start_sample + idx * stride
        delta = right - left
        scale = (
            (row.alpha + job.refs["d10"].at[row.Index, "alpha"]) * row.nt_per_unit / 2
        )
        frames.append(
            pd.DataFrame(
                dict(
                    read_id=row.Index,
                    frame=idx,
                    start_sample=start,
                    end_sample=np.minimum(start + stride, row.chunk_end_sample),
                    decile=10 * idx // len(idx),
                    third=3 * idx // len(idx),
                    gate_d4=left,
                    gate_d10=right,
                    delta_gate=delta,
                    delta_gate_nt=delta * scale,
                    closed=(left >= cut) & (right < cut),
                    opened=(left < cut) & (right >= cut),
                )
            )
        )
    return pd.concat(frames, ignore_index=True)


def summarize_gates(frame, panel):
    """Weight reads equally within normalized position bins and keep absolute loss."""
    metrics = ["gate_d4", "gate_d10", "delta_gate", "closed", "opened"]
    tables = dict(p0_frames=frame)
    keys = ["read_id"]
    for name, position in [
        ("reads", []),
        ("thirds", ["third"]),
        ("deciles", ["decile"]),
    ]:
        group = frame.groupby(keys + position)
        reads = (
            group[metrics]
            .mean()
            .join(group.delta_gate_nt.sum())
            .join(group.size().rename("frames"))
            .reset_index()
            .join(panel[[NT, "focus", "quality_tier"]], on="read_id")
        )
        fields = [*metrics, "delta_gate_nt", "frames"]
        if position:
            tables["p0_" + name] = means(reads, [NT, *position], fields)
            if name == "deciles":
                tables["p0_by_focus"] = means(reads, [NT, "focus", *position], fields)
        else:
            check(
                len(reads) == len(panel) and len(frame) == panel.valid_frames.sum(),
                "incomplete paired Gate grid",
            )
            tables["p0_reads"] = reads
            tables["p0_summary"] = means(reads, [NT], fields)
    return tables


def swaps(job, rows, models, native):
    """Decompose the Gate difference over all six orders and split off global alpha."""
    outs = [native[tag][0] for tag in PAIR]
    combos = cross_gate([models[tag] for tag in PAIR], outs, outs[0].length.valid_mask)
    values = pd.DataFrame(combos, index=rows.index, dtype=float)
    parts = contributions(values, "gate", PARTS)
    other = job.refs["d10"].loc[rows.index]
    scale = rows.valid_frames * rows.nt_per_unit
    for part in PARTS:
        parts[part + "_nt"] = parts[part] * scale * (rows.alpha + other.alpha) / 2
    parts["gate_nt"] = parts[[k + "_nt" for k in PARTS]].sum(axis=1)
    parts["alpha_nt"] = (
        (other.alpha - rows.alpha) * scale * (parts.gate_000 + parts.gate_111) / 2
    )
    parts["delta_nt"] = other.predicted_nt - rows.predicted_nt
    parts["residual_nt"] = parts.delta_nt - parts.gate_nt - parts.alpha_nt
    check(
        np.isfinite(parts.to_numpy()).all() and parts.residual_nt.abs().le(0.01).all(),
        "swapped prediction does not close",
    )
    return rows[[NT, "focus", "quality_tier"]].join(parts).reset_index()


def phase(rows, obs):
    """Separate genuinely alternating 0/1 frames from a constant Gate near 0.5."""
    records = []
    for row, (gate, rate) in zip(rows.itertuples(), obs, strict=True):
        check(len(gate) >= 3, "too few frames for lag-2 comparison")
        values = split_gate(gate, rate, row.nt_per_unit)
        check(
            abs(values["even_nt"] + values["odd_nt"] - row.predicted_nt) <= 0.01,
            "phase mass mismatch",
        )
        records.append(
            dict(
                read_id=row.Index,
                model=row.model,
                nominal_length_nt=row.nominal_length_nt,
                focus=row.focus,
                valid_frames=row.valid_frames,
                s_local=row.s_local,
                shared_status=row.shared_status,
                alpha=row.alpha,
                effective_alpha=row.alpha * gate.mean(),
                gate_fraction=gate.mean(),
                predicted_nt=row.predicted_nt,
                **values,
                **periodicity(gate),
            )
        )
    return pd.DataFrame(records)


def extend(model, rows, x, spec, native, stride):
    """Insert matched 48-frame copies in padded float32 [batch,samples] chunks."""
    output, frames, speed = native
    before = output.length.length_nt.cpu().numpy().astype(float)
    calls = status(output)
    previous = before
    previous_gate = np.array([g.sum() for g, _ in frames])
    last = 0
    for copies in COPIES:
        extra = copies * DONOR_FRAMES
        if spec.supported.any():
            changed, sizes = extend_signal(
                x, spec.assign(added_samples=extra * stride), stride
            )
            result = forward(model, changed, sizes, speed)
            counts = (sizes + stride - 1) // stride
            verify(result, counts, rows.alpha.iloc[0])
            obs = streams(result.length, counts)
            after = result.length.length_nt.cpu().numpy().astype(float)
            new_calls = status(result)
            sums = np.array([g.sum() for g, _ in obs])
            check(np.isfinite(after).all(), "nonfinite repeat response")
        for i, row in enumerate(rows.itertuples()):
            item = spec.iloc[i]
            record = dict(
                read_id=row.Index,
                model=row.model,
                nominal_length_nt=row.nominal_length_nt,
                copies=copies,
                focus=row.focus,
                supported=bool(item.supported),
                reason=item.reason,
                s_local=row.s_local,
                alpha=row.alpha,
                valid_frames=row.valid_frames,
                native_nt=before[i],
                native_status=calls[i],
                native_gate_sum=row.gate_sum,
            )
            if item.supported:
                cut = int(item.donor_end_sample) // stride
                parts = decompose(frames[i], obs[i], cut, extra, row.nt_per_unit)
                delta = after[i] - before[i]
                check(
                    abs(parts["inserted_nt"] + parts["retained_delta_nt"] - delta)
                    < 0.01,
                    "inserted and retained contributions do not close",
                )
                added = extra * row.nt_per_unit
                record.update(
                    **parts,
                    donor_end_sample=row.chunk_start_sample + cut * stride,
                    added_frames=extra,
                    added_samples=extra * stride,
                    added_duration_nt=added,
                    gate_sum=sums[i],
                    delta_gate=sums[i] - frames[i][0].sum(),
                    gate_response=(sums[i] - frames[i][0].sum()) / extra,
                    marginal_gate=(sums[i] - previous_gate[i]) / (extra - last),
                    predicted_nt=after[i],
                    delta_nt=delta,
                    response=delta / added,
                    marginal_response=(after[i] - previous[i])
                    / ((extra - last) * row.nt_per_unit),
                    new_status=new_calls[i],
                    status_changed=new_calls[i] != calls[i],
                    new_zero=new_calls[i] == "zero_nt",
                    new_failure=new_calls[i] == "failure",
                )
            yield record
        if spec.supported.any():
            previous, previous_gate = after, sums
            del result
        last = extra


def summarize_repeats(frame, job):
    """Compare paired doses and report missing donors separately from zero response."""
    check(
        len(frame) == len(job.panel) * len(PAIR) * len(COPIES)
        and not frame.duplicated(["model", "read_id", "copies"]).any()
        and frame.supported.sum() == job.spec.supported.sum() * len(PAIR) * len(COPIES),
        "incomplete intervention grid",
    )
    metrics = [
        "native_nt",
        "predicted_nt",
        "added_duration_nt",
        "gate_response",
        "marginal_gate",
        "delta_nt",
        "response",
        "marginal_response",
        "inserted_nt",
        "retained_delta_nt",
        "prefix_delta_nt",
        "suffix_delta_nt",
        "status_changed",
        "new_zero",
        "new_failure",
    ]
    good = frame[frame.supported].copy()
    good[metrics] = good[metrics].astype(float)
    keys = ["read_id", NT, "copies"]
    left, right = [good[good.model.eq(tag)].set_index(keys)[metrics] for tag in PAIR]
    check(
        left.index.equals(right.index)
        and left.added_duration_nt.equals(right.added_duration_nt),
        "different D4/D10 donors",
    )
    diff = (right - left).reset_index()
    counts = frame[frame.copies.eq(COPIES[0])].groupby(["model", NT, "reason"]).size()
    return dict(
        p2_reads=frame,
        p2_support=counts.rename("n").reset_index(),
        p2_summary=means(good, ["model", NT, "copies"], metrics),
        p2_paired=means(diff, [NT, "copies"], metrics),
    )


def replay(job, device):
    """Share one native forward per model and batch across the requested stages."""
    import torch

    x = cached_chunks(
        job.cache, job.entries, job.panel, job.plan["settings"]["chunk_size_samples"]
    )
    models = {}
    for tag in job.models:
        print("Restoring", tag, flush=True)
        models[tag] = restore(job, tag, device)
    batch = job.plan["batch"]
    paired, switched, phases, doses = [], [], [], []
    stages = job.stages
    tables = {}
    with torch.no_grad():
        for start in range(0, len(x), batch):
            sl = slice(start, start + batch)
            rows = job.panel.iloc[sl]
            native = {}
            for tag, model in models.items():
                ref = job.refs[tag].loc[rows.index]
                result = native_forward(model, ref, x[sl], ref, device)
                verify(result[0], ref.valid_frames.to_numpy(), ref.alpha.iloc[0])
                native[tag] = result
                if "p4" in stages:
                    phases.append(phase(ref, result[1]))
            if "p0" in stages:
                paired.append(aligned(job, rows, native))
            if "p3" in stages:
                switched.append(swaps(job, rows, models, native))
            if "p2" in stages:
                for tag in PAIR:
                    doses.extend(
                        extend(
                            models[tag],
                            job.refs[tag].loc[rows.index],
                            x[sl],
                            job.spec.iloc[sl],
                            native[tag],
                            job.head["poly_stride"],
                        )
                    )
            print("Replayed", start + len(rows), "/", len(x), flush=True)
    if paired:
        tables.update(summarize_gates(pd.concat(paired, ignore_index=True), job.panel))
    if doses:
        tables.update(summarize_repeats(pd.DataFrame(doses), job))
    if switched:
        reads = pd.concat(switched, ignore_index=True)
        fields = reads.columns.difference(
            ["read_id", NT, "focus", "quality_tier"]
        ).tolist()
        tables.update(
            p3_reads=reads,
            p3_summary=means(reads, [NT], fields),
            p3_by_focus=means(reads, [NT, "focus"], fields),
        )
    if phases:
        reads = pd.concat(phases, ignore_index=True)
        fields = reads.columns.difference(
            ["read_id", NT, "model", "focus", "shared_status"]
        ).tolist()
        tables.update(
            p4_reads=reads,
            p4_summary=means(reads, ["model", NT], fields),
            p4_history=job.history,
            p4_by_focus=means(reads, ["model", NT, "focus"], fields),
        )
    return tables

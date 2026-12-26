"""Phase-preserving duration probes with fixed, within-read signal donors."""

import numpy as np
import pandas as pd
from backgrounds import DONOR_FRAMES, extend_signal, extension_plan
from cohort import NT, check
from curves import summarize
from interventions import streams
from perturb import forward, native_forward
from replay import status

COPIES = (1, 2, 4, 8)
FIELDS = [
    "native_nt",
    "predicted_nt",
    "delta_nt",
    "inserted_nt",
    "retained_delta_nt",
    "prefix_delta_nt",
    "suffix_delta_nt",
    "added_duration_nt",
    "response",
    "marginal_response",
    "odd_original_drop",
    "odd_inserted_gate",
    "status_changed",
    "new_zero",
    "new_failure",
]


def repeat_plan(rows, plan):
    """Reuse the previous centered 48-frame donor rule independent of target length."""
    stride = plan["model_config"]["poly_stride"]
    width = plan["settings"]["chunk_size_samples"]
    first = (
        extension_plan(rows, plan)
        .drop_duplicates("read_id")
        .set_index("read_id")
        .loc[rows.index]
    )
    base = first[["original_samples", "donor_end_sample"]].copy()
    check(
        DONOR_FRAMES % 2 == 0
        and base.donor_end_sample.dropna().mod(2 * stride).eq(0).all(),
        "donor would change phase",
    )
    # Require all doses on the exact same reads, including the highest dose.
    reason = np.select(
        [
            base.donor_end_sample.isna(),
            base.original_samples + max(COPIES) * DONOR_FRAMES * stride > width,
        ],
        ["no_interior_donor", "insufficient_padding"],
        default="",
    )
    return base.assign(supported=reason == "", reason=reason)


def decompose(native, changed, cut, extra, unit):
    """Separate inserted frame mass from changes on aligned original samples."""
    g, r = native
    gate, rate = changed
    check(
        len(gate) == len(g) + extra and cut % 2 == extra % 2 == 0 and 0 < cut < len(g),
        "invalid shifted frame map",
    )
    mass = gate * rate * unit
    kept = np.r_[mass[:cut], mass[cut + extra :]]
    delta = kept - g * r * unit
    kept_gate = np.r_[gate[:cut], gate[cut + extra :]]
    return dict(
        inserted_nt=mass[cut : cut + extra].sum(),
        retained_delta_nt=delta.sum(),
        prefix_delta_nt=delta[:cut].sum(),
        suffix_delta_nt=delta[cut:].sum(),
        odd_original_drop=(g[1::2] - kept_gate[1::2]).mean(),
        odd_inserted_gate=gate[cut + 1 : cut + extra : 2].mean(),
    )


def treatments(model, tag, rows, x, spec, old, archived, plan, device):
    """Repeat one matched interior block without changing the read's local speed."""
    stride = plan["model_config"]["poly_stride"]
    native, frames, speed = native_forward(model, rows, x, old, device)
    before = native.length.length_nt.cpu().numpy().astype(float)
    calls = status(native)
    for uid, (g, r) in zip(rows.index, frames, strict=True):
        ref = archived[uid]
        check(
            np.allclose(g, ref[:, 0], rtol=0, atol=0.001)
            and np.allclose(r, ref[:, 1], rtol=0, atol=0.001),
            "native Gate/Rate drift",
        )
    previous = before.copy()
    previous_copies = 0
    for copies in COPIES:
        extra = copies * DONOR_FRAMES
        if spec.supported.any():
            changed, lengths = extend_signal(
                x, spec.assign(added_samples=extra * stride), stride
            )
            output = forward(model, changed, lengths, speed)
            obs = streams(output.length, (lengths + stride - 1) // stride)
            after = output.length.length_nt.cpu().numpy().astype(float)
            after_calls = status(output)
            check(np.isfinite(after).all(), "nonfinite duration response")
        for i, row in enumerate(rows.itertuples()):
            item = spec.iloc[i]
            rec = dict(
                read_id=row.Index,
                model=tag,
                nominal_length_nt=row.nominal_length_nt,
                copies=copies,
                supported=bool(item.supported),
                reason=item.reason,
                native_nt=before[i],
                native_status=calls[i],
                s_local=row.s_local,
                valid_frames=row.valid_frames,
            )
            if item.supported:
                cut = int(item.donor_end_sample) // stride
                parts = decompose(frames[i], obs[i], cut, extra, row.nt_per_unit)
                delta = after[i] - before[i]
                check(
                    abs(parts["inserted_nt"] + parts["retained_delta_nt"] - delta)
                    < 0.01,
                    "changed duration integral mismatch",
                )
                inc = (copies - previous_copies) * DONOR_FRAMES * row.nt_per_unit
                rec.update(
                    **parts,
                    donor_end_sample=row.chunk_start_sample + cut * stride,
                    added_samples=extra * stride,
                    added_duration_nt=extra * row.nt_per_unit,
                    total_frames=row.valid_frames + extra,
                    predicted_nt=after[i],
                    delta_nt=delta,
                    response=delta / (extra * row.nt_per_unit),
                    marginal_response=(after[i] - previous[i]) / inc,
                    new_status=after_calls[i],
                    status_changed=float(calls[i] != after_calls[i]),
                    new_zero=float(after_calls[i] == "zero_nt"),
                    new_failure=float(after_calls[i] == "failure"),
                )
            yield rec
        if spec.supported.any():
            previous = after
            del output
        previous_copies = copies


def probe(job, raw, device):
    """Run all four endpoints sequentially on original validation batches only."""
    import torch
    from frozen import restore

    batch = job.plan["batch"]
    records = []
    with torch.no_grad():
        for tag in job.tags:
            print("P3 restoring", tag, flush=True)
            model = restore(job, tag, device)
            check(
                model.basecaller.encoder.upsample.scale_factor == 2
                and model.basecaller.stride == job.plan["model_config"]["poly_stride"],
                "unexpected encoder grid",
            )
            old = job.scores[job.scores.model.eq(tag)].set_index("read_id")
            archived = {
                uid: g[["gate", "rate"]].to_numpy()
                for uid, g in job.frames[job.frames.model.eq(tag)].groupby(
                    "read_id", sort=False
                )
            }
            for i in range(0, len(job.panel), batch):
                s = slice(i, i + batch)
                records.extend(
                    treatments(
                        model,
                        tag,
                        job.panel.iloc[s],
                        raw[s],
                        job.spec.iloc[s],
                        old,
                        archived,
                        job.plan,
                        device,
                    )
                )
                print(tag, i + batch, "/", len(job.panel), flush=True)
            del model
    df = pd.DataFrame(records)
    check(
        len(df) == len(job.panel) * len(job.tags) * len(COPIES)
        and not df.duplicated(["model", "read_id", "copies"]).any()
        and df.supported.sum()
        == job.spec.supported.sum() * len(job.tags) * len(COPIES),
        "incomplete duration grid",
    )
    good = df[df.supported]
    return dict(
        p3_reads=df,
        p3_summary=summarize(good, ["model", "copies"], FIELDS),
        p3_by_length=summarize(good, ["model", NT, "copies"], FIELDS),
        p3_support=df[df.copies == COPIES[0]]
        .groupby(["model", NT, "reason"])
        .size()
        .rename("n")
        .reset_index(),
    )

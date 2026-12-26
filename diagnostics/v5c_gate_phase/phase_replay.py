"""Frozen endpoint replay on the same ordered validation batches for P0–P4."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from cohort import NT, check
from frozen import restore
from interventions import streams, transform
from layers import LAYERS, states
from measures import save_table
from paired import cached_chunks
from perturb import crop_heads, forward, native_forward, shift
from phase_metrics import SHIFTS, changes, means, periodicity, phase_gap, split_gate
from replay import status

GROUPS = dict(p0=[], p1=[], p2=["arm"], p3=["prefix", "shift_samples"], p4=["layer"])


def paired_features(features, counts):
    """Reduce [B,T,C] activations over complete pairs only, including for lag 2."""
    pairs = counts // 2
    width = int(pairs.max())
    even = features[:, : 2 * width : 2]
    odd = features[:, 1 : 2 * width : 2]
    mask = (
        torch.arange(width, device=features.device)[None, :]
        < torch.as_tensor(pairs, device=features.device)[:, None]
    )

    def average(x, valid=mask):
        """Return one mean per read regardless of duration."""
        return x.masked_fill(~valid, 0).sum(1) / valid.sum(1)

    def distance(x):
        """Measure Euclidean distance along the feature axis."""
        return torch.linalg.vector_norm(x, dim=-1)

    diff = odd - even
    centroid = diff.masked_fill(~mask[:, :, None], 0).sum(1) / mask.sum(1)[:, None]
    lag2 = (
        distance(even[:, 1:] - even[:, :-1]) + distance(odd[:, 1:] - odd[:, :-1])
    ) / 2
    metrics = dict(
        even_norm=average(distance(even)),
        odd_norm=average(distance(odd)),
        cosine=average(torch.nn.functional.cosine_similarity(even, odd, dim=-1)),
        pair_l2=average(distance(diff)),
        centroid_l2=distance(centroid),
        lag2_l2=average(lag2, mask[:, 1:]),
    )
    values = torch.stack(list(metrics.values()), dim=1).cpu().numpy()
    check(np.isfinite(values).all(), "invalid feature comparison")
    return pd.DataFrame(values, columns=list(metrics))


def layer_readouts(head, native, counts):
    """Apply the same final Gate readout to the projection and each residual block."""
    valid = native.length.valid_mask
    hidden = states(head, head, native.encoder_features, valid, "native")
    for layer, h in zip(LAYERS, hidden, strict=True):
        logits = head.gate_proj(h).squeeze(-1)
        gate = logits.sigmoid()
        if layer == LAYERS[-1]:
            check(
                torch.allclose(
                    gate[valid], native.length.frame_poly_prob[valid], rtol=0, atol=1e-6
                ),
                "final layer Gate mismatch",
            )
        z, g = logits.cpu().numpy(), gate.cpu().numpy()
        check(np.isfinite(z).all(), "nonfinite layer logit")
        gap = np.array([phase_gap(x[:n]) for x, n in zip(g, counts, strict=True)])
        yield paired_features(h, counts).assign(
            layer=layer,
            logit_gap=[phase_gap(x[:n]) for x, n in zip(z, counts, strict=True)],
            gate_gap=gap,
            abs_gate_gap=abs(gap),
            strong_phase=abs(gap) >= 0.9,
        )


def comparison(native, frames, result, counts):
    """Compare Gate, length and shared status with the original mask and coordinates."""
    check(
        torch.equal(result.length.valid_mask, native.length.valid_mask), "changed mask"
    )
    altered = streams(result.length, counts)
    after = status(result)
    delta = (result.length.length_nt - native.length.length_nt).cpu().numpy()
    check(np.isfinite(delta).all(), "nonfinite intervention prediction")
    return pd.DataFrame(
        [changes(a, b) for (a, _), (b, _) in zip(frames, altered, strict=True)]
    ).assign(
        delta_nt=delta,
        abs_delta_nt=abs(delta),
        new_status=after,
        status_changed=after != status(native),
        new_zero=after == "zero_nt",
        new_failure=after == "failure",
    )


def encoder_controls(model, native, frames, speed, counts):
    """Swap or average both positions of each complete LinearUpsample pair."""
    features, mask = native.encoder_features, native.feature_padding_mask
    stats = paired_features(features, counts)
    for arm in ("swap", "mean"):
        changed = transform(features, mask, arm)
        location = model.location_head(changed, mask)
        length = model.length_head(
            changed, mask, s_local=speed, location_status_logits=location.status_logits
        )
        result = SimpleNamespace(location=location, length=length)
        yield stats.join(comparison(native, frames, result, counts)).assign(arm=arm)


def shift_controls(model, rows, raw, history, native, frames, speed, stride):
    """Prepend real or zero history, then align features before applying either head."""
    counts = rows.valid_frames.to_numpy()
    for prefix, context in (("real", history), ("zero", np.zeros_like(history))):
        for k in SHIFTS:
            shifted, lengths, reasons = shift(rows, raw, context, -k)
            check(not any(reasons) and k % stride == 0, "unsupported prefix")
            output = forward(model, shifted, lengths, speed)
            offset = k // stride
            check(
                np.array_equal(
                    output.length.valid_mask.sum(1).cpu().numpy(), counts + offset
                ),
                "shifted input lost candidate frames",
            )
            result = crop_heads(model, output, native, speed, offset)
            yield comparison(native, frames, result, counts).assign(
                prefix=prefix,
                shift_samples=k,
                shift_frames=offset,
                phase_changed=bool(offset % 2),
            )
            del output, result


def frame_table(tag, rows, frames, stride):
    """Export valid frames in raw-sample [start,end) bins, clipping the last bin."""
    data = []
    for row, (g, r) in zip(rows.itertuples(), frames, strict=True):
        i = np.arange(len(g))
        start = row.chunk_start_sample + i * stride
        data.append(
            pd.DataFrame(
                dict(
                    model=tag,
                    read_id=row.Index,
                    nominal_length_nt=row.nominal_length_nt,
                    frame=i,
                    phase=i % 2,
                    start_sample=start,
                    end_sample=np.minimum(start + stride, row.chunk_end_sample),
                    gate=g,
                    rate=r,
                    contribution_nt=g * r * row.nt_per_unit,
                )
            )
        )
    return pd.concat(data, ignore_index=True)


def viewer(path, frames, tags):
    """Build an offline, zoomable four-model viewer. TSVs retain full precision."""
    data = {}
    for (uid, tag), df in frames.groupby(["read_id", "model"], sort=False):
        item = data.setdefault(
            uid,
            dict(
                nt=int(df[NT].iloc[0]),
                start=int(df.start_sample.iloc[0]),
                end=int(df.end_sample.iloc[-1]),
                gate={},
            ),
        )
        item["gate"][tag] = df.gate.round(6).tolist()
    check(
        all(
            tuple(x["gate"]) == tags and len(set(map(len, x["gate"].values()))) == 1
            for x in data.values()
        ),
        "unpaired viewer frames",
    )
    src = Path(__file__).with_name("gate_view.html").read_text()
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    with path.open("x") as f:
        f.write(src.replace("__FRAME_DATA__", payload))


def batch_tables(job, tag, model, rows, raw, history, ref, device):
    """Verify a native batch once, then reuse exactly those frames across stages."""
    stride = job.plan["model_config"]["poly_stride"]
    native, frames, speed = native_forward(model, rows, raw, ref, device)
    counts = rows.valid_frames.to_numpy()
    mask = native.feature_padding_mask
    expected = (
        torch.arange(mask.shape[1], device=device)[None, :]
        >= torch.tensor(counts, device=device)[:, None]
    )
    check(
        mask.shape[1] * stride == raw.shape[1]
        and torch.equal(mask, expected)
        and torch.equal(native.length.valid_mask, ~mask),
        "unexpected encoder grid",
    )
    calls = status(native)
    base = (
        rows[[NT, "valid_frames"]]
        .reset_index()
        .assign(
            model=tag,
            native_nt=native.length.length_nt.cpu().numpy(),
            native_status=calls,
            native_failure=calls == "failure",
            native_zero=calls == "zero_nt",
        )
    )
    if "p0" in job.stages:
        parts = pd.DataFrame(
            [
                split_gate(g, r, u)
                for (g, r), u in zip(frames, rows.nt_per_unit, strict=True)
            ]
        )
        check(
            np.allclose(
                parts.even_nt + parts.odd_nt, base.native_nt, atol=0.01, rtol=0
            ),
            "phase integral mismatch",
        )
        yield "p0", base.join(parts)
    if "p1" in job.stages:
        yield "p1", base.join(pd.DataFrame([periodicity(g) for g, _ in frames]))
        yield "frames", frame_table(tag, rows, frames, stride)
    if "p2" in job.stages:
        for stats in encoder_controls(model, native, frames, speed, counts):
            yield "p2", base.join(stats)
    if "p3" in job.stages:
        for stats in shift_controls(
            model, rows, raw, history, native, frames, speed, stride
        ):
            yield "p3", base.join(stats)
    if "p4" in job.stages:
        for stats in layer_readouts(model.length_head, native, counts):
            yield "p4", base.join(stats)


def publish(job, tables):
    """Check the full read × model × intervention grid and write per-read outputs."""
    expected = dict(p0=1, p1=1, p2=2, p3=2 * len(SHIFTS), p4=len(LAYERS))
    n = len(job.panel) * len(job.tags)
    for stage, chunks in tables.items():
        df = pd.concat(chunks, ignore_index=True)
        if stage == "frames":
            check(
                len(df) == len(job.tags) * job.panel.valid_frames.sum(),
                "incomplete frame grid",
            )
            save_table(df, job.out / "p1_frames.tsv")
            viewer(job.out / "p1_gate.html", df, job.tags)
            continue
        keys = ["model", NT, *GROUPS[stage]]
        check(
            len(df) == n * expected[stage]
            and not df.duplicated(["read_id", *keys]).any(),
            f"incomplete {stage} grid",
        )
        fields = [
            k for k in df.select_dtypes(include=["number", "bool"]) if k not in keys
        ]
        summary = means(df, keys, fields)
        save_table(df, job.out / f"{stage}_reads.tsv")
        save_table(summary, job.out / f"{stage}_summary.tsv")
        if stage == "p0":
            save_table(
                means(
                    df, [*keys, "half_match"], [f for f in fields if f != "half_match"]
                ),
                job.out / "p0_by_match.tsv",
            )
            save_table(
                means(
                    df.assign(parity=np.where(df.valid_frames % 2, "odd", "even")),
                    [*keys, "parity"],
                    fields,
                ),
                job.out / "p0_by_parity.tsv",
            )


@torch.no_grad()
def replay(job, device):
    """Reuse standardized inputs and hold only one frozen checkpoint at a time."""
    prefix = max(SHIFTS) if "p3" in job.stages else 0
    width = job.plan["settings"]["chunk_size_samples"]
    starts = job.panel.copy()
    starts["chunk_start_sample"] -= prefix
    data = cached_chunks(job.src, job.entries, starts, width + prefix)
    history, raw = data[:, :prefix], data[:, prefix:].copy()
    batch = job.plan["batch"]
    tables = {}
    for tag in job.tags:
        print("Restoring", tag, flush=True)
        model = restore(job, tag, device)
        up = model.basecaller.encoder.upsample
        check(
            model.basecaller.stride == job.plan["model_config"]["poly_stride"]
            and up.scale_factor == 2
            and up.batch_first,
            "expected v5 two-position upsample",
        )
        ref = job.scores[job.scores.model.eq(tag)].set_index("read_id")
        for i in range(0, len(job.panel), batch):
            s = slice(i, i + batch)
            for key, frame in batch_tables(
                job, tag, model, job.panel.iloc[s], raw[s], history[s], ref, device
            ):
                tables.setdefault(key, []).append(frame)
            print(tag, i + batch, "/", len(job.panel), flush=True)
        del up, model
    publish(job, tables)

"""Paired in-memory interventions. All frame indices refer to the unmodified read."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
from cohort import NT, check
from interventions import streams
from measures import check_prediction, save_table
from paired import MODELS, restore
from platforms import BACKGROUND
from replay import inputs, status

GAPS = (2, 4, 8, 16, 32, 48, 96)
EXTENSIONS = (*range(24, 193, 24), 240, 288, 336, 384)
POSITIONS = ("quarter", "middle", "three_quarters")
RADIUS = 30
DONOR = 48
GPU = ("p0", "p1", "p2", "p3")


def treatments(stages):
    """Share identical forwards and preserve a matched repeat at each interruption."""
    unique = {}

    def add(stage, kind, where, n):
        """One simulation may feed several output tables."""
        unique.setdefault((kind, where, n), []).append(stage)

    if "p0" in stages:
        for n in GAPS:
            for kind in ("repeat", "background"):
                add("p0", kind, "previous", n)
    if "p1" in stages:
        for pos in POSITIONS:
            for n in (8, 96):
                for kind in ("repeat", "background"):
                    add("p1", kind, pos, n)
    if "p2" in stages:
        for n in EXTENSIONS:
            add("p2", "repeat", "previous", n)
    if "p3" in stages:
        for kind in ("zero", "background"):
            for pos in ("before", "after"):
                add("p3", kind, pos, BACKGROUND)
    return unique


def positions(row, stride):
    """Choose three even interior frames on the longest matched platform."""
    lo, hi = max(json.loads(row.matching_spans), key=lambda x: x[1] - x[0])
    start = row.chunk_start_sample
    first = max(RADIUS, 2 * ((lo - start + 2 * stride - 1) // (2 * stride)))
    last = 2 * (min(row.valid_frames - RADIUS, (hi - start) // stride) // 2)
    check(
        first <= row.cut_frame - DONOR and row.cut_frame <= last,
        "donor outside platform",
    )
    cuts = [first + 2 * round(i * (last - first) / 8) for i in range(1, 4)]
    check(first < cuts[0] < cuts[1] < cuts[2] < last, "ambiguous position probe")
    return dict(
        zip(POSITIONS, cuts, strict=True),
        previous=row.cut_frame,
        before=0,
        after=row.valid_frames,
    )


def alter(natural, heads, rows, spec, stride):
    """Splice normalized [B,W] float32 copies, padding only at the right end."""
    kind, where, n = spec
    size = n * stride
    changed = natural.copy()
    lengths = (rows.chunk_end_sample - rows.chunk_start_sample).to_numpy().copy()
    cuts = np.zeros(len(rows), dtype=int)
    reasons = []
    for i, row in enumerate(rows.itertuples()):
        reason = row.p3_reason
        valid = int(lengths[i])
        if where == "after":
            # Preserve a partial native frame by padding its remaining samples.
            valid = row.valid_frames * stride
        if not reason and valid + size > natural.shape[1]:
            reason = "insufficient_padding"
        reasons.append(reason)
        if reason:
            continue
        cuts[i] = positions(row, stride)[where]
        at = cuts[i] * stride
        if kind == "background":
            start = (heads.shape[1] - size) // 2
            check(start >= 0, "background window too short")
            block = heads[i, start : start + size]
        elif kind == "repeat":
            right = int(row.cut_frame) * stride
            source = natural[i, right - DONOR * stride : right]
            block = np.resize(source, size)
        else:
            check(kind == "zero", "unknown intervention")
            block = 0.0
        changed[i, at : at + size] = block
        changed[i, at + size : valid + size] = natural[i, at:valid]
        lengths[i] = valid + size
    return changed, lengths, cuts, reasons


def measure(base, after, cut, n, unit):
    """Align original frames and keep the inserted mass separate from old-frame loss."""
    g0, r0 = base
    gate, rate = after
    check(0 <= cut <= len(g0) and len(gate) == len(g0) + n, "unpaired frame count")
    block = slice(cut, cut + n)
    kept = np.r_[0:cut, cut + n : len(gate)]
    change = gate[kept] - g0
    mass = gate.sum() - g0.sum()
    direct = unit * np.dot(gate[block], rate[block])
    retained = unit * (np.dot(gate[kept], rate[kept]) - np.dot(g0, r0))
    prediction = unit * np.dot(gate, rate)
    delta = prediction - unit * np.dot(g0, r0)
    check(
        np.isclose(mass, gate[block].sum() + change.sum())
        and np.isclose(delta, direct + retained),
        "unbalanced signal change",
    )

    def mean(values):
        """Empty sides of a boundary intervention have no meaningful average."""
        return values.mean() if len(values) else np.nan

    return dict(
        prediction_nt=prediction,
        delta_nt=delta,
        block_nt=direct,
        retained_delta_nt=retained,
        gate_mass_delta=mass,
        response=mass / n if n else np.nan,
        block_gate=mean(gate[block]),
        original_gate=mean(g0),
        retained_gate_delta=mean(change),
        left_delta=mean(change[:cut]),
        right_delta=mean(change[cut:]),
        far_left_delta=mean(change[: max(0, cut - RADIUS)]),
        far_right_delta=mean(change[cut + RADIUS :]),
        prefix_gate=mean(gate[:cut]),
        suffix_gate=mean(gate[cut + n :]),
    )


def shifted_heads(model, output, native, speed):
    """Crop the translated encoder features back to native length before either TCN."""
    padding = native.feature_padding_mask
    x = output.encoder_features.roll(-BACKGROUND, dims=1).masked_fill(
        padding[..., None], 0.0
    )
    location = model.location_head(x, padding)
    length = model.length_head(
        x, padding, s_local=speed, location_status_logits=location.status_logits
    )
    return SimpleNamespace(location=location, length=length)


def batch(model, tag, rows, natural, heads, frames, ref, plan, stages, device):
    """Keep batch size, s_local and both model checkpoints fixed across all changes."""
    import torch

    stride = plan["model_config"]["poly_stride"]
    hz = plan["settings"]["calibration"]["sample_rate_hz"]
    speed = torch.tensor(rows.s_local.to_numpy(), dtype=torch.float32, device=device)

    def forward(x, lengths):
        """Only a valid prefix is passed to the model."""
        pad = (
            torch.arange(x.shape[1], device=device)[None, :]
            >= torch.tensor(lengths, device=device)[:, None]
        )
        return model.forward_poly(
            torch.from_numpy(x).unsqueeze(1).to(device), pad, s_local=speed
        )

    native = forward(
        natural, (rows.chunk_end_sample - rows.chunk_start_sample).to_numpy()
    )
    counts = rows.valid_frames.to_numpy()
    base = streams(native.length, counts)
    prior = ref.loc[rows.index]
    check_prediction(
        prior.predicted_nt.to_numpy(),
        native.length.length_nt.cpu().numpy(),
        rows[NT].to_numpy(),
        10,
    )
    old_status = status(native)
    check(np.array_equal(old_status, prior.shared_status), "native status drift")
    index = MODELS.index(tag)
    for uid, (g, r) in zip(rows.index, base, strict=True):
        before = frames.get_group(uid)
        check(
            np.allclose(g, before[f"gate_{index}"], rtol=0, atol=0.001)
            and np.allclose(r, before[f"rate_{index}"], rtol=0, atol=0.001),
            "native Gate/Rate drift",
        )
    records = []
    for spec, targets in treatments(stages).items():
        kind, where, n = spec
        x, lengths, cuts, reasons = alter(natural, heads, rows, spec, stride)
        output = forward(x, lengths)
        cases = [(kind, where, n, output)]
        if kind == "zero" and where == "before":
            cases.append(
                ("shift_only", "before", 0, shifted_heads(model, output, native, speed))
            )
        for method, pos, extra, result in cases:
            expected = counts + extra * np.array(
                [not reason for reason in reasons], dtype=int
            )
            obs = streams(result.length, expected)
            calls = status(result)
            preds = result.length.length_nt.cpu().numpy()
            for k, row in enumerate(rows.itertuples()):
                info = dict(
                    read_id=row.Index,
                    model=tag,
                    nominal_length_nt=row.nominal_length_nt,
                    kind=method,
                    position=pos,
                    frames=n,
                    added_frames=extra,
                    duration_ms=n * stride * 1000 / hz,
                    reason=reasons[k],
                    original_status=old_status[k],
                    original_frames=counts[k],
                    original_nt=float(prior.predicted_nt.iloc[k]),
                )
                if not reasons[k]:
                    change = measure(base[k], obs[k], cuts[k], extra, row.nt_per_unit)
                    check(
                        np.isclose(
                            change["prediction_nt"], preds[k], atol=0.001, rtol=1e-5
                        ),
                        "integral drift",
                    )
                    info.update(
                        change,
                        cut_frame=cuts[k],
                        shared_status=calls[k],
                        zero_call=int(calls[k] == "zero_nt"),
                        failure=int(calls[k] == "failure"),
                    )
                records.extend(dict(info, stage=stage) for stage in targets)
    return records


def summarize(df, stage, out):
    """Use paired per-read slopes and paired equal-duration background contrasts."""
    keys = ["model", NT, "position", "kind", "frames"]
    metrics = [
        "duration_ms",
        "block_gate",
        "original_gate",
        "retained_gate_delta",
        "prefix_gate",
        "suffix_gate",
        "left_delta",
        "right_delta",
        "far_left_delta",
        "far_right_delta",
        "block_nt",
        "retained_delta_nt",
        "delta_nt",
        "prediction_nt",
        "response",
        "zero_call",
        "failure",
    ]
    df = df.copy()
    df["supported"] = df.reason.eq("")
    check(not df.duplicated(["read_id", *keys]).any(), "duplicate observations")
    for col in [*metrics, "gate_mass_delta"]:
        if col not in df:
            df[col] = np.nan
    if stage == "p2":
        df = df.sort_values(["model", "read_id", "frames"])
        group = df.groupby(["model", "read_id"])
        step = df.frames - group.frames.shift(fill_value=0)
        df["marginal_gate"] = (
            df.gate_mass_delta - group.gate_mass_delta.shift(fill_value=0)
        ) / step
        df["marginal_nt_per_frame"] = (
            df.delta_nt - group.delta_nt.shift(fill_value=0)
        ) / step
        metrics += ["marginal_gate", "marginal_nt_per_frame"]
    if stage in ("p0", "p1"):
        pair = ["model", NT, "read_id", "position", "frames"]
        bg, poly = [
            df[df.kind.eq(k)].set_index(pair).sort_index()
            for k in ("background", "repeat")
        ]
        check(
            bg.index.equals(poly.index) and bg.reason.equals(poly.reason),
            "background controls differ",
        )
        changes = [
            "block_gate",
            "left_delta",
            "right_delta",
            "far_right_delta",
            "retained_delta_nt",
            "delta_nt",
        ]
        paired = (bg[changes] - poly[changes]).assign(reason=bg.reason).reset_index()
        save_table(paired, out / f"{stage}_paired_reads.tsv")
        by = paired.groupby(["model", NT, "position", "frames"])
        diff = (
            by[changes]
            .mean()
            .join(by.delta_nt.count().rename("paired_n"))
            .reset_index()
        )
        save_table(diff, out / f"{stage}_paired.tsv")
    save_table(df, out / f"{stage}_reads.tsv")
    group = df.groupby(keys)
    result = (
        group[metrics]
        .mean()
        .join(group.size().rename("n"))
        .join(group.supported.sum().rename("supported"))
    )
    result = result.join(
        group.far_right_delta.count().rename("far_right_n")
    ).reset_index()
    save_table(result, out / f"{stage}_summary.tsv")
    print(
        stage,
        result.loc[
            (result[NT] == 150) & result.model.eq("original"),
            [
                "position",
                "kind",
                "frames",
                "block_gate",
                "left_delta",
                "right_delta",
                "delta_nt",
                "supported",
            ],
        ]
        .round(4)
        .to_string(index=False),
    )


def replay(src, receipt, plan, entries, rows, frames, refs, stages, out, device):
    """Reuse the same two frozen models and signal cache across the complete panel."""
    import torch

    width = plan["settings"]["chunk_size_samples"]
    natural, heads = inputs(
        src, entries, rows, width, plan["model_config"]["poly_stride"]
    )
    grouped = frames.groupby("read_id")
    models = [restore(src, tag, receipt, plan, device) for tag in MODELS]
    records = []
    with torch.no_grad():
        for start in range(0, len(rows), plan["batch"]):
            sl = slice(start, start + plan["batch"])
            for tag, model in zip(MODELS, models, strict=True):
                records.extend(
                    batch(
                        model,
                        tag,
                        rows.iloc[sl],
                        natural[sl],
                        heads[sl],
                        grouped,
                        refs[tag],
                        plan,
                        stages,
                        device,
                    )
                )
            print("Replay", sl.stop, "/", len(rows))
    df = pd.DataFrame(records)
    for stage, part in df.groupby("stage"):
        summarize(part, stage, out)

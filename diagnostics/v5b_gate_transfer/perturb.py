"""Within-read duration, true pre-head signal and padding probes."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
from cohort import NT, check
from interventions import streams
from measures import check_prediction, save_table
from platforms import BACKGROUND
from probes import DONOR
from replay import status

GAPS = (8, 32)
EXTENSIONS = (0, 96, 192)
SHIFTS_MS = (-80, -40, -20, -10, -5, 5, 10, 20, 40, 80)
WIDTHS = (12000, 14400, 16800)


def forward(model, x, lengths, speed):
    """Apply only a suffix padding mask to standardized float32 [B,W] raw samples."""
    import torch

    device = speed.device
    check(np.all((lengths > 0) & (lengths <= x.shape[1])), "invalid valid prefix")
    padding = (
        torch.arange(x.shape[1], device=device)[None, :]
        >= torch.tensor(lengths, device=device)[:, None]
    )
    return model.forward_poly(
        torch.from_numpy(x[:, None, :]).to(device), padding, s_local=speed
    )


def native_forward(model, rows, x, ref, device):
    """Anchor the replay to the archived original predictions, status and Gate sum."""
    import torch

    speed = torch.tensor(rows.s_local.to_numpy(), dtype=torch.float32, device=device)
    output = forward(
        model, x, (rows.chunk_end_sample - rows.chunk_start_sample).to_numpy(), speed
    )
    obs = streams(output.length, rows.valid_frames.to_numpy())
    old = ref.loc[rows.index]
    check_prediction(
        old.predicted_nt.to_numpy(),
        output.length.length_nt.cpu().numpy(),
        rows[NT].to_numpy(),
        10,
    )
    check(np.array_equal(status(output), old.shared_status), "native status drift")
    check(
        np.allclose([g.sum() for g, _ in obs], old.gate_sum, atol=0.01, rtol=0),
        "native Gate sum drift",
    )
    check(
        np.allclose(
            [np.dot(g, r) for g, r in obs] * rows.nt_per_unit,
            old.predicted_nt,
            atol=0.01,
            rtol=0,
        ),
        "native integral mismatch",
    )
    return output, obs, speed


def duration(rows, x, heads, stride, gap, extra, kind):
    """Keep the gap fixed. Extend after a 48-frame unmodified platform segment."""
    changed = x.copy()
    lengths = (rows.chunk_end_sample - rows.chunk_start_sample).to_numpy().copy()
    cuts, reasons = [], []
    for k, row in enumerate(rows.itertuples()):
        reason = row.p3_reason
        n = int(lengths[k])
        if not reason and n + (gap + max(EXTENSIONS)) * stride > x.shape[1]:
            reason = "insufficient_padding_for_pair"
        reasons.append(reason)
        if reason:
            cuts.append(0)
            continue
        cut = int(row.cut_frame) - DONOR
        cuts.append(cut)
        a, b = cut * stride, (cut + DONOR) * stride
        donor = x[k, a:b]
        size = gap * stride
        start = (heads.shape[1] - size) // 2
        check(
            0 <= a < b <= n and start >= 0 and size <= len(donor),
            "invalid paired insert",
        )
        insert = (
            heads[k, start : start + size] if kind == "background" else donor[-size:]
        )
        data = np.concatenate(
            (x[k, :a], insert, donor, np.resize(donor, extra * stride), x[k, b:n])
        )
        lengths[k] = len(data)
        changed[k, : len(data)] = data
    return changed, lengths, cuts, reasons


def shift(rows, x, history, offset):
    """Move the start in raw samples, holding the right edge and speed fixed."""
    y = np.zeros_like(x)
    lengths = (rows.chunk_end_sample - rows.chunk_start_sample).to_numpy().copy()
    reasons = []
    for k, row in enumerate(rows.itertuples()):
        n = int(lengths[k])
        reason = ""
        if -offset > min(history.shape[1], row.chunk_start_sample):
            reason = "insufficient_history"
        elif n - offset <= 0:
            reason = "empty_after_crop"
        elif n - offset > x.shape[1]:
            reason = "insufficient_padding"
        reasons.append(reason)
        if reason:
            y[k] = x[k]
        elif offset < 0:
            y[k, :-offset] = history[k, offset:]
            y[k, -offset : n - offset] = x[k, :n]
        else:
            y[k, : n - offset] = x[k, offset:n]
        if not reason:
            lengths[k] = n - offset
    return y, lengths, reasons


def crop_heads(model, output, native, speed, shift_frames):
    """Remove the prefix before both heads, preserving the original per-read masks."""
    padding = native.feature_padding_mask
    x = output.encoder_features[:, shift_frames : shift_frames + padding.shape[1]]
    if x.shape[1] < padding.shape[1]:
        import torch.nn.functional as F

        x = F.pad(x, (0, 0, 0, padding.shape[1] - x.shape[1]))
    x = x.masked_fill(padding[..., None], 0.0)
    location = model.location_head(x, padding)
    length = model.length_head(
        x, padding, s_local=speed, location_status_logits=location.status_logits
    )
    return SimpleNamespace(location=location, length=length)


def panel_tests(model, rows, x, history, heads, plan, stages, native, base, speed):
    """Compare one native batch with its paired interventions at fixed s_local."""
    stride = plan["model_config"]["poly_stride"]
    hz = plan["settings"]["calibration"]["sample_rate_hz"]
    lengths = (rows.chunk_end_sample - rows.chunk_start_sample).to_numpy()
    before = native.length.length_nt.cpu().numpy().astype(float)
    calls = status(native)
    records = []

    def collect(stage, result, valid, reasons, *, cuts=None, **spec):
        """Record failures, invalid treatments and successful predictions separately."""
        obs = streams(result.length, (valid + stride - 1) // stride)
        after = status(result)
        predictions = result.length.length_nt.cpu().numpy().astype(float)
        check(np.isfinite(predictions).all(), "nonfinite predictions")
        for k, row in enumerate(rows.itertuples()):
            rec = dict(
                read_id=row.Index,
                nominal_length_nt=row.nominal_length_nt,
                stage=stage,
                **spec,
                original_nt=before[k],
                original_status=calls[k],
                reason=reasons[k],
            )
            if not reasons[k]:
                gate, rate = obs[k]
                diff = predictions[k] - before[k]
                check(
                    np.isclose(
                        row.nt_per_unit * np.dot(gate, rate),
                        predictions[k],
                        rtol=1e-5,
                        atol=0.001,
                    ),
                    "integral mismatch",
                )
                rec.update(
                    prediction_nt=predictions[k],
                    delta_nt=diff,
                    abs_delta_nt=abs(diff),
                    gt10=int(abs(diff) > 10),
                    shared_status=after[k],
                    status_changed=int(calls[k] != after[k]),
                    zero_call=int(after[k] == "zero_nt"),
                    failure=int(after[k] == "failure"),
                    gate=gate.mean(),
                    gate_change=gate.mean() - base[k][0].mean(),
                    valid_samples=int(valid[k]),
                )
                if cuts is not None:
                    a, b = cuts[k], cuts[k] + spec["gap_frames"]
                    rec.update(
                        cut_frame=a,
                        block_gate=gate[a:b].mean(),
                        block_nt=row.nt_per_unit * np.dot(gate[a:b], rate[a:b]),
                        following_gate=gate[b : b + DONOR].mean(),
                    )
            records.append(rec)

    if "p0" in stages:
        for gap in GAPS:
            for extra in EXTENSIONS:
                for kind in ("background", "repeat"):
                    y, valid, cuts, reasons = duration(
                        rows, x, heads, stride, gap, extra, kind
                    )
                    collect(
                        "p0",
                        forward(model, y, valid, speed),
                        valid,
                        reasons,
                        cuts=cuts,
                        kind=kind,
                        gap_frames=gap,
                        extra_frames=extra,
                        extra_ms=extra * stride * 1000 / hz,
                    )
    if "p2" in stages:
        for ms in SHIFTS_MS:
            offset = round(ms * hz / 1000)
            y, valid, reasons = shift(rows, x, history, offset)
            collect(
                "p2",
                forward(model, y, valid, speed),
                valid,
                reasons,
                shift_ms=ms,
                shift_samples=offset,
                phase_samples=offset % stride,
            )
    if "p5" in stages:
        for width in WIDTHS:
            extra = width - WIDTHS[0]
            padded = np.pad(x, ((0, 0), (0, extra)))
            valid_reasons = [""] * len(rows)
            actual = padded.shape[1]
            unshifted = forward(model, padded, lengths, speed) if extra else native
            collect(
                "p5",
                unshifted,
                lengths,
                valid_reasons,
                kind="padding",
                width_samples=actual,
                prefix_samples=0,
            )
            for n in [BACKGROUND * stride, extra] if extra else [BACKGROUND * stride]:
                for kind in ("zero", "history") if n == extra else ("zero",):
                    check(
                        np.all(lengths + n <= actual) and n % (2 * stride) == 0,
                        "invalid position control",
                    )
                    y = np.zeros_like(padded)
                    y[:, n:] = padded[:, : actual - n]
                    reasons = valid_reasons
                    if kind == "history":
                        check(history.shape[1] >= n, "missing signal history")
                        y[:, :n] = history[:, -n:]
                        reasons = [
                            "insufficient_history" if start < n else ""
                            for start in rows.chunk_start_sample
                        ]
                    result = forward(model, y, lengths + n, speed)
                    cropped = crop_heads(model, result, native, speed, n // stride)
                    collect(
                        "p5",
                        cropped,
                        lengths,
                        reasons,
                        kind=kind + "_crop",
                        width_samples=actual,
                        prefix_samples=n,
                    )
                    if kind == "history":
                        collect(
                            "p5",
                            result,
                            lengths + n,
                            reasons,
                            kind="history_full",
                            width_samples=actual,
                            prefix_samples=n,
                        )
    return records


def paired(df, out):
    """Measure within-read contrasts and the interaction with duration."""
    keys = ["read_id", NT, "gap_frames", "extra_frames"]
    bg, rep = [
        df[df.kind == k].set_index(keys).sort_index() for k in ("background", "repeat")
    ]
    check(
        bg.index.is_unique
        and bg.index.equals(rep.index)
        and bg.reason.equals(rep.reason),
        "unpaired backgrounds",
    )
    part = bg[["reason", "block_gate", "following_gate"]].copy()
    for name in ["block_gate", "following_gate", "prediction_nt"]:
        part[name + "_contrast"] = bg[name] - rep[name]
    metrics = [col for col in part if col != "reason"]
    group = part.groupby(level=keys[:-1])
    check(
        (group.size() == len(EXTENSIONS)).all() and group.reason.nunique().eq(1).all(),
        "unpaired durations",
    )
    for key in metrics:
        part[key + "_change"] = part[key] - group[key].transform("first")
    save_table(part.reset_index(), out / "p0_paired_reads.tsv")
    groups = part.groupby(level=keys[1:])
    result = groups.mean(numeric_only=True).join(
        groups.block_gate.count().rename("paired_n")
    )
    save_table(result.reset_index(), out / "p0_paired.tsv")


def summaries(records, stages, out):
    """Report equal-read means and denominators for each frozen signal treatment."""
    strata = {
        "p0": ["gap_frames", "extra_frames", "kind"],
        "p2": ["shift_ms"],
        "p5": ["width_samples", "prefix_samples", "kind"],
    }
    for stage, keys in strata.items():
        if stage not in stages:
            continue
        df = pd.DataFrame([rec for rec in records if rec["stage"] == stage])
        check(not df.duplicated(["read_id", *keys]).any(), "duplicate treatment")
        metrics = [
            "prediction_nt",
            "delta_nt",
            "abs_delta_nt",
            "gate",
            "gate_change",
            "gt10",
            "status_changed",
            "zero_call",
            "failure",
        ]
        if stage == "p0":
            metrics += ["block_gate", "following_gate", "block_nt"]
        for name in metrics:
            if name not in df:
                df[name] = np.nan
        if stage == "p0":
            paired(df, out)
        save_table(df, out / f"{stage}_reads.tsv")
        groups = df.groupby([NT, *keys])
        summary = (
            groups[metrics]
            .mean()
            .join(groups.size().rename("n"))
            .join(groups.delta_nt.count().rename("supported"))
        )
        summary = summary.join(
            groups.abs_delta_nt.quantile(0.95).rename("p95_abs_delta_nt")
        ).reset_index()
        save_table(summary, out / f"{stage}_summary.tsv")
        print(
            stage,
            summary[summary[NT].eq(150)][
                [
                    *keys,
                    "supported",
                    "delta_nt",
                    "abs_delta_nt",
                    "gt10",
                    "status_changed",
                ]
            ]
            .round(4)
            .to_string(index=False),
        )

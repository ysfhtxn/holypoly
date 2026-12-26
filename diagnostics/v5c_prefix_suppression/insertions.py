"""Paired edits in standardized signal space, always on the 12-sample pair grid."""

import json

import numpy as np
import pandas as pd
from cohort import check
from interventions import streams
from perturb import forward
from repeat_probe import DONOR_FRAMES, decompose
from replay import status

GRID = 6
BLOCK = GRID * DONOR_FRAMES
PREFIX = 24
HIGH = 8
DOSES = (4, HIGH)
METRICS = [
    "native_nt",
    "predicted_nt",
    "delta_nt",
    "inserted_nt",
    "prefix_delta_nt",
    "suffix_delta_nt",
    "fixed_prefix_delta_nt",
    "fixed_prefix_gate_drop",
    "response",
    "status_changed",
    "new_zero",
    "new_failure",
]


def positions(rows, spec):
    """Use a common untouched prefix and three well separated even-frame cuts."""
    check(
        rows.index.equals(spec.index) and spec.supported.all(),
        "unsupported source rows",
    )
    out = []
    for row, item in zip(rows.itertuples(), spec.itertuples(), strict=True):
        n = item.original_samples
        center = int(item.donor_end_sample)
        left, right = max(json.loads(row.matching_spans), key=lambda s: s[1] - s[0])
        lo = 2 * GRID
        start = ((left - row.chunk_start_sample + lo - 1) // lo) * lo
        stop = ((right - row.chunk_start_sample) // lo) * lo
        early = max(PREFIX * GRID, start + lo)
        late = min(n // lo * lo - lo, stop - lo)
        # The same repeated block inserted anywhere within itself can give an
        # identical signal. Move both flanking cuts outside the complete donor.
        move = early <= center - BLOCK - lo and late >= center + lo
        natural = stop - start >= 2 * BLOCK and n > start + 2 * BLOCK
        check(
            start <= center - BLOCK < center <= stop <= n and center % lo == 0,
            "misaligned interior donor",
        )
        midpoint = (
            start + BLOCK + ((stop - start - 2 * BLOCK) // (2 * lo)) * lo
            if natural
            else -1
        )
        out.append(
            dict(
                read_id=row.Index,
                original_samples=n,
                center=center,
                early=early,
                late=late,
                position_ok=move,
                natural_ok=natural,
                natural_cut=midpoint,
            )
        )
    return pd.DataFrame(out).set_index("read_id")


def edit(raw, spec, copies, mode="center", rng=None):
    """Return [B,W] float32, lengths and insertion cuts in samples, keeping padding."""
    y = np.zeros_like(raw)
    lengths = spec.original_samples.to_numpy(copy=True)
    cuts = spec.center.to_numpy(copy=True)
    for i, row in enumerate(spec.itertuples()):
        n = lengths[i]
        c = row.center
        block = raw[i, c - BLOCK : c]
        if mode in ("early", "late"):
            if row.position_ok:
                c = getattr(row, mode)
        elif mode in ("remove", "twin", "synthetic"):
            if not row.natural_ok:
                y[i] = raw[i]
                continue
            c = row.natural_cut
            cuts[i] = c
            if mode == "remove":
                y[i, : n - BLOCK] = np.r_[raw[i, :c], raw[i, c + BLOCK : n]]
                lengths[i] -= BLOCK
            else:
                y[i] = raw[i]
                block = raw[i, c - BLOCK : c]
                if mode == "synthetic":
                    block = surrogate(raw[i, c : c + BLOCK], rng)
                y[i, c : c + BLOCK] = block
            continue
        elif mode not in ("center", "randomized"):
            raise ValueError("unknown insertion")
        extra = copies * BLOCK
        check(
            c % (2 * GRID) == 0
            and PREFIX * GRID <= c < n
            and n + extra <= raw.shape[1],
            "unaligned insertion or insufficient padding",
        )
        inserted = (
            np.tile(block, copies)
            if mode != "randomized"
            else np.concatenate([surrogate(block, rng) for _ in range(copies)])
        )
        y[i, : n + extra] = np.concatenate([raw[i, :c], inserted, raw[i, c:n]])
        lengths[i] += extra
        cuts[i] = c
    return y, lengths, cuts


def surrogate(block, rng):
    """Independently randomize Fourier phases, preserving mean, power and duration."""
    freq = np.fft.rfft(block.astype(float))
    freq[1:-1] *= np.exp(1j * rng.uniform(-np.pi, np.pi, len(freq) - 2))
    return np.fft.irfft(freq, n=len(block)).astype(block.dtype)


def observe(model, raw, lengths, speed):
    """Capture real head predictions and all valid float64 frame contributions."""
    result = forward(model, raw, lengths, speed)
    return unpack(result, (lengths + GRID - 1) // GRID)


def unpack(out, counts):
    """Validate the suffix mask and return a compact readout plus live features."""
    from types import SimpleNamespace

    obs = streams(out.length, counts)
    values = out.length.length_nt.cpu().numpy().astype(float)
    check(np.isfinite(values).all(), "nonfinite probe output")
    return SimpleNamespace(out=out, frames=obs, values=values, calls=status(out))


def comparison(rows, base, changed, cuts, copies, keep=None):
    """Pair original coordinates across the insertion, not across the padded grid."""
    result = []
    for i, row in enumerate(rows.itertuples()):
        if keep is not None and not keep[i]:
            continue
        cut = int(cuts[i]) // GRID
        g, r = base.frames[i]
        a, b = changed.frames[i]
        u = row.nt_per_unit
        extra = copies * DONOR_FRAMES
        parts = decompose((g, r), (a, b), cut, extra, u)
        delta = changed.values[i] - base.values[i]
        check(
            abs(delta - parts["inserted_nt"] - parts["retained_delta_nt"]) < 0.01,
            "insertion mass did not reconstruct prediction",
        )
        result.append(
            dict(
                read_id=row.Index,
                nominal_length_nt=row.nominal_length_nt,
                copies=copies,
                cut_frame=cut,
                valid_frames=len(g),
                native_nt=base.values[i],
                predicted_nt=changed.values[i],
                delta_nt=delta,
                **parts,
                fixed_prefix_delta_nt=u
                * (np.dot(a[:PREFIX], b[:PREFIX]) - np.dot(g[:PREFIX], r[:PREFIX])),
                fixed_prefix_gate_drop=(g[:PREFIX] - a[:PREFIX]).mean(),
                response=delta / (extra * u),
                native_status=base.calls[i],
                new_status=changed.calls[i],
                status_changed=changed.calls[i] != base.calls[i],
                new_zero=changed.calls[i] == "zero_nt",
                new_failure=changed.calls[i] == "failure",
            )
        )
    return pd.DataFrame(result)


def frame_differences(rows, base, changed, cuts, copies):
    """Export only original frames with original sample coordinates and no padding."""
    parts = []
    for i, row in enumerate(rows.itertuples()):
        native, rate = base.frames[i]
        new, new_rate = changed.frames[i]
        cut = cuts[i] // GRID
        j = np.arange(len(native))
        k = j + (j >= cut) * (copies * DONOR_FRAMES)
        start = row.chunk_start_sample + j * GRID
        parts.append(
            pd.DataFrame(
                dict(
                    read_id=row.Index,
                    nominal_length_nt=row.nominal_length_nt,
                    copies=copies,
                    frame=j,
                    changed_frame=k,
                    cut_frame=cut,
                    start_sample=start,
                    end_sample=np.minimum(start + GRID, row.chunk_end_sample),
                    native_gate=native,
                    changed_gate=new[k],
                    gate_drop=native - new[k],
                    delta_nt=row.nt_per_unit * (new[k] * new_rate[k] - native * rate),
                )
            )
        )
    return pd.concat(parts, ignore_index=True)


def with_margins(df, keys):
    """Add a per-read 4→8 copy response using the same clipped local speed."""
    df = df.sort_values([*keys, "copies"]).copy()
    groups = df.groupby(keys, sort=False)
    check(
        groups.size().eq(2).all()
        and not df.duplicated([*keys, "copies"]).any()
        and set(df.copies) == set(DOSES),
        "incomplete paired doses",
    )
    df["marginal_response"] = df.response.where(
        df.copies.eq(DOSES[0]), 2 * df.response - groups.response.shift()
    )
    df["step_delta_nt"] = groups.predicted_nt.diff().fillna(df.delta_nt)
    df["decreased"] = df.step_delta_nt.lt(0)
    df["lost_gt10"] = df.step_delta_nt.lt(-10)
    return df

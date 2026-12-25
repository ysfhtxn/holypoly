"""Fixed-width background experiments and synthetic duration stress tests."""

import json

import numpy as np
import pandas as pd
from cohort import NT, check
from curves import frame_ms, summarize
from encoder_trace import BLOCK, PREFIX
from layer_patch import measure, paired
from measures import save_table
from perturb import crop_heads, forward

TARGETS = (150, 200, 250, 300, 400, 500)
DONOR_FRAMES = 48


def arrange(x, lengths, history, left):
    """Reuse a fixed context on either side, sourcing the suffix from history."""
    check(
        0 <= left <= PREFIX
        and history.shape == (len(x), PREFIX)
        and np.all(lengths + PREFIX <= x.shape[1]),
        "invalid fixed-width context",
    )
    right = PREFIX - left
    y = np.zeros_like(x)
    for i, n in enumerate(lengths):
        y[i, :left] = history[i, right:]
        y[i, left : left + n] = x[i, :n]
        y[i, left + n : left + n + right] = history[i, :right]
    return y, lengths + PREFIX


def backgrounds(history, rng):
    """Preserve either the distribution or the first two sample moments."""
    check(len(history) > 1, "donor control needs two different reads")
    noise = rng.standard_normal(history.shape)
    noise = (noise - noise.mean(axis=1, keepdims=True)) / noise.std(
        axis=1, keepdims=True
    )
    noise = noise * history.std(axis=1, keepdims=True) + history.mean(
        axis=1, keepdims=True
    )
    return dict(
        shuffled=np.stack([rng.permutation(v) for v in history]),
        gaussian=noise.astype(history.dtype),
        other_read=np.roll(history, 1, axis=0),
    )


def context_tests(model, rows, x, h, plan, speed, native, base, real, stages, rng):
    """Keep the candidate samples and head mask identical for P0 and P1."""
    lengths = (rows.chunk_end_sample - rows.chunk_start_sample).to_numpy()
    stride = plan["model_config"]["poly_stride"]

    def run(history, left):
        """Shift only by multiples of the pre-upsampling stride."""
        check(left % (2 * stride) == 0, "misaligned context")
        y, n = arrange(x, lengths, history, left)
        output = forward(model, y, n, speed)
        return measure(
            rows, crop_heads(model, output, native, speed, left // stride), plan
        )

    def record(value, kind, left, ref):
        """Contrast against both native and equally positioned zero context."""
        return paired(rows, base, value).assign(
            background=kind,
            left_samples=left,
            right_samples=PREFIX - left,
            left_ms=left * frame_ms(plan) / stride,
            delta_vs_zero_nt=value["nt"] - ref["nt"],
            abs_delta_vs_zero_nt=np.abs(value["nt"] - ref["nt"]),
        )

    zero = np.zeros_like(h)
    baseline = run(zero, PREFIX)
    p0, p1 = [], []
    if "p0" in stages:
        for left in range(0, PREFIX + 1, BLOCK):
            z = baseline if left == PREFIX else run(zero, left)
            v = real if left == PREFIX else run(h, left)
            p0.extend([record(z, "zero", left, z), record(v, "real", left, z)])
    if "p1" in stages:
        options = {"real": real, "zero": baseline}
        for kind, context in backgrounds(h, rng).items():
            options[kind] = run(context, PREFIX)
        for kind, value in options.items():
            p1.append(
                record(value, kind, PREFIX, baseline).assign(
                    donor_id=np.roll(rows.index.to_numpy(), 1)
                    if kind == "other_read"
                    else "",
                    delta_vs_real_nt=value["nt"] - real["nt"],
                )
            )
    return p0, p1


def extension_plan(rows, plan):
    """Use an interior 48-frame donor and target raw duration."""
    stride = plan["model_config"]["poly_stride"]
    width = plan["settings"]["chunk_size_samples"]
    phase = 2 * stride
    block = DONOR_FRAMES * stride
    records = []
    for row in rows.itertuples():
        start = row.chunk_start_sample
        n = row.chunk_end_sample - start
        spans = json.loads(row.matching_spans)
        cut = None
        if spans:
            left, right = max(spans, key=lambda t: t[1] - t[0])
            check(
                start <= left < right <= row.chunk_end_sample,
                "invalid candidate platform",
            )
            lo = max(30 * stride, left - start)
            hi = min(n - 30 * stride, right - start)
            lo = ((lo + phase - 1) // phase) * phase
            hi = (hi // phase) * phase
            if hi - lo >= block:
                cut = lo + block + phase * ((hi - lo - block) // (2 * phase))
        for target in TARGETS:
            extra = int(round((target * row.s_local - n) / phase)) * phase
            reason = ""
            if cut is None:
                reason = "no_interior_donor"
            elif extra <= 0:
                reason = "already_at_or_above_target"
            elif n + extra > width:
                reason = "insufficient_padding"
            records.append(
                dict(
                    read_id=row.Index,
                    nominal_length_nt=row.nominal_length_nt,
                    label_source=row.label_source,
                    s_local=row.s_local,
                    target_equiv_nt=target,
                    original_samples=n,
                    donor_end_sample=cut,
                    added_samples=extra if not reason else 0,
                    original_equiv_nt=n / row.s_local,
                    actual_equiv_nt=(n + extra) / row.s_local if not reason else np.nan,
                    supported=not reason,
                    reason=reason,
                )
            )
    df = pd.DataFrame(records)
    df["common"] = df.groupby("read_id").supported.transform("all")
    return df


def extend_signal(x, spec, stride):
    """Tile a matched internal block and preserve the complete original suffix."""
    y = x.copy()
    lengths = spec.original_samples.to_numpy(copy=True)
    block = DONOR_FRAMES * stride
    for i, row in enumerate(spec.itertuples()):
        if not row.supported:
            continue
        cut = int(row.donor_end_sample)
        n = lengths[i]
        extra = row.added_samples
        check(
            block <= cut <= n and extra > 0 and n + extra <= x.shape[1],
            "invalid donor or length",
        )
        y[i, cut : cut + extra] = np.resize(x[i, cut - block : cut], extra)
        y[i, cut + extra : n + extra] = x[i, cut:n]
        lengths[i] += extra
    return y, lengths


def extension_tests(model, rows, x, speed, base, plan, spec):
    """Retain unsupported rows but never score their unmodified batch fillers."""
    stride = plan["model_config"]["poly_stride"]
    tables = []
    for target in TARGETS:
        data = (
            spec[spec.target_equiv_nt == target]
            .set_index("read_id")
            .loc[rows.index]
            .copy()
        )
        data["native_nt"] = base["nt"]
        data["native_status"] = base["status"]
        data["native_effective_ms"] = base["effective_ms"]
        supported = data.supported
        if supported.any():
            y, lengths = extend_signal(x, data, stride)
            shifted = forward(model, y, lengths, speed)
            changed = measure(
                rows.assign(valid_frames=(lengths + stride - 1) // stride),
                shifted,
                plan,
            )
            for key, value in changed.items():
                data[key] = pd.Series(value, index=rows.index).where(supported)
            data["status_changed"] = (
                (data.status != data.native_status).astype(float).where(supported)
            )
            data["delta_nt"] = data.nt - data.native_nt
            data["delta_effective_ms"] = data.effective_ms - data.native_effective_ms
            data["response"] = data.delta_nt / (
                data.added_samples.where(supported) / data.s_local
            )
        tables.append(data.reset_index())
    return tables


def extension_tables(parts, out):
    """Report native support and a fixed common cohort across the entire grid."""
    data = pd.concat(parts, ignore_index=True)
    check(
        not data.duplicated(["read_id", "target_equiv_nt"]).any()
        and data.groupby("read_id").size().eq(len(TARGETS)).all(),
        "missing extension record",
    )
    save_table(data, out / "p4_reads.tsv")
    counts = data.groupby([NT, "target_equiv_nt", "reason"], dropna=False).size()
    save_table(counts.rename("n").reset_index(), out / "p4_support.tsv")
    fields = [
        "original_equiv_nt",
        "actual_equiv_nt",
        "native_nt",
        "nt",
        "delta_nt",
        "native_effective_ms",
        "effective_ms",
        "delta_effective_ms",
        "response",
        "status_changed",
    ]
    result = []
    for label, mask in (("supported", data.supported), ("common", data.common)):
        subset = data[mask]
        if subset.empty:
            continue
        for df in (subset, subset.assign(**{NT: "all"})):
            result.append(
                summarize(df, [NT, "target_equiv_nt"], fields).assign(cohort=label)
            )
    check(result, "no valid extension test")
    save_table(pd.concat(result, ignore_index=True), out / "p4_summary.tsv")

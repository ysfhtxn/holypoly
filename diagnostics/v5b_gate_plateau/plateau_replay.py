"""Share native batches, prefix probes and activation snapshots across P1-P4."""

import numpy as np
import pandas as pd
from cohort import NT, check
from curves import gate_position, paired_signal, positions, summarize
from encoder_trace import PREFIX, capture
from layer_patch import measure, paired, patch_series, pretrained_model, save_comparison
from measures import save_table
from paired import cached_chunks, restore
from perturb import crop_heads, forward, native_forward, shift

GPU = ("p1", "p2", "p3", "p4")


def inputs(src, entries, rows, panel, width):
    """Separate history from standardized [B,width] padded candidate arrays."""
    starts = rows.copy()
    starts.loc[panel, "chunk_start_sample"] -= PREFIX
    raw = cached_chunks(src, entries, starts, width + PREFIX)
    ids = rows.index.get_indexer(panel)
    check((ids >= 0).all(), "panel read absent")
    history = raw[ids, :PREFIX].copy()
    raw[ids, :width] = raw[ids, PREFIX:]
    return raw[:, :width].copy(), history


def extend(model, rows, x, history, k, plan, speed, native, record=False):
    """Extend on the left by k raw samples, cropping back before both heads."""
    y, lengths, reasons = shift(rows, x, history, -k)
    check(not any(reasons), "insufficient history or padding")
    with capture(model, record) as layers:
        result = forward(model, y, lengths, speed)
    offset = k // plan["model_config"]["poly_stride"]
    cropped = crop_heads(model, result, native, speed, offset)
    return measure(rows, cropped, plan), layers


def sweep(model, rows, x, history, plan, speed, native, base, real, step):
    """Keep the right edge fixed. Contrast real and zero prefixes of equal width."""
    results = []
    for k in range(step, PREFIX + 1, step):
        actual = (
            real
            if k == PREFIX
            else extend(model, rows, x, history, k, plan, speed, native)[0]
        )
        zero = extend(model, rows, x, np.zeros_like(history), k, plan, speed, native)[0]
        df = paired(rows, base, actual)
        results.append(
            df.assign(
                prefix_samples=k,
                prefix_ms=k * 1000 / plan["settings"]["calibration"]["sample_rate_hz"],
                zero_prefix_nt=zero["nt"],
                zero_prefix_status=zero["status"],
                zero_prefix_gate=zero["gate"],
                zero_prefix_effective_ms=zero["effective_ms"],
                delta_vs_zero_nt=actual["nt"] - zero["nt"],
                abs_delta_vs_zero_nt=np.abs(actual["nt"] - zero["nt"]),
                decrease_gt10=df.delta_nt < -10,
                increase_gt10=df.delta_nt > 10,
            )
        )
    return pd.concat(results, ignore_index=True)


def crossings(parts, out):
    """Keep no-crossing reads and report first sampled changes."""
    data = pd.concat(parts).sort_values("prefix_ms")
    keys = ["read_id", NT, "duration_band", "label_source"]
    results = data.drop_duplicates("read_id").set_index(keys)[
        ["native_nt", "native_status"]
    ]
    for key, test in [
        ("first_abs_gt10_ms", data.abs_delta_nt > 10),
        ("first_abs_vs_zero_gt10_ms", data.abs_delta_vs_zero_nt > 10),
    ]:
        results[key] = data[test].groupby(keys).prefix_ms.min()
    results["crossed"] = results.first_abs_gt10_ms.notna()
    results["crossed_vs_zero"] = results.first_abs_vs_zero_gt10_ms.notna()
    save_table(results.reset_index(), out / "p4_crossings.tsv")


def batch_probes(
    model, other, rows, x, h, plan, stages, step, ref, target, baseline, results
):
    """Use the same frozen native reference in every intervention on this batch."""
    active = h is not None
    trace = active and "p2" in stages
    with capture(model, trace) as before:
        native, frames, speed = native_forward(model, rows, x, ref, x_device(model))
    if "p1" in stages:
        for row, (gate, _) in zip(rows.itertuples(), frames, strict=True):
            if row.Index in target:
                record, profile = gate_position(row, gate, plan)
                results["p1"].append(record)
                results["bins"].extend(profile)
    if not active and other is None:
        return
    base = measure(rows, native, plan)
    if active:
        real, after = extend(model, rows, x, h, PREFIX, plan, speed, native, trace)
        archived = baseline.loc[rows.index]
        check(
            np.allclose(real["nt"], archived.cropped_nt, atol=0.01, rtol=0)
            and np.array_equal(real["status"], archived.cropped_status),
            "replayed real prefix differs from the boundary audit",
        )
        if trace:
            results["p2"].append(
                patch_series(
                    model, rows, plan, speed, native, base, real, before, after
                )
            )
            after.clear()
            before.clear()
        if "p4" in stages:
            results["p4"].append(
                sweep(model, rows, x, h, plan, speed, native, base, real, step)
            )
    if other is not None:
        lengths = (rows.chunk_end_sample - rows.chunk_start_sample).to_numpy()
        initial = forward(other, x, lengths, speed)
        pre = measure(rows, initial, plan)
        keep = rows.index.isin(target)
        if keep.any():
            df = paired(rows, base, pre)
            results["p3_native"].append(df.loc[keep])
        if active:
            pre_shift, _ = extend(other, rows, x, h, PREFIX, plan, speed, initial)
            for arm, a, b in [("tuned", base, real), ("pretrained", pre, pre_shift)]:
                results["p3"].append(paired(rows, a, b).assign(encoder=arm))


def x_device(model):
    """Use the mapped device of the frozen weights, also supporting synthetic tests."""
    return next(model.parameters()).device


def publish(results, stages, target, panel, out):
    """Check read counts, then write stage-specific paired summaries."""
    if "p1" in stages:
        check(len(results["p1"]) == len(target), "incomplete onset cohort")
        positions(results["p1"], results["bins"], out)
    for stage in ("p2", "p3", "p4"):
        if stage in stages:
            ids = pd.concat(results[stage]).read_id.unique()
            check(set(ids) == set(panel), "incomplete intervention panel")
    if "p2" in stages:
        save_comparison(
            results["p2"],
            "p2",
            ["depth", "layer", "patch"],
            ["unpatched_abs_delta_nt", "recovery_nt", "recovery_ms"],
            out,
        )
    if "p3" in stages:
        data = pd.concat(results["p3_native"], ignore_index=True)
        check(
            set(data.read_id) == set(target) and data.read_id.is_unique,
            "incomplete encoder comparison",
        )
        save_table(data, out / "p3_native_reads.tsv")
        fields = [
            "native_nt",
            "nt",
            "native_effective_ms",
            "effective_ms",
            "native_gate",
            "gate",
            "status_changed",
        ]
        save_table(
            summarize(data, [NT, "duration_band"], fields),
            out / "p3_native_summary.tsv",
        )
        save_comparison(results["p3"], "p3", ["encoder"], [], out)
    if "p4" in stages:
        save_comparison(
            results["p4"],
            "p4",
            ["prefix_samples", "prefix_ms"],
            [
                "zero_prefix_nt",
                "zero_prefix_gate",
                "delta_vs_zero_nt",
                "abs_delta_vs_zero_nt",
                "decrease_gt10",
                "increase_gt10",
            ],
            out,
        )
        crossings(results["p4"], out)


def run_batches(
    frozen, group, target, baseline, plan, stages, step, files, out, device
):
    """Verify the cache once. CPU-only matched signal analysis needs no model."""
    src, receipt, entries, ref, rows = frozen
    panel = baseline.index
    width = plan["settings"]["chunk_size_samples"]
    x, h = inputs(src, entries, rows, panel, width)
    if "p5" in stages:
        paired_signal(group, rows, x, plan, out)
    if not set(stages).intersection(GPU):
        return
    import torch

    model = restore(src, "original", receipt, plan, device)
    other = pretrained_model(files, model, plan, device) if files else None
    size = plan["batch"]
    results = {key: [] for key in ("p1", "bins", "p2", "p3", "p3_native", "p4")}
    with torch.no_grad():
        for start in range(0, len(rows), size):
            batch = rows.iloc[start : start + size]
            active = batch.index.isin(panel)
            check(active.all() or not active.any(), "mixed intervention batch")
            if not active.any() and not batch.index.isin(target).any():
                continue
            history = h[panel.get_indexer(batch.index)] if active.all() else None
            batch_probes(
                model,
                other,
                batch,
                x[start : start + size],
                history,
                plan,
                stages,
                step,
                ref,
                target,
                baseline,
                results,
            )
            if start % (10 * size) == 0 or start + size >= len(rows):
                print("Replay", min(start + size, len(rows)), "/", len(rows))
    publish(results, stages, target, panel, out)

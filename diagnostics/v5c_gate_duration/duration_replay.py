"""Fixed-duration content, sliding-window and right-padding probes."""

import json

import numpy as np
import pandas as pd
import torch
from cohort import NT, check
from curves import summarize
from insertions import GRID, observe
from measures import save_table
from replay import inputs
from window_metrics import ID, publish
from window_replay import restore

PAIR = 2 * GRID
SIZE = 48 * GRID
STEP = SIZE // 2
EXTRA = (0, 192, 384, 768, 1152, 1536, 1920, 2304, 3072)
COMMON = [
    "delta_nt",
    "abs_delta_nt",
    "shift_gt10",
    "status_changed",
    "new_zero",
    "new_failure",
]
METRICS = [
    *COMMON,
    "prefix_nt",
    "inside_nt",
    "suffix_nt",
    "outside_nt",
    "abs_outside_nt",
    "outside_share",
    "inside_gate_change",
    "outside_gate_change",
]


def design(panel, width):
    """Plan adjacent, nonoverlapping provisional Poly windows and a full sweep."""
    records = []
    for row in panel.itertuples():
        n = row.original_samples
        left, right = max(json.loads(row.matching_spans), key=lambda s: s[1] - s[0])
        low = ((left - row.chunk_start_sample + PAIR - 1) // PAIR) * PAIR
        high = ((right - row.chunk_start_sample) // PAIR) * PAIR
        target = ((low + high) // (2 * PAIR)) * PAIR
        compact = ((n + PAIR - 1) // PAIR) * PAIR
        check(
            0 <= low <= target - SIZE
            and target + SIZE <= high <= n
            and compact + max(EXTRA) <= width
            and n == row.chunk_end_sample - row.chunk_start_sample,
            "insufficient platform or right margin",
        )
        last = (n - SIZE) // PAIR * PAIR
        cuts = tuple(range(0, last, STEP)) + (last,)
        records.append(
            dict(read_id=row.Index, target=target, windows=cuts, compact=compact)
        )
    return pd.DataFrame(records).set_index(ID)


def donors(x, heads, target, seed):
    """Use identical shuffled Poly samples for the two models, with fixed seed."""
    poly = np.stack([row[j - SIZE : j] for row, j in zip(x, target, strict=True)])
    rng = np.random.default_rng(seed)
    shuffled = np.stack([rng.permutation(part) for part in poly])
    return dict(poly=poly, background=heads[:, :SIZE], shuffled=shuffled)


def outcome(row, before, after, old_status, status):
    """Keep status transitions separate from the continuous regression output."""
    return dict(
        read_id=row.Index,
        nominal_length_nt=getattr(row, NT),
        native_nt=before,
        predicted_nt=after,
        delta_nt=after - before,
        abs_delta_nt=abs(after - before),
        shift_gt10=abs(after - before) > 10,
        native_status=old_status,
        new_status=status,
        status_changed=status != old_status,
        new_zero=status == "zero_nt",
        new_failure=status == "failure",
    )


def effect(row, base, i, changed, j, cut, frames):
    """Allocate signed nt and absolute frame changes to disjoint valid regions."""
    a, r = base.frames[i]
    b, s = changed.frames[j]
    lo, hi = cut // GRID, (cut + SIZE) // GRID
    check(
        cut % PAIR == 0
        and cut + SIZE <= row.original_samples
        and len(a) == len(b) == row.valid_frames,
        "invalid sliding coordinates",
    )
    diff = (b * s - a * r) * row.nt_per_unit
    idx = np.arange(len(a))
    inside = (idx >= lo) & (idx < hi)
    rec = outcome(
        row, base.values[i], changed.values[j], base.calls[i], changed.calls[j]
    )
    check(abs(diff.sum() - rec["delta_nt"]) < 0.01, "edited Gate integral drift")
    magnitude = abs(diff).sum()
    outside = abs(diff[~inside]).sum()
    start = row.chunk_start_sample + cut
    rec.update(
        edit_start_sample=start,
        edit_end_sample=start + SIZE,
        prefix_nt=diff[:lo].sum(),
        inside_nt=diff[inside].sum(),
        suffix_nt=diff[hi:].sum(),
        outside_nt=diff[~inside].sum(),
        abs_outside_nt=outside,
        outside_share=outside / magnitude if magnitude > 0.01 else np.nan,
        inside_gate_change=(b - a)[inside].mean(),
        outside_gate_change=(b - a)[~inside].mean(),
    )
    if frames is not None:
        left = row.chunk_start_sample + idx * GRID
        frames.append(
            pd.DataFrame(
                dict(
                    read_id=row.Index,
                    edit_start_sample=start,
                    frame=idx,
                    start_sample=left,
                    end_sample=np.minimum(left + GRID, row.chunk_end_sample),
                    inside=inside,
                    native_gate=a,
                    edited_gate=b,
                    delta_nt=diff,
                )
            )
        )
    return rec


def content(model, rows, x, heads, speed, base, seed):
    """P1. Keep speed and duration fixed for all donors at the same position."""
    target = rows.target.to_numpy()
    for condition, blocks in donors(x, heads, target, seed).items():
        y = x.copy()
        for i, cut in enumerate(target):
            y[i, cut : cut + SIZE] = blocks[i]
        after = observe(model, y, rows.original_samples.to_numpy(), speed)
        records = []
        for i, row in enumerate(rows.itertuples()):
            result = effect(row, base, i, after, i, row.target, None)
            donor = (
                row.head_start_sample
                if condition == "background"
                else row.chunk_start_sample + row.target - SIZE
            )
            records.append(
                dict(**result, condition=condition, donor_start_sample=donor)
            )
        yield pd.DataFrame(records)


def sweep(model, rows, x, heads, speed, base, tag, handle):
    """P2. Batch overlapping windows and stream every valid Gate frame to gzip."""
    specs = list(rows.itertuples())
    edits = [(i, cut) for i, row in enumerate(specs) for cut in row.windows]
    records = []
    frames = []
    for start in range(0, len(edits), len(rows)):
        block = edits[start : start + len(rows)]
        indices = [i for i, _ in block]
        # Preserve the native batch shape. Ignore unedited filler rows.
        indices.extend(range(len(rows) - len(block)))
        y = x[indices]
        for j, (i, cut) in enumerate(block):
            y[j, cut : cut + SIZE] = heads[i, :SIZE]
        after = observe(
            model, y, rows.original_samples.to_numpy()[indices], speed[indices]
        )
        for j, (i, cut) in enumerate(block):
            row = specs[i]
            rec = effect(row, base, i, after, j, cut, frames)
            records.append(
                dict(**rec, model=tag, position=(cut + SIZE / 2) / row.original_samples)
            )
    data = pd.concat(frames, ignore_index=True).assign(model=tag)
    data.to_csv(handle, sep="\t", index=False, header=handle.tell() == 0)
    return pd.DataFrame(records)


def padding(model, rows, x, speed, base):
    """P4. Compare every single read to its full-width singleton, controlling batch."""
    for i, row in enumerate(rows.itertuples()):
        n = np.array([row.original_samples])
        sample, local = x[i : i + 1], speed[i : i + 1]
        ref = observe(model, sample, n, local)
        for extra in EXTRA:
            width = row.compact + extra
            after = observe(model, sample[:, :width], n, local)
            rec = outcome(
                row, ref.values[0], after.values[0], ref.calls[0], after.calls[0]
            )
            rec.update(
                extra_samples=extra,
                padding_samples=width - n[0],
                width=width,
                batch_nt=base.values[i],
                batch_abs_delta_nt=abs(ref.values[0] - base.values[i]),
                batch_status_changed=ref.calls[0] != base.calls[i],
                abs_gate_change=abs(after.frames[0][0] - ref.frames[0][0]).mean(),
            )
            yield rec


def margins(out, df):
    """Find the first stable margin that stays stable at all larger tested widths."""
    keys = ["model", ID]
    df = df.sort_values([*keys, "extra_samples"])
    check(
        not df.duplicated([*keys, "extra_samples"]).any()
        and df.groupby(keys).size().eq(len(EXTRA)).all(),
        "missing padding controls",
    )
    for tol in (1, 10):
        good = df.abs_delta_nt.le(tol) & ~df.status_changed
        df[f"stable_{tol}"] = (
            good.iloc[::-1].groupby([df.model, df.read_id]).cummin().reindex(df.index)
        )
    publish(
        out,
        "p4",
        df,
        ["model", "extra_samples"],
        [
            *COMMON,
            "abs_gate_change",
            "batch_abs_delta_nt",
            "batch_status_changed",
            "stable_1",
            "stable_10",
            "padding_samples",
        ],
    )
    results = df[keys + [NT]].drop_duplicates().set_index(keys)
    for tol in (1, 10):
        good = df[df[f"stable_{tol}"]]
        results[f"min_padding_{tol}nt"] = good.groupby(keys).padding_samples.min()
    save_table(results.reset_index(), out / "p4_minima.tsv")


def sliding_tables(out, data):
    """Give each read equal weight even when it has more sliding windows."""
    keys = ["model", ID, NT]
    check(not data.duplicated([*keys, "edit_start_sample"]).any(), "duplicate edit")
    save_table(data, out / "p2_windows.tsv")
    readings = summarize(data, keys, METRICS).rename(columns={"n": "windows"})
    peaks = data.groupby(keys).abs_delta_nt.max().rename("max_abs_delta_nt")
    readings = readings.join(peaks, on=keys)
    publish(out, "p2", readings, ["model"], [*METRICS, "max_abs_delta_nt", "windows"])
    region = np.minimum((data.position * 5).astype(int), 4)
    bins = summarize(data.assign(region=region), [*keys, "region"], METRICS)
    save_table(
        summarize(bins, ["model", "region"], METRICS), out / "p2_by_position.tsv"
    )


@torch.no_grad()
def replay(job, device):
    """Load one signal cache and replay only the two frozen tuned endpoints."""
    import gzip
    from contextlib import nullcontext

    width = job.plan["settings"]["chunk_size_samples"]
    x, heads = inputs(job.src, job.entries, job.panel, width, GRID)
    check(
        np.isfinite(x).all()
        and np.isfinite(heads).all()
        and (heads[:, :SIZE].std(axis=1) > 0).all(),
        "missing signal or background",
    )
    batch = job.plan["batch"]
    panel = job.panel.join(job.design)
    results = {stage: [] for stage in job.stages}
    out = job.out
    with (
        gzip.open(out / "p2_frames.tsv.gz", "xt", compresslevel=2)
        if "p2" in results
        else nullcontext()
    ) as handle:
        for tag, mode in job.arms:
            model = restore(job, tag, mode, device)
            check(
                model.basecaller.stride == GRID
                and model.basecaller.encoder.upsample.scale_factor == 2,
                "different model grid",
            )
            for start in range(0, len(panel), batch):
                sl = slice(start, start + batch)
                rows = panel.iloc[sl]
                speed = torch.tensor(
                    rows.s_local.to_numpy(), device=device, dtype=torch.float32
                )
                base = observe(model, x[sl], rows.original_samples.to_numpy(), speed)
                ref = job.full.loc[rows.index]
                check(
                    np.allclose(base.values, ref[tag + "_nt"], atol=0.01, rtol=0)
                    and np.array_equal(base.calls, ref[tag + "_status"])
                    and np.allclose(
                        [g.sum() for g, _ in base.frames],
                        ref[tag + "_gate_frames"],
                        atol=0.01,
                        rtol=0,
                    ),
                    f"{tag} native replay drift",
                )
                if "p1" in results:
                    for data in content(
                        model,
                        rows,
                        x[sl],
                        heads[sl],
                        speed,
                        base,
                        job.shuffle_seed + start,
                    ):
                        results["p1"].append(data.assign(model=tag))
                if "p2" in results:
                    results["p2"].append(
                        sweep(model, rows, x[sl], heads[sl], speed, base, tag, handle)
                    )
                if "p4" in results:
                    records = list(padding(model, rows, x[sl], speed, base))
                    results["p4"].append(pd.DataFrame(records).assign(model=tag))
                print(tag, start + len(rows), "/", len(panel))
            del model
    count = len(job.arms) * len(panel)
    if "p1" in results:
        data = pd.concat(results["p1"], ignore_index=True)
        check(len(data) == 3 * count, "incomplete donors")
        publish(out, "p1", data, ["model", "condition"], METRICS)
        paired = data.pivot(
            index=["model", ID, NT], columns="condition", values="predicted_nt"
        )
        for key in ("shuffled", "background"):
            paired[key + "_minus_poly_nt"] = paired[key] - paired.poly
        save_table(paired.reset_index(), out / "p1_contrasts.tsv")
    if "p2" in results:
        data = pd.concat(results["p2"], ignore_index=True)
        check(
            len(data) == len(job.arms) * sum(map(len, panel.windows)),
            "incomplete sweep",
        )
        sliding_tables(out, data)
    if "p4" in results:
        data = pd.concat(results["p4"], ignore_index=True)
        check(len(data) == count * len(EXTRA), "incomplete padding")
        margins(out, data)

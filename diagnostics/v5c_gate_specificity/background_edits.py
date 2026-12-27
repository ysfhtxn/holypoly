"""Frozen interventions on matched real reference-head and candidate chunks."""

import numpy as np
import pandas as pd
import torch
from cohort import NT, check
from insertions import GRID, observe, unpack
from perturb import crop_heads
from platforms import BACKGROUND
from replay import inputs
from window_metrics import ARM, ID, publish
from window_replay import restore

SIZE = BACKGROUND * GRID
LAYOUTS = {"left": SIZE, "both": SIZE // 2, "right": 0}
PERCENT = (0, 25, 50, 75, 100)
COMMON = [
    "native_nt",
    "predicted_nt",
    "delta_nt",
    "abs_delta_nt",
    "shift_gt10",
    "gate_change",
    "status_changed",
    "new_zero",
    "new_failure",
]
GROUPS = dict(p0=["condition"], p1=["layout"], p2=["replace_from", "replaced_pct"])
FIELDS = dict(
    p0=["width", "padding_samples"],
    p1=[
        "background_nt",
        "retained_delta_nt",
        "candidate_only_delta_nt",
        "background_response",
        "net_response",
    ],
    p2=[
        "loss_nt",
        "region_change_nt",
        "other_change_nt",
        "region_gate",
        "gate_removed",
        "loss_per_equivalent_nt",
        "increased",
    ],
)


def flank(x, n, head, left):
    """Place the same real donor around each unchanged candidate in float32 [B,W]."""
    check(
        head.shape == (len(x), SIZE)
        and left % (2 * GRID) == 0
        and 0 <= left <= SIZE
        and np.all(n + SIZE <= x.shape[1]),
        "invalid flanking signal",
    )
    y = np.zeros_like(x)
    for i, count in enumerate(n):
        y[i, :left] = head[i, :left]
        y[i, left : left + count] = x[i, :count]
        y[i, left + count : count + SIZE] = head[i, left:]
    return y


def substitute(x, head, starts, side, pct):
    """Replace a nested subwindow without changing total duration, speed or phase."""
    size = SIZE * pct // 100
    check(
        pct in PERCENT
        and side in ("left", "right")
        and size % (2 * GRID) == 0
        and head.shape == (len(x), SIZE),
        "invalid replacement",
    )
    off = 0 if side == "left" else SIZE - size
    y = x.copy()
    for i, start in enumerate(starts):
        y[i, start + off : start + off + size] = head[i, off : off + size]
    return y, starts + off, size


def paired(rows, base, current, shift=0):
    """Compare gate on corresponding original frames, including a partial last frame."""
    delta = current.values - base.values
    changes = []
    for (g, _), (v, _) in zip(base.frames, current.frames, strict=True):
        changes.append((v[shift : shift + len(g)] - g).mean())
    return pd.DataFrame(
        dict(
            read_id=rows.index,
            nominal_length_nt=rows[NT].to_numpy(),
            native_nt=base.values,
            predicted_nt=current.values,
            delta_nt=delta,
            abs_delta_nt=abs(delta),
            shift_gt10=abs(delta) > 10,
            gate_change=changes,
            native_status=base.calls,
            new_status=current.calls,
            status_changed=base.calls != current.calls,
            new_zero=current.calls == "zero_nt",
            new_failure=current.calls == "failure",
        )
    )


def padding(model, rows, x, head, base, speed, right, cropped):
    """Vary width and masked values, then expose the donor only to the encoder."""
    n = rows.original_samples.to_numpy()
    compact = int((max(n) + 2 * GRID - 1) // (2 * GRID) * 2 * GRID)
    wide = x.shape[1] + 4 * SIZE
    cases = {
        "native": x,
        "compact": x[:, :compact].copy(),
        "wider": np.pad(x, ((0, 0), (0, wide - x.shape[1]))),
        "masked_head": right,
        "encoder_head": None,
    }
    for name, y in cases.items():
        if name == "native":
            current = base
        elif name == "encoder_head":
            current = cropped
        else:
            current = observe(model, y, n, speed)
        if name == "masked_head":
            check(
                np.allclose(current.values, base.values, atol=0.001, rtol=0)
                and np.array_equal(current.calls, base.calls),
                "masked content drift",
            )
        width = x.shape[1] if y is None else y.shape[1]
        yield paired(rows, base, current).assign(
            condition=name,
            width=width,
            padding_samples=width - n - (SIZE if name == "encoder_head" else 0),
        )


def background_mass(rows, current, left):
    """Allocate mixed terminal frames by their overlap with each raw-sample region."""
    result = []
    for (gate, rate), row in zip(current.frames, rows.itertuples(), strict=True):
        start = np.arange(len(gate)) * GRID
        stop = np.minimum(start + GRID, row.original_samples + SIZE)
        overlap = np.maximum(
            0, np.minimum(stop, left + row.original_samples) - np.maximum(start, left)
        )
        check(
            overlap.sum() == row.original_samples and (stop > start).all(),
            "invalid overlap",
        )
        outside = 1 - overlap / (stop - start)
        result.append(row.nt_per_unit * np.dot(gate * rate, outside))
    return np.array(result)


def replacement(model, rows, x, head, base, speed):
    """Quantify local suppression vs compensation elsewhere at constant input length."""
    n = rows.original_samples.to_numpy()
    starts = rows.edit_start.to_numpy()
    check(
        np.all(starts >= 0)
        and np.all(starts + SIZE <= n)
        and np.all(starts % (2 * GRID) == 0),
        "window outside candidate",
    )
    unit = rows.nt_per_unit.to_numpy()
    complete = None
    for side in ("left", "right"):
        for pct in PERCENT:
            y, cuts, size = substitute(x, head, starts, side, pct)
            if not size:
                after = base
            elif pct == 100 and complete is not None:
                after = complete
            else:
                after = observe(model, y, n, speed)
                if pct == 100:
                    complete = after
            local = []
            gate_change = []
            density = []
            for i, ((a, r), (b, s)) in enumerate(
                zip(base.frames, after.frames, strict=True)
            ):
                part = slice(cuts[i] // GRID, (cuts[i] + size) // GRID)
                local.append(
                    unit[i] * (np.dot(b[part], s[part]) - np.dot(a[part], r[part]))
                )
                gate_change.append((a[part] - b[part]).mean() if size else np.nan)
                j = starts[i] // GRID
                density.append(b[j : j + BACKGROUND].mean())
            df = paired(rows, base, after)
            yield df.assign(
                replace_from=side,
                replaced_pct=pct,
                replaced_samples=size,
                remaining_window_pct=100 - pct,
                loss_nt=-df.delta_nt,
                region_change_nt=local,
                other_change_nt=df.delta_nt - local,
                region_gate=density,
                gate_removed=gate_change,
                loss_per_equivalent_nt=-df.delta_nt / (unit * size / GRID)
                if size
                else np.nan,
                increased=df.delta_nt > 0,
            )


def batch_probes(model, rows, x, head, ref, stages, device):
    """Anchor every condition to the unmodified stage I endpoint on the same batch."""
    speed = torch.tensor(rows.s_local.to_numpy(), device=device, dtype=torch.float32)
    n = rows.original_samples.to_numpy()
    base = observe(model, x, n, speed)
    expected = ref.loc[rows.index]
    check(
        np.allclose(base.values, expected.native_nt, atol=0.01, rtol=0)
        and np.array_equal(base.calls, expected.native_status)
        and np.allclose(
            model.length_head_scalars()["alpha"], expected.alpha, atol=1e-6, rtol=0
        ),
        "endpoint prediction, status or alpha drift",
    )
    if "p0" in stages or "p1" in stages:
        for layout, left in LAYOUTS.items():
            if layout != "right" and "p1" not in stages:
                continue
            y = flank(x, n, head, left)
            extended = observe(model, y, n + SIZE, speed)
            cropped = unpack(
                crop_heads(model, extended.out, base.out, speed, left // GRID),
                rows.valid_frames.to_numpy(),
            )
            if layout == "right" and "p0" in stages:
                for frame in padding(model, rows, x, head, base, speed, y, cropped):
                    yield "p0", frame
            if "p1" in stages:
                direct = background_mass(rows, extended, left)
                df = paired(rows, base, extended, left // GRID)
                total = rows.nt_per_unit.to_numpy() * BACKGROUND
                yield (
                    "p1",
                    df.assign(
                        layout=layout,
                        left_samples=left,
                        right_samples=SIZE - left,
                        background_nt=direct,
                        retained_delta_nt=df.delta_nt - direct,
                        candidate_only_delta_nt=cropped.values - base.values,
                        background_response=direct / total,
                        net_response=df.delta_nt / total,
                    ),
                )
    if "p2" in stages:
        for frame in replacement(model, rows, x, head, base, speed):
            yield "p2", frame


@torch.no_grad()
def replay(job, device):
    """Read the trusted existing signal cache once and restore each arm in turn."""
    x, head = inputs(
        job.src,
        job.entries,
        job.panel,
        job.plan["settings"]["chunk_size_samples"],
        GRID,
    )
    check(
        np.isfinite(head).all() and (head.std(axis=1) > 0).all(), "empty reference head"
    )
    final = job.trace[job.trace.copies.eq(8) & job.trace.step.eq(job.meta["steps"])]
    ref = final.set_index([*ARM, ID]).sort_index()
    pieces = {}
    batch = job.plan["batch"]
    for tag, mode in job.arms:
        model = restore(job, tag, mode, device)
        check(
            model.basecaller.stride == GRID
            and model.basecaller.encoder.upsample.scale_factor == 2,
            "different encoder grid",
        )
        for start in range(0, len(job.panel), batch):
            s = slice(start, start + batch)
            for stage, df in batch_probes(
                model,
                job.panel.iloc[s],
                x[s],
                head[s],
                ref.loc[(tag, mode)],
                job.stages,
                device,
            ):
                pieces.setdefault(stage, []).append(df.assign(model=tag, encoder=mode))
            print(tag, mode, start + batch, "/", len(x), flush=True)
        del model
    expected = dict(p0=5, p1=len(LAYOUTS), p2=len(PERCENT) * 2)
    for stage, parts in pieces.items():
        df = pd.concat(parts, ignore_index=True)
        check(
            len(df) == len(job.panel) * len(job.arms) * expected[stage],
            f"incomplete {stage}",
        )
        publish(job.out, stage, df, [*ARM, *GROUPS[stage]], COMMON + FIELDS[stage])

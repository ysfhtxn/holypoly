"""Within-read response sweeps and matched interventions on the frozen D4 path."""

from itertools import combinations

import numpy as np
import pandas as pd
import torch
from cohort import NT, check
from e_replay import restore, verify
from encoder_trace import capture
from g_metrics import GRID, ID, SIZE, load_inputs
from g_replay import background, channel_probe, observe, transformer_probe
from insertions import HIGH, edit, unpack
from measures import check_prediction
from perturb import native_forward


def design(seed):
    """Fix all durations, insertion fractions, layers and disjoint channel groups."""
    rng = np.random.default_rng(seed)
    groups = {}
    for rep in range(3):
        blocks = rng.permutation(128).reshape(8, 16)
        for k in (1, 2, 4, 6, 7):
            choices = combinations(range(8), k) if k != 4 else (range(4), range(4, 8))
            for subset in choices:
                key = f"r{rep}_" + "".join(map(str, subset))
                groups[key] = blocks[list(subset)].ravel().tolist()
    return dict(
        frames=[96, 120, *range(144, 273, 8), 288, 320, 384],
        sizes=list(range(96, SIZE + 1, 96)),
        left_quarters=list(range(5)),
        layers=list(range(4, 19)),
        groups=groups,
    )


def fixed_inputs(rows, x, heads, frames):
    """Tile one centered platform and one head donor to equal [B,W] float32 prefixes."""
    size = frames * GRID
    check(
        0 < size <= x.shape[1] and heads.shape == (len(rows), SIZE),
        "invalid sweep width",
    )
    candidates = np.zeros_like(x)
    controls = np.zeros_like(x)
    n = np.full(len(rows), size, dtype=np.int64)
    for i, row in enumerate(rows.itertuples()):
        if not row.supported:
            candidates[i] = controls[i] = x[i]
            n[i] = row.samples
            continue
        start = row.left + (row.span - SIZE) // 2
        check(
            row.left <= start and start + SIZE <= row.right <= row.samples,
            "short donor",
        )
        candidates[i, :size] = np.resize(x[i, start : start + SIZE], size)
        controls[i, :size] = np.resize(heads[i], size)
    return candidates, controls, n


def sweep(model, rows, x, heads, speed, frames):
    """Compare two fixed donors at equal duration and speed."""
    a, b, n = fixed_inputs(rows, x, heads, frames)
    signal = observe(model, a, n, rows, speed)
    control = observe(model, b, n, rows, speed)
    for i, row in enumerate(rows.itertuples()):
        rec = dict(
            read_id=row.Index,
            nominal_length_nt=row.nominal_length_nt,
            focus=row.focus,
            supported=row.supported,
            reason=row.reason,
            frames=frames,
            samples=frames * GRID,
        )
        if row.supported:
            ga = signal.frames[i][0].mean()
            gb = control.frames[i][0].mean()
            scale = frames * row.nt_per_unit * row.alpha
            gap = signal.values[i] - control.values[i]
            check(
                abs(gap - scale * (ga - gb)) < 0.01, "duration contrast integral drift"
            )
            rec.update(
                platform_start_sample=row.chunk_start_sample
                + row.left
                + (row.span - SIZE) // 2,
                head_start_sample=row.head_start,
                open_nt=scale,
                platform_gate=ga,
                head_gate=gb,
                gate_gap=ga - gb,
                platform_nt=signal.values[i],
                head_nt=control.values[i],
                gap_nt=gap,
                within1=abs(gap) <= 1,
                platform_status=signal.calls[i],
                head_status=control.calls[i],
                platform_zero=signal.calls[i] == "zero_nt",
                head_zero=control.calls[i] == "zero_nt",
                new_failure="failure" in (signal.calls[i], control.calls[i]),
            )
        yield rec


def anchor(rec, ref):
    """Match rerun controls to their checked V5-G prediction and status."""
    check(
        abs(rec["predicted_nt"] - ref.predicted_nt) <= 0.01
        and rec["new_status"] == ref.new_status,
        "V5-G control drift",
    )


def position(job, model, rows, x, heads, base, speed):
    """Split the same added signal between left and right."""
    for size in job.grid["sizes"]:
        for q in job.grid["left_quarters"]:
            left = size * q // 4
            for rec in background(model, rows, x, heads, base, speed, size, left):
                rec.update(
                    arm=f"left_{25 * q}pct",
                    left_samples=left,
                    right_samples=size - left,
                    left_quarters=q,
                )
                if size in (SIZE // 2, SIZE) and q in (0, 2, 4):
                    layout = {0: "right", 2: "both", 4: "left"}[q]
                    ref = job.flanks.loc[(rec[ID], size, layout)]
                    check(rec["supported"] == ref.supported, "changed donor support")
                    if rec["supported"]:
                        anchor(rec, ref)
                yield rec


def groups(job, model, rows, base, changed, cuts, speed):
    """Compare group rescue to the sum of its 16-channel components per read."""
    check(model.length_head.projection[1].out_features == 128, "expected 128 channels")
    parts = {}
    masks = job.grid["groups"]
    for data in channel_probe(model, rows, base, changed, cuts, speed, groups=masks):
        arm = data.arm.iloc[0]
        key = data.pop("channel").iloc[0]
        if arm == "restore_group":
            rep, idx = key.split("_")
            if len(idx) == 1:
                parts[key] = data.prefix_restored_nt
            additive = sum(parts[rep + "_" + k] for k in idx)
            data["partition"] = rep
            data["group_key"] = key
            data["channels"] = len(masks[key])
            data["additive_nt"] = additive
            data["interaction_nt"] = data.prefix_restored_nt - additive
        else:
            data["partition"] = "control"
            data["group_key"] = arm
            data["channels"] = 128 if arm == "restore_all" else 0
            if arm == "restore_all":
                for row in data.to_dict("records"):
                    ref = job.layers.loc[(row[ID], "transformer_18", "prefix")]
                    # Location logits stay extended. Compare the length path only.
                    check(
                        abs(row["prefix_restored_nt"] - ref.prefix_restored_nt) < 0.01,
                        "full projection control drift",
                    )
        yield data


def batch(job, model, rows, x, heads, parts, device):
    """Share native and elongated forwards and preserve the archived batch order."""
    long = rows[NT].eq(150).all() and bool({"p2", "p3"} & set(parts))
    with capture(model, long and "p2" in parts) as old:
        output, _, speed = native_forward(model, rows, x, rows, device)
    counts = rows.valid_frames.to_numpy()
    verify(output, counts, rows.alpha.iloc[0])
    base = unpack(output, counts)
    if "p0" in parts:
        for frames in job.grid["frames"]:
            parts["p0"].extend(sweep(model, rows, x, heads, speed, frames))
    if "p1" in parts:
        parts["p1"].extend(position(job, model, rows, x, heads, base, speed))
    if not long:
        return
    y, n, cuts = edit(x, job.cuts.loc[rows.index], HIGH)
    changed = observe(model, y, n, rows, speed)
    ref = job.center.loc[rows.index]
    check_prediction(
        ref.predicted_nt.to_numpy(), changed.values, rows[NT].to_numpy(), 10
    )
    check(
        np.array_equal(changed.calls, ref.new_status)
        and np.array_equal(rows.chunk_start_sample + cuts, ref.cut_sample),
        "center elongation drift",
    )
    if "p2" in parts:
        check(
            len(list(model.basecaller.encoder.transformer_encoder.children())) == 18,
            "expected 18 Transformer blocks",
        )
        for rec in transformer_probe(
            model,
            rows,
            y,
            n,
            speed,
            base,
            changed,
            old,
            cuts,
            layers=job.grid["layers"],
        ):
            if rec["layer"] in ("transformer_04", "transformer_18"):
                anchor(rec, job.layers.loc[(rec[ID], rec["layer"], rec["arm"])])
            parts["p2"].append(rec)
    if "p3" in parts:
        parts["p3"].extend(groups(job, model, rows, base, changed, cuts, speed))


def aggregate(frame, keys, fields):
    """Average supported rows, reporting exclusions and failed statuses separately."""
    good = frame.loc[frame.supported].copy()
    good[fields] = good[fields].astype(float)
    check(np.isfinite(good[fields].to_numpy()).all(), "nonfinite intervention")
    total = frame.groupby(keys).size().rename("n").to_frame()
    grouped = good.groupby(keys)
    out = total.join(grouped.size().rename("used")).join(grouped[fields].mean())
    out["used"] = out.used.fillna(0).astype(int)
    return out.reset_index()


def paired_positions(rows):
    """Compute right minus left responses on the same read and same donor length."""
    keys = [ID, NT, "added_samples"]
    good = rows[rows.supported]
    right = good[good.left_quarters.eq(0)].set_index(keys)
    left = good[good.left_quarters.eq(4)].set_index(keys)
    check(right.index.equals(left.index), "unpaired endpoints")
    diff = right.predicted_nt - left.predicted_nt
    paired = pd.DataFrame(
        dict(
            right_minus_left_nt=diff,
            right_higher=diff.gt(0),
            retained_gap_nt=right.retained_delta_nt - left.retained_delta_nt,
            background_gap_nt=right.background_nt - left.background_nt,
            left_zero_right_present=left.new_status.eq("zero_nt")
            & right.new_status.eq("poly_present"),
            either_failure=left.new_status.eq("failure")
            | right.new_status.eq("failure"),
        )
    ).reset_index()
    check(
        np.allclose(
            paired.right_minus_left_nt,
            paired.retained_gap_nt + paired.background_gap_nt,
            atol=0.01,
            rtol=0,
        ),
        "right minus left decomposition drift",
    )
    return paired


def summaries(job, parts):
    """Require a complete grid per read before computing any summary."""
    out = {}
    grid = job.grid
    common = ["predicted_nt", "delta_nt", "status_changed", "new_zero", "new_failure"]
    for stage, records in parts.items():
        df = (
            pd.concat(records, ignore_index=True)
            if stage == "p3"
            else pd.DataFrame(records)
        )
        if "supported" not in df:
            df["supported"] = True
        ids = job.panel.index if stage in ("p0", "p1") else job.cuts.index
        if stage == "p0":
            keys = [NT, "frames"]
            fields = [
                "open_nt",
                "platform_nt",
                "head_nt",
                "gap_nt",
                "within1",
                "platform_gate",
                "head_gate",
                "gate_gap",
                "platform_zero",
                "head_zero",
                "new_failure",
            ]
            expected = len(grid["frames"])
            out["p0_curve"] = aggregate(df, ["frames"], fields)
        elif stage == "p1":
            keys = [NT, "added_samples", "left_quarters"]
            fields = [
                *common,
                "added_nt",
                "response",
                "background_nt",
                "retained_delta_nt",
                "platform_delta_nt",
            ]
            expected = len(grid["sizes"]) * len(grid["left_quarters"])
            pairs = paired_positions(df)
            out["p1_pairs"] = pairs
            out["p1_asymmetry"] = aggregate(
                pairs.assign(supported=True),
                [NT, "added_samples"],
                list(pairs.columns[3:]),
            )
        elif stage == "p2":
            keys = ["layer", "arm"]
            fields = [
                *common,
                "prefix_lost_nt",
                "prefix_restored_nt",
                "residual_loss_nt",
                "inserted_delta_nt",
                "suffix_delta_nt",
            ]
            expected = 2 * len(grid["layers"])
        else:
            keys = ["arm", "channels", "partition", "group_key"]
            fields = [*common, "prefix_restored_nt", "other_delta_nt"]
            expected = len(grid["groups"]) + 2
            # Average repeated masks within each read before pooling across reads.
            masks = df[df.arm.eq("restore_group")]
            detail = [*fields, "additive_nt", "interaction_nt"]
            avg = masks.groupby([ID, "channels"])[detail].mean().reset_index()
            out["p3_by_size"] = aggregate(
                avg.assign(supported=True), ["channels"], detail
            )
        check(
            len(df) == len(ids) * expected
            and not df.duplicated([ID, *keys]).any()
            and df.groupby(ID).size().reindex(ids).eq(expected).all(),
            "incomplete intervention grid " + stage,
        )
        out[stage + "_reads"] = df
        out[stage + "_summary"] = aggregate(df, keys, fields)
    return out


def replay(job, device):
    """Load only the selected cached donors and one verified frozen checkpoint."""
    x, heads, _ = load_inputs(job)
    print("Restoring D4", flush=True)
    model = restore(job, "d4", device)
    size = job.plan["batch"]
    parts = {s: [] for s in job.stages if s in ("p0", "p1", "p2", "p3")}
    with torch.no_grad():
        for start in range(0, len(x), size):
            sl = slice(start, start + size)
            batch(job, model, job.panel.iloc[sl], x[sl], heads[sl], parts, device)
            print("Replayed", start + size, "/", len(x), flush=True)
    return summaries(job, parts)

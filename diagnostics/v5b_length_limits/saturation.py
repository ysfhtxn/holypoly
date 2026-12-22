"""Paired in-memory probes of the selected frozen v5 Gate. No synthetic labels."""

import json

import numpy as np
import pandas as pd
from cohort import check
from interventions import INSERTIONS, streams
from measures import save_table

BLOCK = INSERTIONS[0]


def cuts_for(row, stride):
    """Select even cuts across the longest matched span, leaving both edges intact."""
    start = row.chunk_start_sample
    left, right = max(json.loads(row.matching_spans), key=lambda p: p[1] - p[0])
    lo = max(30, 2 * ((left - start + 2 * stride - 1) // (2 * stride)))
    hi = 2 * (min(row.valid_frames - 30, (right - start) // stride) // 2)
    check(lo <= row.cut_frame - BLOCK and row.cut_frame <= hi, "donor outside span")
    return dict(left=lo, middle=2 * ((lo + hi) // 4), right=hi)


def splice(values, mask, donors, cuts, extra, unit, method):
    """Insert into [B,T,C], with T in raw samples or encoder frames. True means pad."""
    import torch
    from torch.nn.functional import interpolate

    check(
        method in ("repeat", "reverse", "stretch") and extra in INSERTIONS,
        "invalid splice",
    )
    result = torch.zeros_like(values)
    pad = torch.ones_like(mask)
    for i, (end, cut, n) in enumerate(
        zip(donors, cuts, (~mask).sum(1).tolist(), strict=True)
    ):
        end, cut = int(end) * unit, int(cut) * unit
        size = extra * unit
        check(
            BLOCK * unit <= end <= n and 0 <= cut <= n and n + size <= values.size(1),
            "invalid splice or insufficient padding",
        )
        x = values[i]
        block = x[end - BLOCK * unit : end]
        if method == "stretch":
            insert = interpolate(
                block.T[None], size=size, mode="linear", align_corners=True
            )[0].T
        else:
            if method == "reverse":
                block = block.flip(0)
            insert = block.repeat(extra // BLOCK, 1)
        result[i, : n + size] = torch.cat((x[:cut], insert, x[cut:n]))
        pad[i, : n + size] = False
    return result, pad


def difference(row, before, after, cut, extra, level, position, method, radius):
    """Align old frames across an insertion and separate local from distant changes."""
    g0, r0 = before
    g, r = after
    n = len(g0)
    change = np.r_[g[:cut], g[cut + extra :]] - g0
    inserted = g[cut : cut + extra].sum()
    delta = g.sum() - g0.sum()
    check(np.isclose(delta, inserted + change.sum()), "unbalanced Gate mass")
    data = dict(
        read_id=row.Index,
        panel=row.panel,
        level=level,
        position=position,
        method=method,
        added_frames=extra,
        cut_frame=cut,
        donor_end_frame=row.cut_frame,
        original_frames=n,
        original_gate_sum=g0.sum(),
        new_gate_sum=g.sum(),
        prefix_change=change[:cut].sum(),
        suffix_change=change[cut:].sum(),
        far_prefix=change[: max(0, cut - radius)].sum(),
        far_suffix=change[cut + radius :].sum(),
        inserted_gate_sum=inserted,
        response=delta / extra,
        delta_nt=row.nt_per_unit * (np.dot(g, r) - np.dot(g0, r0)),
    )
    profiles = []
    if position == "archive":
        # Prefix moves away from the right edge. Suffix retains right-edge distance.
        for side, indices in (
            ("prefix", np.arange(max(0, cut - radius))),
            ("suffix", np.arange(cut + radius, n)),
        ):
            distance = n - 1 - indices
            shifted = distance + (extra if side == "prefix" else 0)
            band = np.digitize(distance, [100, 200, 300, 350, 400, 500])
            for k in np.unique(band):
                m = band == k
                ix = indices[m]
                profiles.append(
                    dict(
                        read_id=row.Index,
                        panel=row.panel,
                        level=level,
                        side=side,
                        added_frames=extra,
                        right_min=[0, 100, 200, 300, 350, 400, 500][k],
                        frames=len(ix),
                        old_distance=distance[m].mean(),
                        new_distance=shifted[m].mean(),
                        gate_before=g0[ix].mean(),
                        gate_delta=change[ix].mean(),
                    )
                )
    return data, profiles


def probe_batch(model, batch, rows, frames, stride, device, stages):
    """Hold the original s_local and checkpoint fixed in every paired contrast."""
    from holypoly.models.tcn_heads import DILATIONS

    radius = 2 * sum(DILATIONS)
    check(tuple(rows.index) == batch.read_ids, "changed read order")
    x = batch.signal.to(device)
    mask = batch.raw_padding_mask.to(device)
    speed = batch.s_local.to(device)
    natural = model.forward_poly(x, mask, s_local=speed)
    n = rows.valid_frames.to_numpy()
    original = streams(natural.length, n)
    check(
        np.allclose(
            natural.length.length_nt.cpu().numpy(), rows.predicted_nt, rtol=0, atol=0.01
        ),
        "baseline replay drift",
    )
    for uid, values in zip(rows.index, original, strict=True):
        check(
            np.allclose(values, frames[uid], rtol=0, atol=0.001),
            "baseline Gate/Rate drift",
        )
    donors = rows.cut_frame.tolist()
    positions = pd.DataFrame([cuts_for(r, stride) for r in rows.itertuples()])
    results, profiles = [], []

    def record(values, cuts, level, position, method, extra):
        """Never score manipulated inputs against the original nominal lengths."""
        for row, old, new, cut in zip(
            rows.itertuples(), original, values, cuts, strict=True
        ):
            entry, detail = difference(
                row, old, new, cut, extra, level, position, method, radius
            )
            results.append(entry)
            profiles.extend(detail)

    def raw(cuts, position, method, extra):
        """Recompute encoder and TCN on the stretched normalized signal."""
        signal, pad = splice(
            x.transpose(1, 2), mask, donors, cuts, extra, stride, method
        )
        y = model.forward_poly(signal.transpose(1, 2).contiguous(), pad, s_local=speed)
        record(streams(y.length, n + extra), cuts, "signal", position, method, extra)

    for extra in INSERTIONS:
        if "p0" in stages:
            exact = [
                tuple(
                    np.r_[v[:j], np.tile(v[j - BLOCK : j], extra // BLOCK), v[j:]]
                    for v in pair
                )
                for pair, j in zip(original, donors, strict=True)
            ]
            record(exact, donors, "integral", "archive", "repeat", extra)
            features, pad = splice(
                natural.encoder_features,
                natural.feature_padding_mask,
                donors,
                donors,
                extra,
                1,
                "repeat",
            )
            head = model.length_head(
                features,
                pad,
                s_local=speed,
                location_status_logits=natural.location.status_logits,
            )
            record(streams(head, n + extra), donors, "tcn", "archive", "repeat", extra)
            raw(donors, "archive", "repeat", extra)
        if "p1" in stages:
            for pos in positions:
                for method in ("repeat", "reverse", "stretch"):
                    if method == "stretch" and extra == BLOCK:
                        continue
                    raw(positions[pos].tolist(), pos, method, extra)
    return results, profiles


def run_probes(out, panel, frames, plan, device, stages):
    """Replay the original panel once. Measure all selected variants on those IDs."""
    import torch
    from replay import restore, signals

    from holypoly.training.data import collate_poly_training_examples

    model, scalars = restore(plan, device)
    check(np.allclose(scalars["alpha"], panel.alpha), "alpha changed")
    dataset, _ = signals(panel, plan, out)
    rows, profiles = [], []
    with torch.no_grad():
        for start in range(0, len(panel), plan["batch"]):
            selected = panel.iloc[start : start + plan["batch"]]
            batch = collate_poly_training_examples(
                [dataset[i] for i in range(start, start + len(selected))],
                supervise_status=True,
                require_s_local=True,
            )
            items, bins = probe_batch(
                model,
                batch,
                selected,
                frames,
                plan["model_config"]["poly_stride"],
                device,
                stages,
            )
            rows.extend(items)
            profiles.extend(bins)
            print("P0/P1", start + len(selected), "/", len(panel))
    all_rows = pd.DataFrame(rows)
    for stage, count in (("p0", 9), ("p1", 24)):
        if stage not in stages:
            continue
        folder = out / stage
        folder.mkdir()
        selected = all_rows[all_rows.position.eq("archive") == (stage == "p0")]
        check(
            set(selected.read_id) == set(panel.index)
            and selected.groupby("read_id").size().eq(count).all(),
            "incomplete probe",
        )
        by = selected.groupby(["panel", "level", "position", "method", "added_frames"])
        summary = by.mean(numeric_only=True).join(by.size().rename("n"))
        summary["median_response"] = by.response.median()
        save_table(selected, folder / "reads.tsv")
        save_table(summary.reset_index(), folder / "summary.tsv")
        if stage == "p0":
            profile = pd.DataFrame(profiles)
            by = profile.groupby(
                ["panel", "level", "added_frames", "side", "right_min"]
            )
            bins = by.mean(numeric_only=True).join(by.size().rename("reads"))
            bins["frames"] = by.frames.sum()
            save_table(profile, folder / "distance_by_read.tsv")
            save_table(bins.reset_index(), folder / "distance.tsv")
        print(stage, "complete", folder)

"""Paired frozen interventions. Modified inputs have no target length."""

import json

import numpy as np
import pandas as pd
from cohort import NT, check
from effects import period, phase_summary

INSERTIONS = (48, 96, 192)


def select_panel(df, plan, seed, quota):
    """Choose aligned interior blocks from matched spans without using residuals."""
    stride = plan["model_config"]["poly_stride"]
    width = plan["settings"]["chunk_size_samples"]
    candidates = []
    for row in df[(df[NT] >= 80) & ~df.status_failure].itertuples():
        start = row.chunk_start_sample
        if row.chunk_end_sample - start + max(INSERTIONS) * stride > width:
            continue
        spans = json.loads(row.matching_spans)
        if not spans:
            continue
        left, right = max(spans, key=lambda x: x[1] - x[0])
        # A block of 48 frames, aligned to an encoder pair and inside this span.
        lo = max(30, 2 * ((left - start + 2 * stride - 1) // (2 * stride)))
        hi = min(row.valid_frames - 30, (right - start) // stride)
        if hi - lo < INSERTIONS[0]:
            continue
        cut = lo + 2 * ((hi - lo - INSERTIONS[0]) // 4) + INSERTIONS[0]
        key = str(int(row.nominal_length_nt))
        if row.nominal_length_nt == 150:
            key += "_" + (
                "to300"
                if row.valid_frames <= 300
                else "301-350"
                if row.valid_frames <= 350
                else "351-450"
                if row.valid_frames <= 450
                else "above450"
            )
        candidates.append(dict(read_id=row.Index, panel=key, cut_frame=cut))
    check(candidates, "no eligible long validation reads for interventions")
    pool = pd.DataFrame(candidates).set_index("read_id")
    rng = np.random.default_rng(seed)
    ids = [
        uid
        for _, part in pool.groupby("panel")
        for uid in rng.permutation(part.index)[:quota]
    ]
    return df.loc[df.index.isin(ids)].join(pool)


def transform(features, mask, arm):
    """Change complete upsample pairs in [batch,time,channel] only. Keep odd ends."""
    import torch

    check(arm in ("swap", "mean"), "invalid phase arm")
    width = 2 * (features.shape[1] // 2)
    x = features[:, :width].reshape(len(features), -1, 2, features.shape[-1])
    valid = (~mask[:, :width]).reshape(len(features), -1, 2).all(-1)
    changed = x.flip(2) if arm == "swap" else x.mean(dim=2, keepdim=True)
    y = features.clone()
    y[:, :width] = torch.where(valid[:, :, None, None], changed, x).flatten(1, 2)
    return y


def extend(signal, mask, cuts, extra, stride):
    """Repeat a matched central signal block in memory, keeping suffix padding."""
    import torch

    check(extra in INSERTIONS and extra % INSERTIONS[0] == 0, "invalid added frames")
    new = torch.zeros_like(signal)
    pad = torch.ones_like(mask)
    block = INSERTIONS[0] * stride
    for i, (cut, count) in enumerate(zip(cuts, (~mask).sum(1).tolist(), strict=True)):
        j = int(cut) * stride
        check(
            block <= j <= count and count + extra * stride <= signal.shape[-1],
            "extension exceeds candidate or padding",
        )
        v = signal[i, 0]
        out = torch.cat(
            (v[:j], v[j - block : j].repeat(extra // INSERTIONS[0]), v[j:count])
        )
        new[i, 0, : len(out)] = out
        pad[i, : len(out)] = False
    return new, pad


def streams(length, count):
    """Retrieve float64 valid frames and check dimensions after each treatment."""
    n = length.valid_mask.sum(1).cpu().numpy()
    check(np.array_equal(n, count), "changed valid frame count")
    gate = length.frame_poly_prob.cpu().numpy().astype(float)
    rate = length.frame_rate.cpu().numpy().astype(float)
    check(np.isfinite(gate).all() and np.isfinite(rate).all(), "nonfinite probe")
    return [(gate[i, :k], rate[i, :k]) for i, k in enumerate(n)]


def compare_batch(model, batch, rows, frames, plan, stages, device):
    """Use the same reads and s_local in each paired intervention."""
    signal = batch.signal.to(device)
    mask = batch.raw_padding_mask.to(device)
    speed = batch.s_local.to(device)
    natural = model.forward_poly(signal, mask, s_local=speed)
    check(tuple(rows.index) == batch.read_ids, "intervention order changed")
    n = rows.valid_frames.to_numpy()
    observed = streams(natural.length, n)
    stride = plan["model_config"]["poly_stride"]
    check(
        np.allclose(
            natural.length.length_nt.cpu().numpy(), rows.predicted_nt, rtol=0, atol=0.01
        ),
        "natural replay differs from archive",
    )
    for uid, (g, r) in zip(rows.index, observed, strict=True):
        a, b = frames[uid]
        check(
            np.allclose(g, a, rtol=0, atol=0.001)
            and np.allclose(r, b, rtol=0, atol=0.001),
            "natural gate/rate drift before intervention",
        )
    phase, gate = [], []
    if "p1" in stages:
        for arm in ("original", "swap", "mean"):
            values = observed
            if arm != "original":
                x = transform(
                    natural.encoder_features, natural.feature_padding_mask, arm
                )
                head = model.length_head(
                    x,
                    natural.feature_padding_mask,
                    s_local=speed,
                    location_status_logits=natural.location.status_logits,
                )
                values = streams(head, n)
            for row, (base, orig), (g, r) in zip(
                rows.itertuples(), observed, values, strict=True
            ):
                # Keep original Gate for phase counts and isolated Rate effect.
                center = np.arange(len(g))
                middle = (
                    (center >= 30) & (center < len(g) - 30) & (base >= plan["gate_cut"])
                )
                correction = row.nt_per_unit * g * (r - row.alpha)
                phase.append(
                    dict(
                        read_id=row.Index,
                        panel=row.panel,
                        arm=arm,
                        eligible=int(middle.sum()),
                        switched=int(
                            (
                                (r[middle] - row.alpha) * (orig[middle] - row.alpha) < 0
                            ).sum()
                        ),
                        fixed_gate_delta_nt=row.nt_per_unit * np.dot(base, r - orig),
                        gate_change=(g - base).sum(),
                        total_delta_nt=row.nt_per_unit
                        * (np.dot(g, r) - np.dot(base, orig)),
                        edge_R_nt=correction[:30].sum() + correction[-30:].sum(),
                        middle_R_nt=correction[30:-30].sum(),
                        **period(base, r, row.alpha, plan["gate_cut"], 30),
                    )
                )
    if "p2" in stages:
        for extra in INSERTIONS:
            x, pad = extend(signal, mask, rows.cut_frame, extra, stride)
            alt = model.forward_poly(x, pad, s_local=speed)
            values = streams(alt.length, n + extra)
            for row, (base, orig), (g, r) in zip(
                rows.itertuples(), observed, values, strict=True
            ):
                cut = row.cut_frame
                delta = g.sum() - base.sum()
                inserted = g[cut : cut + extra].sum()
                before = (g[:cut] - base[:cut]).sum()
                after = (g[cut + extra :] - base[cut:]).sum()
                check(
                    np.isclose(delta, inserted + before + after),
                    "extension mass mismatch",
                )
                gate.append(
                    dict(
                        read_id=row.Index,
                        panel=row.panel,
                        added_frames=extra,
                        original_frames=len(base),
                        original_gate_sum=base.sum(),
                        block_gate_mean=base[cut - INSERTIONS[0] : cut].mean(),
                        cut_frame=cut,
                        block_start_sample=row.chunk_start_sample
                        + (cut - INSERTIONS[0]) * stride,
                        block_end_sample=row.chunk_start_sample + cut * stride,
                        new_gate_sum=g.sum(),
                        inserted_gate_sum=inserted,
                        prefix_change=before,
                        suffix_change=after,
                        response=delta / extra,
                        delta_nt=row.nt_per_unit * (np.dot(g, r) - np.dot(base, orig)),
                    )
                )
    return phase, gate


def summarize(phase, gate):
    """Report perturbed model responses without scoring against nominal labels."""
    results = {}
    if phase:
        frame = pd.DataFrame(phase)
        records = []
        for (panel, arm), g in frame.groupby(["panel", "arm"]):
            items = (
                g[
                    [
                        "fixed_gate_delta_nt",
                        "gate_change",
                        "total_delta_nt",
                        "edge_R_nt",
                        "middle_R_nt",
                    ]
                ]
                .mean()
                .to_dict()
            )
            total = g.eligible.sum()
            records.append(
                dict(
                    panel=panel,
                    arm=arm,
                    n=len(g),
                    switched_pct=100 * g.switched.sum() / total if total else np.nan,
                    mean_abs_delta_nt=g.total_delta_nt.abs().mean(),
                    **items,
                    **phase_summary(g),
                )
            )
        results["p1"] = {"probe": frame, "probe_summary": pd.DataFrame(records)}
    if gate:
        frame = pd.DataFrame(gate)
        by = frame.groupby(["panel", "added_frames"])
        stats = by.mean(numeric_only=True).join(by.size().rename("n"))
        stats["median_response"] = by.response.median()
        results["p2"] = {"probe": frame, "probe_summary": stats.reset_index()}
    return results


def run_probes(panel, frames, plan, stages, out):
    """Load the verified v5 snapshot on a single GPU and read each selected ID once."""
    import torch
    from replay import restore, signals

    from holypoly.training.data import collate_poly_training_examples
    from holypoly.training.engine import require_single_cuda_device, set_random_seed

    device = torch.device("cuda:0")
    require_single_cuda_device(device)
    check(torch.cuda.device_count() == 1, "select a single GPU")
    set_random_seed(plan["training_seed"])
    model, scalars = restore(plan, device)
    check(
        np.allclose(panel.alpha, scalars["alpha"])
        and model.basecaller.encoder.upsample.scale_factor == 2,
        "unexpected alpha or upsampling",
    )
    dataset, _ = signals(panel, plan, out)
    phase, gate = [], []
    with torch.no_grad():
        for start in range(0, len(panel), plan["batch"]):
            rows = panel.iloc[start : start + plan["batch"]]
            batch = collate_poly_training_examples(
                [dataset[i] for i in range(start, start + len(rows))],
                supervise_status=True,
                require_s_local=True,
            )
            p, g = compare_batch(model, batch, rows, frames, plan, stages, device)
            phase.extend(p)
            gate.extend(g)
            print("probe", start + len(rows), "/", len(panel))
    return summarize(phase, gate), dict(
        gpu=torch.cuda.get_device_name(0),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
    )

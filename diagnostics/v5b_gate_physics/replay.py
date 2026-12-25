"""Frozen, bidirectional TCN swaps and matched signal insertion experiments."""

from itertools import product

import numpy as np
import pandas as pd
from cohort import CLASSES, NT, check
from interventions import INSERTIONS, extend, streams
from measures import check_prediction, save_table
from paired import MODELS, cached_chunks, contributions, restore
from platforms import BACKGROUND, analyze, save_results
from saturation import difference

CONTROLS = {"000": "native", "010": "conv1", "001": "conv2", "011": "both_conv"}


def inputs(src, entries, rows, width, stride):
    """Read each cached chunk once. Keep float32 background separate from padding."""
    extended = rows.copy()
    take = np.zeros(len(rows), dtype=bool)
    if "p3_reason" in rows:
        take = rows.p3_reason.eq("").to_numpy()
        extended.loc[take, "chunk_start_sample"] = rows.loc[take, "head_start_sample"]
    lengths = rows.chunk_end_sample - extended.chunk_start_sample
    raw = cached_chunks(src, entries, extended, int(lengths.max()))
    natural = np.zeros((len(rows), width), dtype=np.float32)
    heads = np.zeros((len(rows), BACKGROUND * stride), dtype=np.float32)
    for k, row in enumerate(rows.itertuples()):
        n = row.chunk_end_sample - row.chunk_start_sample
        check(0 < n <= width, "invalid native input length")
        end = int(lengths.iloc[k])
        natural[k, :n] = raw[k, end - n : end]
        if take[k]:
            check(end - n >= heads.shape[1], "background overlaps candidate")
            heads[k] = raw[k, : heads.shape[1]]
    return natural, heads


def factorial(head, donor, output, speed, rows, tag, controls):
    """Exchange only projection, Conv1 and Conv2, retaining recipient normalization."""
    import torch

    valid = output.length.valid_mask
    padding = ~valid
    columns = {}
    for proj, c1, c2 in product((0, 1), repeat=3):
        bits = f"{proj}{c1}{c2}"
        projection = (donor if proj else head).projection
        h = projection(
            output.encoder_features.masked_fill(padding[..., None], 0.0)
        ).masked_fill(padding[..., None], 0.0)
        swap = [name for name, active in (("conv1", c1), ("conv2", c2)) if active]
        params = {
            k: v
            for k, v in donor.blocks[0].named_parameters()
            if k.split(".")[0] in swap
        }
        check(len(params) == 2 * len(swap), "incompatible Block 1")
        h = torch.func.functional_call(head.blocks[0], params, (h, padding))
        for block in head.blocks[1:]:
            h = block(h, padding)
        results = head.integrate_frames(h, valid, speed, output.length.status_logits)
        gate = (results["frame_poly_prob"].double() * valid).sum(1) / valid.sum(1)
        pred = results["length_nt"].double().cpu().numpy()
        gate = gate.cpu().numpy()
        if bits in CONTROLS:
            old = controls[tag, CONTROLS[bits]].loc[rows.index]
            check(
                np.allclose(old.gate, gate, atol=1e-4, rtol=0),
                f"{tag} {bits} Gate drift",
            )
            check_prediction(
                old.prediction_nt.to_numpy(), pred, rows[NT].to_numpy(), 10
            )
        columns["gate_" + bits] = gate
        columns["nt_" + bits] = pred
    df = pd.DataFrame(columns, index=rows.index)
    for key in ("nt", "gate"):
        df = contributions(
            df, key, [f"{part}_{key}" for part in ("projection", "conv1", "conv2")]
        )
        for bit in "01":
            prefix = f"{key}_{bit}"
            df[f"conv_pair_{key}_{bit}"] = (
                df[prefix + "11"]
                - df[prefix + "10"]
                - df[prefix + "01"]
                + df[prefix + "00"]
            )
        df["three_way_" + key] = df[f"conv_pair_{key}_1"] - df[f"conv_pair_{key}_0"]
    check(np.isfinite(df.to_numpy()).all(), "nonfinite swap")
    return rows[[NT]].join(df).assign(model=tag, reason="").reset_index()


def status(output):
    """Preserve shared status, including zero and failure, on modified signals."""
    logits = output.length.status_logits + output.location.status_logits
    return np.asarray(CLASSES)[logits.argmax(1).cpu().numpy()]


def changes(
    model, tag, rows, x, pad, speed, heads, base, original_status, plan, stages
):
    """Keep validation batch shape, original speed and untouched suffix per read."""
    import torch

    stride = plan["model_config"]["poly_stride"]
    sizes = rows.valid_frames.to_numpy()
    results = []
    treatments = []
    if "p2" in stages:
        treatments.extend(("p2", k, "repeat") for k in INSERTIONS)
    if "p3" in stages:
        treatments.extend(
            ("p3", BACKGROUND, m) for m in ("repeat", "background", "head_only")
        )
    for stage, extra, kind in treatments:
        reasons = rows[stage + "_reason"]
        take = np.flatnonzero(reasons.eq("").to_numpy())
        changed = []
        if len(take):
            counts = sizes.copy()
            new, mask = x.clone(), pad.clone()
            cuts = rows.cut_frame.iloc[take].tolist()
            new[take], mask[take] = extend(x[take], pad[take], cuts, extra, stride)
            counts[take] += extra
            for i, cut in zip(take, cuts, strict=True):
                if kind == "background":
                    new[i, 0, cut * stride : (cut + extra) * stride] = heads[i]
                if kind == "head_only":
                    new[i].zero_()
                    new[i, 0, : extra * stride] = heads[i]
                    mask[i] = torch.arange(x.size(2), device=x.device) >= extra * stride
                    counts[i] = extra
            output = model.forward_poly(new, mask, s_local=speed)
            changed = streams(output.length, counts)
            statuses = status(output)
        for k, row in enumerate(rows.itertuples()):
            info = dict(
                read_id=row.Index,
                model=tag,
                nominal_length_nt=row.nominal_length_nt,
                stage=stage,
                kind=kind,
                block_frames=extra,
                reason=reasons.iloc[k],
                original_status=original_status[k],
            )
            results.append(info)
            if info["reason"]:
                continue
            gate, rate = changed[k]
            pred = row.nt_per_unit * np.dot(gate, rate)
            check(
                np.isclose(
                    pred, float(output.length.length_nt[k]), atol=0.001, rtol=1e-5
                ),
                "intervention integral mismatch",
            )
            info.update(
                shared_status=statuses[k],
                failure=int(statuses[k] == "failure"),
                zero_call=int(statuses[k] == "zero_nt"),
                prediction_nt=pred,
                mean_gate=gate.mean(),
            )
            if kind == "head_only":
                piece = slice(None)
            else:
                piece = slice(row.cut_frame, row.cut_frame + extra)
                obs, _ = difference(
                    row,
                    base[k],
                    changed[k],
                    row.cut_frame,
                    extra,
                    "signal",
                    "interior",
                    kind,
                    30,
                )
                info.update(obs)
                info["retained_gate_delta"] = (
                    obs["prefix_change"] + obs["suffix_change"]
                ) / len(base[k][0])
                info["retained_delta_nt"] = obs["delta_nt"] - row.nt_per_unit * np.dot(
                    gate[piece], rate[piece]
                )
            info.update(
                block_gate=gate[piece].mean(),
                block_open=(gate[piece] >= plan["gate_cut"]).mean(),
                block_nt=row.nt_per_unit * np.dot(gate[piece], rate[piece]),
            )
    return results


def perturb(
    models, rows, natural, heads, plan, controls, frames, refs, stages, out, device
):
    """Verify natural forwards against archived predictions and frame streams first."""
    import torch

    groups = frames.groupby("read_id")
    swaps, records = [], []
    for start in range(0, len(rows), plan["batch"]):
        sl = slice(start, start + plan["batch"])
        part = rows.iloc[sl].assign(panel=rows.iloc[sl][NT].astype(str))
        x = torch.from_numpy(natural[sl]).unsqueeze(1).to(device)
        background = torch.from_numpy(heads[sl]).to(device)
        sizes = (part.chunk_end_sample - part.chunk_start_sample).to_numpy()
        pad = (
            torch.arange(x.shape[2], device=device)[None, :]
            >= torch.tensor(sizes, device=device)[:, None]
        )
        speed = torch.tensor(
            part.s_local.to_numpy(), dtype=torch.float32, device=device
        )
        for i, tag in enumerate(MODELS):
            model = models[i]
            native = model.forward_poly(x, pad, s_local=speed)
            base = streams(native.length, part.valid_frames.to_numpy())
            ref = refs[tag].loc[part.index]
            check_prediction(
                ref.predicted_nt.to_numpy(),
                native.length.length_nt.cpu().numpy(),
                part[NT].to_numpy(),
                10,
            )
            check(
                np.array_equal(status(native), ref.shared_status),
                "baseline status mismatch",
            )
            for uid, (g, r) in zip(part.index, base, strict=True):
                old = groups.get_group(uid)
                check(
                    np.allclose(g, old[f"gate_{i}"], rtol=0, atol=0.001)
                    and np.allclose(r, old[f"rate_{i}"], rtol=0, atol=0.001),
                    "baseline Gate/Rate drift",
                )
            if "p1" in stages:
                swaps.append(
                    factorial(
                        model.length_head,
                        models[1 - i].length_head,
                        native,
                        speed,
                        part,
                        tag,
                        controls,
                    )
                )
            records.extend(
                changes(
                    model,
                    tag,
                    part,
                    x,
                    pad,
                    speed,
                    background,
                    base,
                    status(native),
                    plan,
                    stages,
                )
            )
        print("Replay", sl.stop, "/", len(rows))
    if swaps:
        df = pd.concat(swaps, ignore_index=True)
        metrics = [c for c in df if c not in ("read_id", NT, "model", "reason")]
        save_results(out, "p1", df, metrics)
    if records:
        df = pd.DataFrame(records)
        metrics = [
            "block_gate",
            "block_open",
            "block_nt",
            "mean_gate",
            "retained_gate_delta",
            "retained_delta_nt",
            "response",
            "prediction_nt",
            "delta_nt",
            "failure",
            "zero_call",
        ]
        for stage, part in df.groupby("stage"):
            save_results(out, stage, part, metrics, ["kind", "block_frames"])
        if "p3" in stages:
            data = df[df.stage.eq("p3")].set_index(["read_id", "model", NT])
            bg, poly = [data[data.kind.eq(k)] for k in ("background", "repeat")]
            check(
                bg.index.equals(poly.index) and bg.reason.equals(poly.reason),
                "unpaired controls",
            )
            diff = bg.reindex(columns=metrics) - poly.reindex(columns=metrics)
            save_results(
                out,
                "p3_background_minus_repeat",
                diff.assign(reason=bg.reason).reset_index(),
                metrics,
            )


def replay(
    src, receipt, entries, rows, frames, refs, plan, controls, stages, out, device
):
    """Share one verified signal load across frozen experiments."""
    save_table(rows.reset_index(), out / "selection.tsv")
    gpu = bool({"p1", "p2", "p3"}.intersection(stages))
    natural = None
    if gpu or "p4" in stages:
        natural, heads = inputs(
            src,
            entries,
            rows,
            plan["settings"]["chunk_size_samples"],
            plan["model_config"]["poly_stride"],
        )
    if "p4" in stages or "p5-frozen" in stages:
        analyze(rows, frames, refs, natural, plan, stages, out)
    if gpu:
        import torch

        models = [restore(src, tag, receipt, plan, device) for tag in MODELS]
        with torch.no_grad():
            perturb(
                models,
                rows,
                natural,
                heads,
                plan,
                controls,
                frames,
                refs,
                stages,
                out,
                device,
            )

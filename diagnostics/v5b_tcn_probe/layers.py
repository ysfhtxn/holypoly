"""Matched TCN interventions, layer readouts and two length-gradient paths."""

import numpy as np
import pandas as pd
from cohort import NT, check
from measures import check_prediction, save_table
from paired import MODELS, cached_chunks, restore

LAYERS = ("input", "block1", "block2", "block3", "block4")
SWAPS = ("native", *LAYERS, "all_tcn")


def states(base, donor, features, valid, swap):
    """Return masked [batch,time,channels] activations for a single intervention."""
    check(
        len(base.blocks) == len(donor.blocks) == 4 and swap in SWAPS,
        "unexpected TCN layout",
    )
    mask = ~valid.unsqueeze(-1)
    proj = donor.projection if swap in ("input", "all_tcn") else base.projection
    h = proj(features.masked_fill(mask, 0.0)).masked_fill(mask, 0.0)
    result = [h]
    for i, key in enumerate(LAYERS[1:]):
        owner = donor if swap in (key, "all_tcn") else base
        h = owner.blocks[i](h, ~valid)
        result.append(h)
    return result


def cpu(x):
    """Transfer only detached diagnostic arrays to the host."""
    return x.detach().cpu().numpy()


def gradients(layers, integral, targets, loss):
    """Split Huber gradients at shared activations without parameter updates."""
    import torch
    from torch.nn.functional import huber_loss

    check(
        loss["length_loss"] == "huber" and loss["lambda_length"] > 0, "expected Huber"
    )
    objective = loss["lambda_length"] * huber_loss(
        integral["length_nt"], targets, delta=loss["huber_delta_nt"], reduction="sum"
    )
    branches = (integral["frame_poly_prob"], integral["frame_rate"])
    deriv = torch.autograd.grad(objective, branches, retain_graph=True)
    # VJPs carry the two paths back to the same layer. Batch items are independent.
    gate, rate = [
        torch.autograd.grad(x, layers, grad_outputs=v, retain_graph=True)
        for x, v in zip(branches, deriv, strict=True)
    ]
    total = torch.autograd.grad(objective, layers[-1])[0]
    check(
        torch.allclose(gate[-1] + rate[-1], total, rtol=1e-4, atol=1e-5),
        "length gradients do not sum",
    )
    result = []
    for g, r in zip(gate, rate, strict=True):
        g, r = g.flatten(1).double(), r.flatten(1).double()
        ng, nr = g.norm(dim=1), r.norm(dim=1)
        dot = (g * r).sum(1)
        valid = (ng > 0) & (nr > 0)
        cosine = torch.where(valid, dot / (ng * nr), torch.nan)
        result.append(
            dict(
                gate_grad=cpu(ng),
                rate_grad=cpu(nr),
                both_nonzero=cpu(valid),
                cosine=cpu(cosine),
                dot=cpu(dot),
            )
        )
    return result


def features_by_layer(head, layers, valid, frame, tag):
    """Read intermediate layers through the unchanged linear Gate output weights."""
    import torch

    t = torch.arange(valid.shape[1], device=valid.device)[None, :]
    third = 3 * t // valid.sum(1, keepdim=True)
    tables = []
    channels = []
    previous = None
    for label, h in zip(LAYERS, layers, strict=True):
        z = head.gate_proj(h).squeeze(-1)
        norm = h.norm(dim=-1)
        diff = z if previous is None else z - previous
        previous = z
        for region in (-1, 0, 1, 2):
            keep = valid if region < 0 else valid & (third == region)
            count = keep.sum(1)
            check((count > 0).all(), "empty signal third")
            metrics = torch.stack([norm, z, diff, z.sigmoid(), (z < 0).float()], dim=2)
            vals = cpu((metrics * keep[..., None]).sum(1) / count[:, None])
            tables.append(
                frame.assign(
                    model=tag,
                    layer=label,
                    third=region,
                    hidden_norm=vals[:, 0],
                    logit=vals[:, 1],
                    logit_increment=vals[:, 2],
                    gate=vals[:, 3],
                    negative_fraction=vals[:, 4],
                )
            )
            if label == LAYERS[-1]:
                weighted = (
                    (h * keep[..., None]).sum(1)
                    / count[:, None]
                    * head.gate_proj.weight
                )
                check(
                    torch.allclose(
                        weighted.sum(1) + head.gate_proj.bias,
                        (z * keep).sum(1) / count,
                        atol=1e-3,
                        rtol=1e-4,
                    ),
                    "channel mismatch",
                )
                # Batches contain exactly one nominal group and have identical sizes.
                channels.append(
                    pd.DataFrame(
                        dict(
                            model=tag,
                            nominal_length_nt=frame[NT].iloc[0],
                            third=region,
                            channel=np.arange(h.shape[-1]),
                            bias=float(head.gate_proj.bias.item()),
                            contribution=cpu(weighted.mean(0)),
                        )
                    )
                )
    return pd.concat(tables), pd.concat(channels, ignore_index=True)


def batch(models, rows, x, refs, cross, plan, device):
    """Run the two native encoders once. P0, P1 and P3 share their frozen outputs."""
    import torch

    check(
        rows[NT].nunique() == 1 and rows[NT].iloc[0] > 0,
        "expected homogeneous positives",
    )
    x = torch.from_numpy(x).unsqueeze(1).to(device)
    sizes = torch.tensor(
        (rows.chunk_end_sample - rows.chunk_start_sample).to_numpy(), device=device
    )
    mask = torch.arange(x.shape[2], device=device)[None, :] >= sizes[:, None]
    local = torch.tensor(rows.s_local.to_numpy(), device=device, dtype=torch.float32)
    target = torch.tensor(rows[NT].to_numpy(), device=device, dtype=torch.float32)
    frame = rows[[NT]]
    swaps, hidden, channels, grads = [], [], [], []
    for i, tag in enumerate(MODELS):
        model = models[i]
        head = model.length_head
        donor = models[1 - i].length_head
        check(
            not model.training and not any(p.requires_grad for p in model.parameters()),
            "frozen evaluation required",
        )
        with torch.no_grad():
            out = model.forward_poly(x, mask, s_local=local)
            y = out.length
            valid = y.valid_mask
            expected = (
                torch.arange(valid.shape[1], device=device)[None, :]
                < torch.tensor(rows.valid_frames.to_numpy(), device=device)[:, None]
            )
            check(
                torch.equal(valid, expected)
                and torch.equal(valid, ~out.feature_padding_mask),
                "invalid frame alignment",
            )
            ref = refs[tag].loc[rows.index]
            check_prediction(
                ref.predicted_nt.to_numpy(), cpu(y.length_nt), rows[NT].to_numpy(), 10
            )
            gate_sum = (y.frame_poly_prob.double() * valid).sum(1)
            check(
                np.allclose(cpu(gate_sum), ref.gate_sum, rtol=0, atol=0.01),
                "Gate sum drift",
            )
            original = gate_sum / valid.sum(1)
            for swap in SWAPS:
                h = states(head, donor, out.encoder_features, valid, swap)
                result = head.integrate_frames(h[-1], valid, local, y.status_logits)
                mean = (result["frame_poly_prob"].double() * valid).sum(1) / valid.sum(
                    1
                )
                if swap in ("native", "all_tcn"):
                    j = i if swap == "native" else 1 - i
                    saved = cross.loc[rows.index, f"gate_{i}{j}{i}"]
                    check(
                        np.allclose(cpu(mean), saved, atol=1e-4, rtol=0),
                        f"{tag} {swap} differs from previous Gate replay",
                    )
                if swap == "native":
                    check(
                        torch.allclose(result["length_nt"], y.length_nt, atol=0.001)
                        and torch.allclose(
                            result["frame_poly_prob"][valid], y.frame_poly_prob[valid]
                        ),
                        "native drift",
                    )
                    summary, per_channel = features_by_layer(head, h, valid, frame, tag)
                    hidden.append(summary)
                    channels.append(per_channel)
                swaps.append(
                    frame.assign(
                        model=tag,
                        swap=swap,
                        gate=cpu(mean),
                        gate_delta=cpu(mean - original),
                        prediction_nt=cpu(result["length_nt"]),
                        delta_nt=cpu(result["length_nt"] - y.length_nt),
                    )
                )
        # The encoder stays detached. No update, and no optimizer on validation data.
        with torch.enable_grad():
            features = out.encoder_features.detach().requires_grad_(True)
            layers = states(head, donor, features, valid, "native")
            result = head.integrate_frames(layers[-1], valid, local, y.status_logits)
            check(
                torch.allclose(result["length_nt"], y.length_nt, atol=0.001),
                "gradient replay drift",
            )
            obs = gradients(layers, result, target, plan["loss"])
            for label, metrics in zip(LAYERS, obs, strict=True):
                grads.append(frame.assign(model=tag, layer=label, **metrics))
            del layers, result, features
    return tuple(pd.concat(group) for group in (swaps, hidden, channels, grads))


def frozen(src, receipt, plan, panel, refs, cross, entries, out, device):
    """Write paired validation tables. The mean cosine excludes zero-norm pairs."""
    width = plan["settings"]["chunk_size_samples"]
    x = cached_chunks(src, entries, panel, width)
    models = [restore(src, tag, receipt, plan, device) for tag in MODELS]
    pieces = []
    for start in range(0, len(panel), plan["batch"]):
        segment = slice(start, start + plan["batch"])
        pieces.append(
            batch(models, panel.iloc[segment], x[segment], refs, cross, plan, device)
        )
        print("Frozen replay", segment.stop, "/", len(panel))
    swaps, hidden, channels, grads = [
        pd.concat(items) for items in zip(*pieces, strict=True)
    ]
    for key, values, keys in (
        ("p0", swaps, ["swap"]),
        ("p1", hidden, ["layer", "third"]),
        ("p3", grads, ["layer"]),
    ):
        numeric = values.select_dtypes("number").drop(
            columns=["cosine"], errors="ignore"
        )
        check(np.isfinite(numeric.to_numpy()).all(), f"non-finite {key}")
        if key == "p3":
            check(
                np.array_equal(values.both_nonzero, np.isfinite(values.cosine)),
                "invalid cosine",
            )
        save_table(values.reset_index(), out / f"{key}_reads.tsv")
        groups = values.groupby(["model", NT, *keys], sort=False)
        summary = groups.mean(numeric_only=True).join(groups.size().rename("n"))
        save_table(summary.reset_index(), out / f"{key}_summary.tsv")
    channel_summary = channels.groupby(
        ["model", NT, "third", "channel"], as_index=False
    ).mean()
    save_table(channel_summary, out / "p1_channels.tsv")

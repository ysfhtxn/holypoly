"""Share frozen early features and differentiate the original length term per read."""

from contextlib import ExitStack
from dataclasses import fields, replace
from itertools import chain

import numpy as np
import pandas as pd
import torch
from cohort import FILE, NT, check
from measures import save_table
from paired import cached_chunks
from perturb import forward
from replay import status
from window_metrics import ID
from window_replay import restore
from zero_probes import EARLY, validate_probes

from holypoly.models.poly_heads import ReadStatus
from holypoly.training.losses import PolyAuxiliaryLoss, PolyLossWeights


def early_layers(model):
    """Return the front end and first Transformer before 2x upsampling."""
    encoder = model.basecaller.encoder
    return encoder.conv, encoder.transformer_encoder[0]


@torch.no_grad()
def early_batch(model, data, rows, device):
    """Pool [batch,tokens,channels] over ceil(valid_frames/2) valid tokens."""
    x = torch.from_numpy(data[:, None, :]).to(device)
    counts = torch.as_tensor((rows.valid_frames.to_numpy() + 1) // 2, device=device)
    result = {}
    for name, layer in zip(EARLY, early_layers(model), strict=True):
        x = layer(x)
        check(
            x.ndim == 3 and x.size(0) == len(rows) and counts.max() <= x.size(1),
            "unexpected early feature layout",
        )
        valid = torch.arange(x.size(1), device=device)[None, :] < counts[:, None]
        pooled = x.masked_fill(~valid[..., None], 0).sum(1) / counts[:, None]
        result[name] = pooled.cpu().numpy()
    return result


def extract(job, models, raw, device):
    """Require identical early weights and verify sharing against a second forward."""
    a, b = models.values()
    for left, right in zip(early_layers(a), early_layers(b), strict=True):
        x, y = left.state_dict(), right.state_dict()
        check(
            x.keys() == y.keys() and all(torch.equal(x[k], y[k]) for k in x),
            "cannot share early features across different endpoints",
        )
    batch = job.plan["batch"]
    rows = job.natural
    order = job.selected.index.get_indexer(rows.index)
    check((order >= 0).all(), "missing early read")
    blocks = []
    for start in range(0, len(rows), batch):
        sl = slice(start, start + batch)
        data = raw[order[sl]]
        values = early_batch(a, data, rows.iloc[sl], device)
        if not start:
            other = early_batch(b, data, rows.iloc[sl], device)
            check(
                all(np.allclose(values[k], other[k], rtol=0, atol=1e-6) for k in EARLY),
                "early feature sharing check failed",
            )
        blocks.append(values)
        if start % 512 == 0 or start + batch >= len(rows):
            print("Early vectors", min(start + batch, len(rows)), "/", len(rows))
    matrices = {k: np.concatenate([b[k] for b in blocks]) for k in EARLY}
    check(
        all(np.isfinite(x).all() for x in matrices.values()), "invalid early features"
    )
    with (job.out / "early_features.npz").open("xb") as stream:
        np.savez(stream, read_ids=rows.index.to_numpy(dtype=str), **matrices)
    return matrices


def gradient_groups(model):
    """Select the trainable length path only, keeping alpha separate from Gate."""
    head = model.length_head
    last = model.basecaller.encoder.transformer_encoder[-1]
    modules = dict(gate=head.gate_proj, tcn=head.blocks[-1], transformer=last)
    params = dict(
        gate=tuple(head.gate_proj.parameters()),
        tcn=tuple(chain(head.projection.parameters(), head.blocks.parameters())),
        transformer=tuple(last.parameters()),
        log_alpha=(head.log_alpha,),
    )
    return modules, params


def l2(tensors):
    """Use float64 norms so tiny nonzero float32 gradients remain observable."""
    return torch.stack([v.double().square().sum() for v in tensors]).sum().sqrt()


def batch_forward(model, modules, data, rows, device, batch):
    """Preserve the archived inference shape even for a partial diagnostic panel."""
    # Bonito v5 in eval mode has independent reads. Repeat the final input only
    # to fill unused batch slots, which are never selected for loss or reporting.
    slots = np.minimum(np.arange(batch), len(rows) - 1)
    speed = torch.tensor(
        rows.s_local.to_numpy()[slots], dtype=torch.float32, device=device
    )
    captured = {}
    with ExitStack() as stack:
        for name, module in modules.items():

            def grab(_mod, _args, output, key=name):
                """Retain the connected activation, including the pre-sigmoid logit."""
                captured[key] = output

            stack.enter_context(module.register_forward_hook(grab))
        out = forward(model, data[slots], rows.samples.to_numpy()[slots], speed)
    check(set(captured) == set(modules), "missing gradient hook")
    return out, [captured[key] for key in modules], speed


def read_output(out, sl):
    """Slice the batch axis without detaching the loss from the original graph."""

    def select(part):
        """Keep scalar integral parameters and optional fields unchanged."""
        updates = {}
        for field in fields(part):
            value = getattr(part, field.name)
            if isinstance(value, torch.Tensor) and value.ndim:
                updates[field.name] = value[sl]
        return replace(part, **updates)

    return replace(
        select(out), length=select(out.length), location=select(out.location)
    )


def one_gradient(
    model, tag, row, criterion, params, batch_out, captured, speed, index, retain
):
    """Differentiate a single selected loss, without a batch reduction."""
    sl = slice(index, index + 1)
    out = read_output(batch_out, sl)
    target = getattr(row, NT)
    label = ReadStatus.ZERO_NT if target == 0 else ReadStatus.POLY_PRESENT
    device = speed.device
    length = out.length
    valid = length.valid_mask
    prediction = length.length_nt
    call = status(out)[0]
    gate = length.frame_poly_prob
    drift = abs(prediction.item() - getattr(row, tag + "_predicted_nt"))
    gate_drift = abs(
        gate[valid].double().sum().item() - getattr(row, tag + "_gate_frames")
    )
    check(
        valid.sum().item() == row.valid_frames
        and drift <= 0.01
        and gate_drift <= 0.01
        and call == getattr(row, tag + "_status"),
        f"{tag} native drift: length {drift:.6g} nt, Gate {gate_drift:.6g} frames, "
        f"status {call} vs {getattr(row, tag + '_status')}, "
        f"group={row.group}, pair={row.pair}, batch={len(speed)}, slot={index}",
    )
    terms = criterion(
        out,
        torch.full_like(valid, -100, dtype=torch.long),
        prediction.new_tensor([target]),
        torch.tensor([int(label)], device=device),
    )
    loss = terms["weighted_length_loss"]
    check(terms["length_examples"].item() == 1, "missing length target")
    activations = [batch_out.length.length_nt, *captured]
    grads = torch.autograd.grad(
        loss,
        [*activations, *chain.from_iterable(params.values())],
        retain_graph=retain,
    )
    check(
        all(
            not torch.count_nonzero(g[:index])
            and not torch.count_nonzero(g[index + 1 :])
            for g in grads[:4]
        ),
        "gradient crossed a read boundary",
    )
    dy, dz, dtcn, dlast = (g[sl] for g in grads[:4])
    dz = dz.squeeze(-1)
    config = model.length_head.integral_config
    scale = config.poly_stride / speed[sl].clamp(*config.s_local_clamp)
    expected = dy * scale * length.frame_rate * gate * (1 - gate) * valid
    check(
        torch.allclose(dz, expected, atol=1e-12, rtol=1e-5)
        and not torch.count_nonzero(dz[~valid])
        and not torch.count_nonzero(dtcn[~valid])
        and torch.allclose(
            grads[-1].reshape(-1), dy * prediction, atol=1e-5, rtol=1e-5
        ),
        "length chain rule or padding violated",
    )
    measures = dict(
        weighted_loss=loss.detach(),
        d_loss_d_nt=dy[0],
        gate_grad_l2=l2([dz]),
        gate_grad_abs_sum=dz.double().abs().sum(),
        gate_grad_zero_fraction=dz[valid].eq(0).double().mean(),
        tcn_grad_l2=l2([dtcn]),
        transformer_grad_l2=l2([dlast]),
        d_loss_d_log_alpha=grads[-1].reshape(()),
    )
    offset = len(activations)
    for key, values in params.items():
        measures[key + "_param_l2"] = l2(grads[offset : offset + len(values)])
        offset += len(values)
    numbers = torch.stack(list(measures.values())).detach().cpu().numpy()
    check(np.isfinite(numbers).all(), "nonfinite length gradient")
    return dict(
        read_id=row.Index,
        model=tag,
        group=row.group,
        pair=row.pair,
        forward_batch=len(speed),
        batch_slot=index,
        nominal_length_nt=target,
        quality_tier=row.quality_tier,
        samples=row.samples,
        valid_frames=row.valid_frames,
        s_local=row.s_local,
        predicted_nt=prediction.item(),
        status=call,
        drift_nt=drift,
        gate_drift_frames=gate_drift,
        **dict(zip(measures, numbers, strict=True)),
    )


@torch.enable_grad()
def gradients(job, model, tag, raw, device):
    """Enable only required parameter gradients temporarily, restoring flags on exit."""
    criterion = PolyAuxiliaryLoss(PolyLossWeights(**job.plan["loss"]))
    rows = job.gradients
    modules, params = gradient_groups(model)
    batch = job.plan["batch"]
    order = job.selected.index.get_indexer(rows.index)
    check(batch > 0 and (order >= 0).all(), "invalid gradient batch or read order")
    check(
        not model.training and not any(p.requires_grad for p in model.parameters()),
        "expected frozen evaluation model",
    )
    results = []
    with ExitStack() as stack:
        for p in chain.from_iterable(params.values()):
            stack.callback(p.requires_grad_, False)
            p.requires_grad_(True)
        for start in range(0, len(rows), batch):
            sl = slice(start, start + batch)
            block = rows.iloc[sl]
            out, captured, speed = batch_forward(
                model, modules, raw[order[sl]], block, device, batch
            )
            for index, row in enumerate(block.itertuples()):
                record = one_gradient(
                    model,
                    tag,
                    row,
                    criterion,
                    params,
                    out,
                    captured,
                    speed,
                    index,
                    index + 1 < len(block),
                )
                record["above_training_cap"] = record[NT] > job.controls[tag]["cap_nt"]
                results.append(record)
            del out, captured
            print(tag, "length gradients", len(results), "/", len(rows))
    check(
        all(not p.requires_grad and p.grad is None for p in model.parameters()),
        "residual parameter gradients",
    )
    return pd.DataFrame(results)


def replay(job, device):
    """Load the requested native chunks once, sharing them between both endpoints."""
    raw = cached_chunks(
        job.src, job.entries, job.selected, job.plan["settings"]["chunk_size_samples"]
    )
    models = {tag: restore(job, tag, mode, device) for tag, mode in job.arms}
    check(
        all(
            not m.training
            and m.basecaller.stride == 6
            and m.basecaller.encoder.upsample.scale_factor == 2
            and m.length_head.integral_config.rate_beta == 0
            and not m.length_head.integral_config.use_exit_bias
            for m in models.values()
        ),
        "unsupported endpoints",
    )
    if job.early:
        validate_probes(job, extract(job, models, raw, device))
    if job.gradients is not None:
        save_table(
            job.gradients[[NT, FILE, "role", "group", "pair"]].reset_index(),
            job.out / "p5_panel.tsv",
        )
        df = pd.concat(
            [gradients(job, m, k, raw, device) for k, m in models.items()],
            ignore_index=True,
        )
        df["zero_gate_grad"] = df.gate_grad_l2.eq(0)
        df["zero_transformer_grad"] = df.transformer_param_l2.eq(0)
        df["abs_d_loss_d_nt"] = df.d_loss_d_nt.abs()
        save_table(df, job.out / "p5_reads.tsv")
        keys = ["model", "group"]
        stats = df.groupby(keys)
        fields = [
            "weighted_loss",
            "abs_d_loss_d_nt",
            "gate_grad_l2",
            "gate_grad_abs_sum",
            "gate_grad_zero_fraction",
            "tcn_grad_l2",
            "transformer_grad_l2",
            "gate_param_l2",
            "tcn_param_l2",
            "transformer_param_l2",
            "log_alpha_param_l2",
        ]
        report = (
            stats[fields]
            .median()
            .add_prefix("median_")
            .join(
                stats.agg(
                    n=(ID, "size"),
                    zero_gate_grad_n=("zero_gate_grad", "sum"),
                    zero_transformer_grad_n=("zero_transformer_grad", "sum"),
                    max_drift_nt=("drift_nt", "max"),
                )
            )
        )
        save_table(report.reset_index(), job.out / "p5_summary.tsv")

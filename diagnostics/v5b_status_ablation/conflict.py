"""P2. Decompose the real shared CE gradient before optimizer clipping."""

import numpy as np
import pandas as pd
import torch
from cohort import check
from probe import pooling

from holypoly.training.data import collate_poly_training_examples
from holypoly.training.engine import _batch_to_device
from holypoly.training.joint_engine import reference_crf_loss, sequence_scores
from holypoly.training.losses import PolyAuxiliaryLoss, PolyLossWeights


def contributions(output, status):
    """Return two vector-Jacobian products at the same shared softmax residual."""
    loc = output.location.status_logits
    length = output.length.status_logits
    dl, dh = torch.autograd.grad(status, (loc, length), retain_graph=True)
    # Only the derivative of these scalar products is used.
    return (loc * dl.detach()).sum(), (length * dh.detach()).sum()


def gradient_metrics(groups, losses):
    """Compute norms and angles in parameter space, distinguishing missing paths."""
    params = [p for group in groups.values() for p in group]
    check(
        len(params) == len(set(params)) and all(p.requires_grad for p in params),
        "invalid gradient groups",
    )
    check(all(torch.isfinite(loss) for loss in losses.values()), "nonfinite loss")
    gradients = {}
    for key, loss in losses.items():
        values = torch.autograd.grad(
            loss, params, allow_unused=True, retain_graph=key != list(losses)[-1]
        )
        gradients[key] = dict(zip(params, values, strict=True))
    results = []
    for module, group in groups.items():
        vectors = {name: [g[p] for p in group] for name, g in gradients.items()}
        vectors["status"] = [
            a if b is None else b if a is None else a + b
            for a, b in zip(vectors["via_location"], vectors["via_length"], strict=True)
        ]
        norms = {}
        for key, parts in vectors.items():
            valid = [v for v in parts if v is not None]
            if valid:
                norm = float(sum(v.double().square().sum() for v in valid).sqrt())
                check(np.isfinite(norm), "nonfinite gradient")
                norms[key] = norm
        for a, b in [
            ("regression", "status"),
            ("regression", "via_location"),
            ("regression", "via_length"),
            ("via_location", "via_length"),
            ("regression", "basecall"),
            ("status", "basecall"),
        ]:
            na, nb = norms.get(a), norms.get(b)
            cos = np.nan
            if na and nb:
                dot = sum(
                    (x.double() * y).sum()
                    for x, y in zip(vectors[a], vectors[b], strict=True)
                    if x is not None and y is not None
                )
                cos = float(dot) / (na * nb)
            results.append(
                dict(
                    module=module,
                    left=a,
                    right=b,
                    left_connected=na is not None,
                    right_connected=nb is not None,
                    left_norm=na,
                    right_norm=nb,
                    cosine=cos,
                    relative_norm=nb / na if na and nb is not None else np.nan,
                )
            )
    return results


def diagnose(model, mode, datasets, slots, cfg, loss_config, device, tag):
    """Use fixed paired train batches in eval mode, with no optimization or dropout."""
    model.eval()
    head = model.length_head
    groups = {
        "encoder_tail": [p for p in model.basecaller.parameters() if p.requires_grad],
        "length_tcn": [*head.projection.parameters(), *head.blocks.parameters()],
        "integral": [
            *head.gate_proj.parameters(),
            *head.rate_proj.parameters(),
            head.log_alpha,
        ],
        "length_classifier": list(head.status_classifier.parameters()),
        "location": list(model.location_head.parameters()),
    }
    params = {p for group in groups.values() for p in group}
    check(params == set(model.trainable_parameters()), "unexpected trainable paths")
    width = cfg["length_batch_size"]
    criterion = PolyAuxiliaryLoss(PolyLossWeights(**loss_config))
    data = datasets["length_train"]
    results = []
    for slot in slots:
        selection = range(slot * width, min((slot + 1) * width, len(data)))
        batch = collate_poly_training_examples(
            [data[i] for i in selection], supervise_status=True, require_s_local=True
        )
        batch = _batch_to_device(batch, device)
        with pooling(head, mode):
            output = model.forward_poly(
                batch.signal, batch.raw_padding_mask, s_local=batch.s_local
            )
        terms = criterion(
            output, batch.location_targets, batch.true_length_nt, batch.status_targets
        )
        loc, length = contributions(output, terms["weighted_status_loss"])
        example = datasets["sequence_train"][slot]
        base = reference_crf_loss(
            model, sequence_scores(model, example, device), example, device
        )
        losses = dict(
            regression=terms["weighted_length_loss"],
            via_location=loc,
            via_length=length,
            basecall=cfg["lambda_basecall"] * base,
        )
        for row in gradient_metrics(groups, losses):
            results.append(
                dict(
                    model=tag,
                    batch_index=slot,
                    n=len(selection),
                    zeros=int(batch.true_length_nt.eq(0).sum()),
                    **row,
                )
            )
        check(all(p.grad is None for p in params), "gradient accumulation during audit")
        del output, terms, losses, base, loc, length
    return pd.DataFrame(results)


def aggregate(frame):
    """Count conflicts only among batches where both gradient norms are positive."""
    data = frame.copy()
    data["negative"] = data.cosine.lt(0)
    keys = ["model", "module", "left", "right"]
    summary = (
        data.groupby(keys, sort=False)
        .agg(
            batches=("batch_index", "size"),
            left_paths=("left_connected", "sum"),
            right_paths=("right_connected", "sum"),
            comparable=("cosine", "count"),
            negative=("negative", "sum"),
            median_cosine=("cosine", "median"),
            median_left_norm=("left_norm", "median"),
            median_right_norm=("right_norm", "median"),
            median_ratio=("relative_norm", "median"),
        )
        .reset_index()
    )
    summary["conflict_fraction"] = summary.negative / summary.comparable.replace(
        0, np.nan
    )
    return summary

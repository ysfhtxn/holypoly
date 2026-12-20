"""Read-only probes for the sum-pooled classifier and bounded integral head."""

from contextlib import ExitStack, contextmanager
from itertools import combinations

import numpy as np
import torch
from cohort import check

from holypoly.models.tcn_heads import _encode
from holypoly.training.joint_engine import reference_crf_loss, sequence_scores
from holypoly.training.losses import PolyAuxiliaryLoss, PolyLossWeights


@contextmanager
def capture(head):
    """Capture actual Linear inputs and outputs, removing hooks even on failure."""
    observed = {}

    def tap(name):
        """Keep tensors for the current validation batch only."""

        def observe(module, inputs, output):
            """Observe without replacing any model output."""
            observed[name] = (inputs[0], output)

        return observe

    with ExitStack() as stack:
        for name, module in [
            ("gate", head.gate_proj),
            ("rate", head.rate_proj),
            ("first", head.status_classifier[0]),
            ("last", head.status_classifier[-1]),
        ]:
            stack.callback(module.register_forward_hook(tap(name)).remove)
        yield observed


def effective_rank(hidden):
    """Entropy rank of the centered valid [time,channel] feature matrix."""
    vals = np.linalg.svd(hidden - hidden.mean(axis=0), compute_uv=False)
    vals = vals[vals > 0].astype(float)
    if not len(vals):
        return 0.0
    prob = vals / vals.sum()
    return float(np.exp(-np.dot(prob, np.log(prob))))


def statistics(head, obs, y):
    """Reduce float32 valid frames only. No padded frame contributes to summaries."""
    hidden, gate = obs["gate"]
    pooled, pre = obs["first"]
    gelu, logits = obs["last"]
    mask = y.valid_mask
    rate = obs["rate"][1].squeeze(-1)
    gate = gate.squeeze(-1)
    check(
        torch.equal(pooled, hidden.masked_fill(~mask[..., None], 0).sum(1)),
        "unexpected pooling",
    )
    check(
        torch.equal(logits, y.status_logits)
        and torch.allclose(gate.sigmoid()[mask], y.frame_poly_prob[mask]),
        "hook mismatch",
    )
    # Last bias is constant per checkpoint, before fusion with location logits.
    residual = (logits - head.status_classifier[-1].bias).norm(dim=-1)
    scaled = head.status_classifier(pooled / mask.sum(1, keepdim=True))
    scaled_diff = (scaled - head.status_classifier[-1].bias).norm(dim=-1)
    frames = (
        torch.cat([hidden, gate[..., None], rate[..., None]], dim=-1)[mask]
        .cpu()
        .numpy()
    )
    counts = mask.sum(1).tolist()
    result = []
    for i, hgr in enumerate(np.split(frames, np.cumsum(counts)[:-1])):
        h = hgr[:, :-2]
        row = dict(
            valid_frames=len(h),
            hidden_mean=h.mean(),
            hidden_sd=h.std(),
            hidden_abs_max=np.abs(h).max(),
            channel_variance=h.var(axis=0).mean(),
            effective_rank=effective_rank(h),
            pooled_norm=float(pooled[i].norm()),
            pre_min=float(pre[i].min()),
            pre_max=float(pre[i].max()),
            pre_negative_fraction=float((pre[i] < 0).float().mean()),
            gelu_near_zero=float((gelu[i].abs() < 1e-6).float().mean()),
            gelu_all_zero=int(torch.count_nonzero(gelu[i]) == 0),
            bias_distance=float(residual[i]),
            bias_only=int(residual[i] == 0),
            mean_pool_bias_distance=float(scaled_diff[i]),
            gate_mean=float(y.frame_poly_prob[i, mask[i]].mean()),
            length_nt=float(y.length_nt[i]),
        )
        for key, column in [("gate", hgr[:, -2]), ("rate", hgr[:, -1])]:
            for threshold in [5, 10, 20]:
                row[f"{key}_abs_gt{threshold}"] = (np.abs(column) > threshold).mean()
            row[key + "_mean_logit"] = column.mean()
            for q, v in zip(
                [5, 50, 95], np.percentile(column, [5, 50, 95]), strict=True
            ):
                row[f"{key}_p{q}"] = v
        prob = gate[i, mask[i]].sigmoid()
        row["sigmoid_slope"] = float((prob * (1 - prob)).mean())
        row["tanh_slope"] = float((1 - rate[i, mask[i]].tanh().square()).mean())
        check(np.isfinite(list(row.values())).all(), "nonfinite probe")
        result.append(row)
    return result


def cross_heads(head2, head3, features2, features3, mask):
    """Cross C2/C3 encoder features, TCN and projection on aligned valid frames."""
    valid = ~mask
    hidden = {}
    metrics = {}
    heads = {"2": head2, "3": head3}
    for enc, features in [("2", features2), ("3", features3)]:
        for tcn, head in heads.items():
            h = _encode(head.projection, head.blocks, features, mask)
            hidden[enc + tcn] = h
            for proj, other in heads.items():
                gates = other.gate_proj(h).squeeze(-1).sigmoid()
                metrics["gate_" + enc + tcn + proj] = (gates * valid).sum(
                    1
                ) / valid.sum(1)
    for label, first, last in [
        ("encoder", features2, features3),
        ("hidden", hidden["22"], hidden["33"]),
    ]:
        pair = [v.masked_fill(mask[..., None], 0).flatten(1) for v in (first, last)]
        metrics[label + "_cosine"] = torch.nn.functional.cosine_similarity(*pair)
        metrics[label + "_norm_ratio"] = pair[1].norm(dim=1) / pair[0].norm(
            dim=1
        ).clamp_min(1e-12)
    return {k: v.cpu().numpy() for k, v in metrics.items()}


def gradient_rows(losses, groups):
    """Weighted pre-clipping norms/cosines. Missing paths stay distinct from zero."""
    params = [p for values in groups.values() for p in values]
    grads = {}
    for name, value in losses.items():
        fields = torch.autograd.grad(
            value, params, allow_unused=True, retain_graph=name == "length"
        )
        grads[name] = dict(zip(params, fields, strict=True))
    for group, values in groups.items():
        row = {"module": group}
        for name, g in grads.items():
            active = [g[p] for p in values if g[p] is not None]
            row[name + "_connected"] = bool(active)
            if active:
                norm = sum(v.double().square().sum() for v in active).sqrt()
                check(torch.isfinite(norm), "nonfinite gradient")
                row[name + "_norm"] = float(norm)
        for a, b in combinations(losses, 2):
            scale = row.get(a + "_norm", 0) * row.get(b + "_norm", 0)
            if scale:
                dot = sum(
                    (grads[a][p].double() * grads[b][p]).sum()
                    for p in values
                    if grads[a][p] is not None and grads[b][p] is not None
                )
                row[a + "_" + b + "_cos"] = float(dot) / scale
        yield row


def gradients(model, batch, sequence, loss_cfg, weight, device):
    """One fixed train batch in eval mode, with no optimizer or buffer updates."""
    head = model.length_head
    groups = {
        "encoder_tail": [p for p in model.basecaller.parameters() if p.requires_grad],
        "length_tcn": [*head.projection.parameters(), *head.blocks.parameters()],
        "gate": list(head.gate_proj.parameters()),
        "rate": list(head.rate_proj.parameters()),
        "alpha": [head.log_alpha],
        "status_first": list(head.status_classifier[0].parameters()),
        "status_last_weight": [head.status_classifier[-1].weight],
        "status_last_bias": [head.status_classifier[-1].bias],
        "location_branch": list(model.location_head.parameters()),
    }
    params = [p for group in groups.values() for p in group]
    check(
        not model.training
        and len(params) == len(set(params))
        and set(params) == set(model.trainable_parameters()),
        "unexpected gradient paths",
    )
    output = model.forward_poly(
        batch.signal.to(device),
        batch.raw_padding_mask.to(device),
        s_local=batch.s_local.to(device),
    )
    terms = PolyAuxiliaryLoss(PolyLossWeights(**loss_cfg))(
        output,
        batch.location_targets.to(device),
        batch.true_length_nt.to(device),
        batch.status_targets.to(device),
    )
    scores = sequence_scores(model, sequence, device)
    losses = dict(
        length=terms["weighted_length_loss"],
        status=terms["weighted_status_loss"],
        basecall=weight * reference_crf_loss(model, scores, sequence, device),
    )
    check(all(torch.isfinite(v) for v in losses.values()), "nonfinite loss")
    rows = list(gradient_rows(losses, groups))
    check(all(p.grad is None for p in params), "unexpected accumulated gradients")
    return rows

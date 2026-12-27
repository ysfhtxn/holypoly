"""Pair-held-out representation contrasts and direct Gate/Status comparisons."""

from contextlib import ExitStack

import numpy as np
import pandas as pd
import torch
from cohort import CLASSES, NT, check
from curves import summarize
from insertions import observe
from measures import save_table


def contrast(features):
    """Cosine of each positive-minus-zero difference to the other pairs' mean."""
    matrix = np.asarray(features, dtype=np.float64)
    check(
        matrix.ndim == 2
        and len(matrix) >= 4
        and len(matrix) % 2 == 0
        and np.isfinite(matrix).all(),
        "invalid paired vectors",
    )
    diff = matrix[1::2] - matrix[::2]
    # Exclude both reads in the current pair. Zero directions carry no evidence.
    other = np.stack([np.delete(diff, i, axis=0).mean(0) for i in range(len(diff))])
    norm = np.linalg.norm(diff, axis=1) * np.linalg.norm(other, axis=1)
    return np.divide(
        (diff * other).sum(1), norm, out=np.zeros_like(norm), where=norm > 0
    )


def collect(model, rows, raw, speed, features):
    """Pool only valid [B,T,C] activations and retain raw pre-sigmoid Gate scores."""
    enc = model.basecaller.encoder
    layers = {"conv": (enc.conv, 2)}
    for depth, layer in enumerate(enc.transformer_encoder.children(), 1):
        layers[f"transformer_{depth}"] = (layer, 2)
    layers["upsample"] = (enc.upsample, 1)
    for branch, head in (
        ("location", model.location_head),
        ("length", model.length_head),
    ):
        layers[branch + "_projection"] = (head.projection, 1)
        for index, block in enumerate(head.blocks, 1):
            layers[f"{branch}_block_{index}"] = (block, 1)
    frames = torch.tensor(rows.valid_frames.to_numpy(), device=speed.device)
    pooled = {}
    logits = []
    with ExitStack() as stack:
        if features:
            for name, (layer, stride) in layers.items():

                def keep(_module, _inputs, state, key=name, scale=stride):
                    """Mean over valid frames, or valid two-frame Transformer tokens."""
                    count = (frames + scale - 1) // scale
                    mask = (
                        torch.arange(state.shape[1], device=state.device)[None, :]
                        < count[:, None]
                    )
                    pooled[key] = (
                        state.masked_fill(~mask[..., None], 0).sum(1) / count[:, None]
                    )

                stack.enter_context(layer.register_forward_hook(keep))

        def grab(_module, _args, state):
            """Save the model's actual logits before sigmoid."""
            logits.append(state.squeeze(-1))

        stack.enter_context(model.length_head.gate_proj.register_forward_hook(grab))
        obs = observe(model, raw, rows.samples.to_numpy(), speed)
    check(
        len(logits) == 1 and (not features or set(pooled) == set(layers)),
        "missing paired feature",
    )
    pre = logits[0]
    valid = obs.out.length.valid_mask
    prob = obs.out.length.frame_poly_prob
    check(
        pre.shape == valid.shape
        and torch.equal(valid.sum(1), frames)
        and torch.allclose(pre.sigmoid()[valid], prob[valid], atol=1e-6, rtol=0),
        "wrong Gate logits or padding",
    )
    for key, state in (("gate_logit", pre), ("gate_probability", prob)):
        values = state.masked_fill(~valid, 0.0).double()
        pooled[key] = (values.sum(1) / frames)[:, None]
        # Separate upsampling phases, excluding a possible partial final pair.
        complete = (frames // 2) * 2
        keep_pair = (
            torch.arange(state.shape[1], device=state.device)[None, :]
            < complete[:, None]
        )
        paired = values.masked_fill(~keep_pair, 0.0)
        pooled[key + "_phase"] = torch.stack(
            [
                paired[:, phase::2].sum(1) / (frames // 2).clamp_min(1)
                for phase in (0, 1)
            ],
            1,
        )
    location = obs.out.location.status_logits
    length = obs.out.length.status_logits
    for key, state in (
        ("location", location),
        ("length", length),
        ("shared", location + length),
    ):
        pooled[key + "_status_logits"] = state
    return obs, {key: value.cpu().numpy() for key, value in pooled.items()}


def records(base, name, delta):
    """Score exact ties as half and keep signed margins separately."""
    check(np.isfinite(delta).all(), "nonfinite matched contrast")
    return base.assign(
        feature=name,
        delta=delta,
        win=delta > 0,
        tie=delta == 0,
        pair_score=(delta > 0).astype(float) + 0.5 * (delta == 0),
    )


def direct(base, collected, predicted, calls):
    """Keep the direction fixed for scalar readouts, including status margins."""
    gate = collected["gate_probability"][:, 0]
    left = calls[::2]
    right = calls[1::2]
    base = base.assign(
        zero_status=left,
        positive_status=right,
        zero_called_zero=left == "zero_nt",
        positive_called_zero=right == "zero_nt",
        zero_failure=left == "failure",
        positive_failure=right == "failure",
        zero_regression_gt10=predicted[::2] > 10,
        zero_status_gt10=(left == "zero_nt") & (predicted[::2] > 10),
        gate_tied=abs(gate[::2] - gate[1::2]) <= 0.001,
        both_status_agree=(left == "zero_nt") & (right == "poly_present"),
    )
    values = {
        "gate_logit_mean": collected["gate_logit"][:, 0],
        "gate_mean": gate,
        "prediction_nt": predicted,
    }
    for branch in ("location", "length", "shared"):
        logits = collected[branch + "_status_logits"].astype(float)
        values[branch + "_present_minus_zero"] = (
            logits[:, CLASSES.index("poly_present")]
            - logits[:, CLASSES.index("zero_nt")]
        )
    for key, value in values.items():
        left, right = value[::2], value[1::2]
        yield records(base, key, right - left).assign(
            zero_value=left, positive_value=right
        )


def paired_replay(model, tag, job, raw, device, contrasts):
    """Observe each matched validation pair exactly once, sharing P4/P5 forwards."""
    rows = job.full.loc[job.pair_ids]
    batch = job.plan["batch"]
    check(
        len(rows) == len(raw) == 2 * len(job.pairs)
        and np.array_equal(rows.index[::2], job.pairs.left_id)
        and np.array_equal(rows.index[1::2], job.pairs.right_id),
        "changed pair ordering",
    )
    vectors = []
    predictions = []
    statuses = []
    for start in range(0, len(rows), batch):
        sl = slice(start, start + batch)
        group = rows.iloc[sl]
        speed = torch.tensor(
            group.s_local.to_numpy(), device=device, dtype=torch.float32
        )
        obs, current = collect(model, group, raw[sl], speed, "p4" in contrasts)
        check(
            np.allclose(obs.values, group[tag + "_predicted_nt"], atol=0.01, rtol=0)
            and np.array_equal(obs.calls, group[tag + "_status"])
            and np.allclose(
                [g.sum() for g, _ in obs.frames],
                group[tag + "_gate_frames"],
                atol=0.01,
                rtol=0,
            ),
            "paired control drift from stage V",
        )
        vectors.append(current)
        predictions.append(obs.values)
        statuses.append(obs.calls)
    collected = {
        name: np.concatenate([v[name] for v in vectors]) for name in vectors[0]
    }
    base = job.pairs.assign(
        model=tag,
        positive_nominal_nt=rows[NT].to_numpy()[1::2],
        samples=rows.samples.to_numpy()[::2],
        valid_frames=rows.valid_frames.to_numpy()[::2],
    )
    if "p4" in contrasts:
        for name, matrix in collected.items():
            contrasts["p4"].append(records(base, name, contrast(matrix)))
    if "p5" in contrasts:
        contrasts["p5"].extend(
            direct(
                base, collected, np.concatenate(predictions), np.concatenate(statuses)
            )
        )
    print(tag, "matched zero/positive", len(base), "pairs")


def publish_contrasts(job, contrasts):
    """Summarize paired differences and per-branch status disagreements."""
    for stage, blocks in contrasts.items():
        df = pd.concat(blocks, ignore_index=True)
        check(
            not df.duplicated(["model", "pair", "feature"]).any()
            and df.groupby(["model", "feature"]).size().eq(len(job.pairs)).all()
            and set(df.model) == {tag for tag, _ in job.arms},
            "incomplete matched probes",
        )

        save_table(df, job.out / f"{stage}_pairs.tsv")
        fields = ["win", "tie", "pair_score", "delta"]
        if stage == "p5":
            fields += [
                "zero_value",
                "positive_value",
                "zero_called_zero",
                "positive_called_zero",
                "zero_failure",
                "positive_failure",
                "zero_regression_gt10",
                "zero_status_gt10",
                "gate_tied",
                "both_status_agree",
            ]
        save_table(
            summarize(df, ["model", "feature"], fields),
            job.out / f"{stage}_summary.tsv",
        )
        save_table(
            summarize(df, ["model", "feature", "positive_nominal_nt"], fields),
            job.out / f"{stage}_by_length.tsv",
        )

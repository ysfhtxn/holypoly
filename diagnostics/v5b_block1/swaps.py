"""Frozen bidirectional interventions in the length TCN. All inputs stay paired."""

import numpy as np
import pandas as pd
from cohort import NT, check
from measures import check_prediction, save_table
from paired import MODELS, cached_chunks, restore

PARTS = {
    "conv1": ("conv1",),
    "conv2": ("conv2",),
    "both_conv": ("conv1", "conv2"),
    "both_norm": ("norm1", "norm2"),
}
SCALES = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5)
BLENDS = (0.0, 0.25, 0.5, 0.75, 1.0)


def variants(stages):
    """Declare named controls. Shared entries are computed only once per batch."""
    result = {}
    if "p0" in stages:
        result["p0"] = ["native", *PARTS, "skip_only", "block1"]
    if "p1" in stages:
        result["p1"] = ["native", "block1", "block4", "joint"]
    if "p2" in stages:
        result["p2"] = [f"scale_{s:g}" for s in SCALES] + [
            f"blend_{s:g}" for s in BLENDS
        ]
    return result


def first_blocks(head, donor, x, valid, names):
    """Return [B,T,C] hidden states at Block 1 exit, isolating learned residuals."""
    import torch

    check(not head.training and not donor.training, "frozen heads required")
    check(len(head.blocks) == len(donor.blocks) == 4, "unexpected TCN")
    mask = ~valid
    h = head.projection(x.masked_fill(mask[..., None], 0.0)).masked_fill(
        mask[..., None], 0.0
    )
    first = head.blocks[0]
    other = donor.blocks[0]
    base = first(h, mask)
    alternate = other(h, mask)
    outputs = dict(
        native=base, block1=alternate, skip_only=h, block4=base, joint=alternate
    )
    for name, keys in PARTS.items():
        if name in names:
            weights = {
                key: value
                for key, value in other.named_parameters()
                if key.split(".")[0] in keys
            }
            check(len(weights) == 2 * len(keys), "unexpected Block 1 parameters")
            outputs[name] = torch.func.functional_call(first, weights, (h, mask))
    if "scale_0" in names:
        for s in SCALES:
            outputs[f"scale_{s:g}"] = base if s == 1 else h + s * (base - h)
        for s in BLENDS:
            outputs[f"blend_{s:g}"] = torch.lerp(base, alternate, s)
    return outputs


def batch(models, rows, inputs, previous, plan, stages, device):
    """Keep both encoders, read speeds and output heads fixed in their own arm."""
    import torch

    x = torch.from_numpy(inputs).unsqueeze(1).to(device)
    sizes = torch.tensor(
        (rows.chunk_end_sample - rows.chunk_start_sample).to_numpy(), device=device
    )
    pad = torch.arange(x.shape[2], device=device)[None, :] >= sizes[:, None]
    local = torch.tensor(rows.s_local.to_numpy(), device=device, dtype=torch.float32)
    names = list(dict.fromkeys(k for keys in variants(stages).values() for k in keys))
    controls = ["native", "block1", "block4"]
    tables = []
    for i, tag in enumerate(MODELS):
        model = models[i]
        head = model.length_head
        donor = models[1 - i].length_head
        output = model.forward_poly(x, pad, s_local=local)
        y = output.length
        valid = y.valid_mask
        n = valid.sum(1)
        check(
            torch.equal(valid, ~output.feature_padding_mask)
            and np.array_equal(n.cpu().numpy(), rows.valid_frames.to_numpy()),
            "invalid padding",
        )
        before = first_blocks(head, donor, output.encoder_features, valid, names)
        gate0 = (y.frame_poly_prob.double() * valid).sum(1) / n
        for key in dict.fromkeys(controls + names):
            h = before[key]
            for j in (1, 2, 3):
                owner = donor if j == 3 and key in ("block4", "joint") else head
                h = owner.blocks[j](h, ~valid)
            values = head.integrate_frames(h, valid, local, y.status_logits)
            gate = values["frame_poly_prob"].double() * valid
            rate = values["frame_rate"].double()
            pred = values["length_nt"]
            gate_sum = gate.sum(1)
            check(
                torch.isfinite(pred).all() and (gate_sum >= 0).all(), "invalid integral"
            )
            avg = gate_sum / n
            mass = (gate * rate).sum(1)
            weighted = torch.where(gate_sum > 0, mass / gate_sum, torch.nan)
            head_config = plan["model_config"]
            unit = head_config["poly_stride"] / local.double().clamp(
                *head_config["s_local_clamp"]
            )
            check(
                torch.allclose(unit * mass, pred.double(), atol=0.001, rtol=1e-5),
                "failed length reconstruction",
            )
            if key in controls:
                ref = previous[(tag, key)].loc[rows.index]
                check(
                    np.allclose(avg.cpu().numpy(), ref.gate, atol=0.0001, rtol=0),
                    f"prior Gate drift {tag} {key}",
                )
                check_prediction(
                    ref.prediction_nt.to_numpy(),
                    pred.cpu().numpy(),
                    rows[NT].to_numpy(),
                    10,
                )
            if key in ("native", "scale_1", "blend_0"):
                check(
                    torch.allclose(pred, y.length_nt, atol=0.001)
                    and torch.allclose(avg, gate0, atol=1e-5),
                    "native output drift",
                )
            if key in names:
                tables.append(
                    rows[[NT]].assign(
                        model=tag,
                        variant=key,
                        gate=avg.cpu().numpy(),
                        gate_delta=(avg - gate0).cpu().numpy(),
                        effective_rate=weighted.cpu().numpy(),
                        zero_gate=(gate_sum == 0).cpu().numpy(),
                        prediction_nt=pred.double().cpu().numpy(),
                        delta_nt=(pred - y.length_nt).double().cpu().numpy(),
                    )
                )
    return pd.concat(tables).reset_index()


def publish(frame, stages, out):
    """Summarize equally weighted reads and report the paired factorial interaction."""
    frame["abs_diff_nt"] = (frame.prediction_nt - frame[NT]).abs()
    frame["within10_pct"] = 100.0 * frame.abs_diff_nt.le(10)
    metrics = [
        "gate",
        "gate_delta",
        "effective_rate",
        "prediction_nt",
        "delta_nt",
        "abs_diff_nt",
        "within10_pct",
    ]
    check(
        np.isfinite(frame[[k for k in metrics if k != "effective_rate"]]).all().all()
        and np.array_equal(frame.zero_gate, frame.effective_rate.isna())
        and np.isfinite(frame.effective_rate.dropna()).all(),
        "nonfinite measurements",
    )
    for stage, names in variants(stages).items():
        df = frame[frame.variant.isin(names)].copy()
        if stage == "p2":
            keys = df.variant.str.split("_", expand=True)
            df["strength"] = keys[1].astype(float)
            df["method"] = keys[0]
        save_table(df, out / f"{stage}_reads.tsv")
        groups = df.groupby(["model", NT, "variant"], sort=False)
        summary = (
            groups[metrics]
            .mean()
            .join(groups.size().rename("n"))
            .join(groups.zero_gate.sum().rename("zero_gate_count"))
            .reset_index()
        )
        save_table(summary, out / f"{stage}_summary.tsv")
        print(
            stage,
            summary[(summary[NT] == 150) & (summary.model == MODELS[1])]
            .round(4)
            .to_string(index=False),
        )
        if stage == "p1":
            w = df.pivot(
                index=["read_id", "model", NT],
                columns="variant",
                values=["gate", "prediction_nt"],
            )
            interaction = w.xs("joint", level=1, axis=1) + w.xs(
                "native", level=1, axis=1
            )
            for key in ("block1", "block4"):
                interaction -= w.xs(key, level=1, axis=1)
            check(np.isfinite(interaction).all().all(), "unpaired joint comparison")
            interaction.columns = ["gate_interaction", "interaction_nt"]
            save_table(interaction.reset_index(), out / "p1_interaction_reads.tsv")
            averages = interaction.groupby(level=["model", NT]).mean().reset_index()
            save_table(averages, out / "p1_interaction.tsv")


def run_swaps(src, receipt, plan, entries, panel, previous, stages, out, device):
    """Share one frozen replay of each original validation batch for P0 through P2."""
    import torch

    x = cached_chunks(src, entries, panel, plan["settings"]["chunk_size_samples"])
    models = [restore(src, tag, receipt, plan, device) for tag in MODELS]
    pieces = []
    with torch.no_grad():
        for start in range(0, len(panel), plan["batch"]):
            segment = slice(start, start + plan["batch"])
            pieces.append(
                batch(
                    models,
                    panel.iloc[segment],
                    x[segment],
                    previous,
                    plan,
                    stages,
                    device,
                )
            )
            print("Replay", segment.stop, "/", len(panel))
    publish(pd.concat(pieces, ignore_index=True), stages, out)

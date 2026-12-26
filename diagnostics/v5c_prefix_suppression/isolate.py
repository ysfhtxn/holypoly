"""Frozen endpoint comparisons, matched insertions and prefix activation patches."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
from cohort import NT, check
from controls import ARMS
from curves import summarize
from frozen import restore
from insertions import (
    DOSES,
    GRID,
    HIGH,
    METRICS,
    comparison,
    edit,
    frame_differences,
    observe,
    unpack,
    with_margins,
)
from layer_patch import pretrained_model
from layers import LAYERS, states
from measures import save_table
from perturb import native_forward
from repeat_probe import DONOR_FRAMES

PROBE = ("p0", "p1", "p2", "p3", "p4")
GROUPS = dict(
    p0=["copies"],
    p1=["position"],
    p2=["encoder"],
    p3=["layer", "patch"],
    p4=["context", "material"],
)
EXTRA = ["marginal_response", "step_delta_nt", "decreased", "lost_gt10"]


def patched_heads(model, base, changed, speed, cuts):
    """Patch each TCN prefix state or residual increment and run the remaining head."""
    import torch

    head = model.length_head
    old, new = base.out, changed.out

    def hidden(out):
        """Trace [B,T,128] states on the actual, unaltered feature mask."""
        return states(head, head, out.encoder_features, out.length.valid_mask, "native")

    prior, post = hidden(old), hidden(new)
    mask = new.feature_padding_mask
    take = (
        torch.arange(mask.shape[1], device=mask.device)[None, :]
        < torch.tensor(cuts // GRID, device=mask.device)[:, None]
    )
    check(
        (take & (old.feature_padding_mask | mask)).sum().item() == 0,
        "patch touches padding",
    )
    counts = new.length.valid_mask.sum(1).cpu().numpy()

    def run():
        """Use the unchanged location head and precomputed extended encoder output."""
        length = head(
            new.encoder_features,
            mask,
            s_local=speed,
            location_status_logits=new.location.status_logits,
        )
        return unpack(SimpleNamespace(length=length, location=new.location), counts)

    control = run()
    check(
        np.allclose(control.values, changed.values, atol=0.001, rtol=0)
        and np.array_equal(control.calls, changed.calls),
        "TCN no-op mismatch",
    )
    for depth, (name, module) in enumerate(
        zip(LAYERS, [head.projection, *head.blocks], strict=True)
    ):
        for mode in ("state", "update") if depth else ("state",):
            target = prior[depth]
            if mode == "update":
                target = post[depth - 1] + (target - prior[depth - 1])

            def patch(_module, _inputs, y, values=target):
                """Only replace prefix activations at this layer."""
                return torch.where(take[..., None], values, y)

            handle = module.register_forward_hook(patch)
            try:
                patched = run()
            finally:
                handle.remove()
            yield name, mode, patched


def natural_controls(model, rows, spec, x, speed, base, rng):
    """Compare natural and synthetic blocks against the same shortened read."""
    keep = spec.natural_ok.to_numpy()
    if not keep.any():
        return
    short, lengths, cuts = edit(x, spec, 1, "remove")
    removed = observe(model, short, lengths, speed)
    for mode in ("natural", "twin", "synthetic"):
        if mode == "natural":
            restored = base
        else:
            y, n, _ = edit(x, spec, 1, mode, rng)
            restored = observe(model, y, n, speed)
        df = comparison(rows, removed, restored, cuts, 1, keep)
        yield df.assign(
            context="reinsert_one",
            material=mode,
            versus_real_nt=df.predicted_nt - base.values[keep],
        )


def position_stats(rows, spec, base, changed, cuts, label):
    """Compare identical original middle frames before versus after the insertion."""
    keep = spec.position_ok.to_numpy()
    df = comparison(rows, base, changed, cuts, HIGH, keep)
    records = []
    for i in np.flatnonzero(keep):
        item = spec.iloc[i]
        g, r = base.frames[i]
        a, b = changed.frames[i]
        j = np.arange(item.early // GRID, item.late // GRID)
        k = j + (j >= cuts[i] // GRID) * (HIGH * DONOR_FRAMES)
        records.append(
            dict(
                middle_gate_drop=(g[j] - a[k]).mean(),
                middle_delta_nt=rows.iloc[i].nt_per_unit
                * (a[k] * b[k] - g[j] * r[j]).sum(),
                middle_moved=(k != j).mean(),
            )
        )
    return df.join(pd.DataFrame(records)).assign(position=label)


def inspect_batch(job, model, other, tag, rows, spec, x, old, rng, device):
    """Share the same source and high dose across the five endpoint probes."""
    native, _, speed = native_forward(model, rows, x, old, device)
    base = unpack(native, rows.valid_frames.to_numpy())
    for dose in DOSES if "p0" in job.stages else (HIGH,):
        y, n, cuts = edit(x, spec, dose)
        changed = observe(model, y, n, speed)
        central = comparison(rows, base, changed, cuts, dose)
        ref = job.reference.loc[(tag, dose)].loc[rows.index]
        for field in (
            "native_nt",
            "predicted_nt",
            "prefix_delta_nt",
            "suffix_delta_nt",
            "inserted_nt",
        ):
            check(
                np.allclose(central[field], ref[field], atol=0.01, rtol=0),
                f"closure replay drift {tag} {dose} {field}",
            )
        check(
            np.array_equal(central.new_status, ref.new_status), "closure status drift"
        )
        if "p0" in job.stages:
            yield "p0", central
            yield "frames", frame_differences(rows, base, changed, cuts, dose)
    if "p1" in job.stages:
        keep = spec.position_ok.to_numpy()
        if keep.any():
            yield "p1", position_stats(rows, spec, base, changed, cuts, "center")
            for position in ("early", "late"):
                shifted, lengths, k = edit(x, spec, HIGH, position)
                altered = observe(model, shifted, lengths, speed)
                yield (
                    "p1",
                    position_stats(rows, spec, base, altered, k, position),
                )
                del altered
    if "p2" in job.stages:
        yield "p2", central.assign(encoder="trained", prefix_change_vs_trained=0.0)
        frozen_base = observe(other, x, spec.original_samples.to_numpy(), speed)
        frozen_changed = observe(other, y, n, speed)
        df = comparison(rows, frozen_base, frozen_changed, cuts, HIGH)
        yield (
            "p2",
            df.assign(
                encoder="pretrained_last",
                prefix_change_vs_trained=df.prefix_delta_nt - central.prefix_delta_nt,
            ),
        )
        del frozen_base, frozen_changed
    if "p3" in job.stages:
        for name, mode, patched in patched_heads(model, base, changed, speed, cuts):
            df = comparison(rows, base, patched, cuts, HIGH)
            if name == LAYERS[-1] and mode == "state":
                check(
                    df.prefix_delta_nt.abs().le(0.01).all(),
                    "final state patch did not restore prefix",
                )
            yield (
                "p3",
                df.assign(
                    layer=name,
                    patch=mode,
                    unpatched_prefix_nt=central.prefix_delta_nt,
                    recovered_prefix_nt=df.prefix_delta_nt - central.prefix_delta_nt,
                    change_vs_unpatched_nt=df.predicted_nt - central.predicted_nt,
                ),
            )
    if "p4" in job.stages:
        yield (
            "p4",
            central.assign(
                context="extend_eight", material="repeat", versus_real_nt=np.nan
            ),
        )
        y, n, k = edit(x, spec, HIGH, "randomized", rng)
        altered = observe(model, y, n, speed)
        yield (
            "p4",
            comparison(rows, base, altered, k, HIGH).assign(
                context="extend_eight", material="randomized", versus_real_nt=np.nan
            ),
        )
        del altered
        for part in natural_controls(model, rows, spec, x, speed, base, rng):
            yield "p4", part


def publish(job, parts):
    """Check per-stage model and support counts before publishing read summaries."""
    counts = dict(
        p0=2 * len(job.panel),
        p1=3 * job.positions.position_ok.sum(),
        p2=2 * len(job.panel),
        p3=9 * len(job.panel),
        p4=2 * len(job.panel) + 3 * job.positions.natural_ok.sum(),
    )
    for stage in job.stages:
        df = pd.concat(parts[stage], ignore_index=True)
        keys = ["model", *GROUPS[stage]]
        check(
            set(df.model) == set(job.tags)
            and df.groupby("model").size().eq(counts[stage]).all()
            and not df.duplicated([*keys, "read_id"]).any(),
            f"incomplete grid {stage}",
        )
        if stage == "p0":
            df = with_margins(df, ["model", "read_id"])
        fields = METRICS + dict(
            p0=EXTRA,
            p1=["middle_gate_drop", "middle_delta_nt", "middle_moved"],
            p2=["prefix_change_vs_trained"],
            p3=["unpatched_prefix_nt", "recovered_prefix_nt", "change_vs_unpatched_nt"],
            p4=["versus_real_nt"],
        ).get(stage, [])
        save_table(df, job.out / f"{stage}_reads.tsv")
        save_table(summarize(df, keys, fields), job.out / f"{stage}_summary.tsv")
        save_table(
            summarize(df, [*keys, NT], fields), job.out / f"{stage}_by_length.tsv"
        )
    if "p0" in parts:
        from prefix_map import heatmap

        frame = pd.concat(parts["frames"], ignore_index=True)
        check(
            len(frame) == len(job.tags) * len(DOSES) * job.panel.valid_frames.sum(),
            "incomplete frame table",
        )
        save_table(frame, job.out / "p0_frames.tsv")
        heatmap(frame, job.out / "p0_heatmap.html")


def run_probes(job, raw, device):
    """Load each verified endpoint sequentially, with a beta-matched frozen control."""
    import torch

    batch = job.plan["batch"]
    parts = {}
    with torch.no_grad():
        for tag in job.tags:
            print("Restoring", tag, flush=True)
            model = restore(job, tag, device)
            check(
                model.basecaller.stride == GRID
                and model.basecaller.encoder.upsample.scale_factor == 2,
                "encoder stride or phase changed",
            )
            other = None
            if "p2" in job.stages:
                head = dict(job.plan["model_config"], rate_beta=ARMS[tag]["rate_beta"])
                other = pretrained_model(
                    job.files, model, dict(job.plan, model_config=head), device
                )
            ref = job.scores[job.scores.model.eq(tag)].set_index("read_id")
            rng = np.random.default_rng(job.plan["training_seed"])
            for i in range(0, len(job.panel), batch):
                s = slice(i, i + batch)
                for k, df in inspect_batch(
                    job,
                    model,
                    other,
                    tag,
                    job.panel.iloc[s],
                    job.positions.iloc[s],
                    raw[s],
                    ref,
                    rng,
                    device,
                ):
                    parts.setdefault(k, []).append(df.assign(model=tag))
                print(tag, i + batch, "/", len(job.panel), flush=True)
            del model, other
    publish(job, parts)

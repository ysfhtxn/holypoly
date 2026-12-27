"""Reuse a single set of standardized validation batches for all endpoint tests."""

import json

import numpy as np
import pandas as pd
import torch
from branch_tests import (
    BLOCK,
    PATCH_FIELDS,
    TRANSFORMER,
    block_path,
    heads,
    matches,
    patch_rows,
    transformer,
)
from cohort import check
from controls import ARMS
from insertions import DOSES, GRID, comparison, edit, observe, with_margins
from last_attention import ATTN_FIELDS, attention_rows, captured, last_layer
from measures import save_table
from paired import cached_chunks
from probe import checked
from window_metrics import ARM, ID, crossed_tables, publish

from holypoly.models.model import HolypolyModel, head_config_from_checkpoint


def restore(job, tag, mode, device):
    """Load the stage I endpoint with matching training mode."""
    from bonito.util import load_symbol, set_config_defaults

    key = f"{tag}_{mode}/final.pt"
    saved = torch.load(
        checked(job.trace_root, key, job.receipt),
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )
    head = head_config_from_checkpoint(saved)
    cfg = saved["joint_config"]
    traj = cfg["trajectory"]
    check(
        traj["arm"] == tag
        and all(traj[k] == v for k, v in ARMS[tag].items())
        and cfg["unfreeze_last_layers"] == int(mode == "tuned")
        and saved["global_step"] == traj["steps"] == job.meta["steps"]
        and traj["source_sha256"] == job.meta["source_sha256"]
        and saved["random_seed"] == job.meta["seed"]
        and saved["loss_config"] == job.plan["loss"]
        and saved["model_config"]["standardisation"] == job.plan["standardisation"]
        and json.loads(json.dumps(head))
        == dict(job.plan["model_config"], rate_beta=0.0),
        f"wrong endpoint {key}",
    )
    config = set_config_defaults(saved["model_config"])
    model = HolypolyModel(load_symbol(config, "Model")(config), **head)
    model.load_state_dict(saved["model_state_dict"], strict=True)
    return model.requires_grad_(False).eval().to(device)


def anchor(reference, rows, base, edited, cuts, dose):
    """Pair to the exact P5 trajectory predictions, including legitimate zeros."""
    measured = comparison(rows, base, edited, cuts, dose)
    expected = reference.loc[dose].loc[rows.index]
    for col in (
        "native_nt",
        "predicted_nt",
        "prefix_delta_nt",
        "inserted_nt",
        "suffix_delta_nt",
    ):
        check(
            np.allclose(measured[col], expected[col], atol=0.01, rtol=0),
            f"stage I replay drift in {col}, +{dose}",
        )
    check(
        np.array_equal(base.calls, expected.native_status)
        and np.array_equal(edited.calls, expected.new_status),
        "stage I status drift",
    )
    return measured


def batch_tests(models, key, job, rows, x, ref, device):
    """Cache paired pre-insertion activations and rerun only downstream modules."""
    model = models[key]
    speed = torch.tensor(rows.s_local.to_numpy(), device=device, dtype=torch.float32)
    stages = job.stages

    def capture(data, lengths):
        """Skip Transformer hooks if only TCN or head combinations are needed."""
        if "p1" in stages or "p2" in stages:
            return captured(model, data, lengths, speed, "p1" in stages)
        return observe(model, data, lengths, speed), None

    base, old = capture(x, rows.original_samples.to_numpy())
    if "p1" in stages:
        yield "p1", attention_rows(model, rows, old, old, 0, base, base)
    for dose in DOSES:
        y, n, cuts = edit(x, rows, dose)
        changed, new = capture(y, n)
        baseline = anchor(ref, rows, base, changed, cuts, dose)
        if "p1" in stages:
            yield "p1", attention_rows(model, rows, old, new, dose, changed, base)
        if "p2" in stages:
            variants = transformer(model, old, new, speed, changed, cuts)
            for df in patch_rows(rows, base, changed, cuts, dose, baseline, variants):
                yield "p2", df
        if "p3" in stages:
            variants = block_path(model, base, changed, speed, cuts)
            for df in patch_rows(rows, base, changed, cuts, dose, baseline, variants):
                yield "p3", df
        if "p5" in stages:
            for other, recipient in models.items():
                a = heads(recipient, base, speed)
                b = heads(recipient, changed, speed)
                if other == key:
                    matches(a, base)
                    matches(b, changed)
                yield (
                    "p5",
                    comparison(rows, a, b, cuts, dose).assign(
                        encoder_from="_".join(key),
                        heads_from="_".join(other),
                        alpha=recipient.length_head_scalars()["alpha"],
                    ),
                )
        del changed, new


def tables(job, parts, nheads):
    """Validate every treatment grid and compute 4-to-8 responses after patching."""
    n = len(job.panel) * len(job.arms)
    for stage, groups in parts.items():
        df = pd.concat(groups, ignore_index=True)
        if stage == "p1":
            check(len(df) == n * nheads * 3, "attention grid incomplete")
            publish(job.out, stage, df, [*ARM, "copies", "head"], ATTN_FIELDS)
        elif stage == "p5":
            check(len(df) == n * len(job.arms) * len(DOSES), "missing checkpoint swaps")
            crossed_tables(job.out, df)
        else:
            choices = TRANSFORMER if stage == "p2" else BLOCK
            check(
                len(df) == n * len(choices) * len(DOSES)
                and set(df.patch) == set(choices),
                "patch grid incomplete",
            )
            keys = [*ARM, "patch"]
            df = with_margins(df, [*keys, ID])
            delta = df.response - df.unpatched_response
            previous = delta.groupby([df[k] for k in [*keys, ID]]).shift()
            df["delta_marginal_response"] = delta.where(
                df.copies.eq(DOSES[0]), 2 * delta - previous
            )
            publish(
                job.out,
                stage,
                df,
                [*keys, "copies"],
                [*PATCH_FIELDS, "marginal_response", "step_delta_nt", "decreased"],
            )


@torch.no_grad()
def replay(job, device):
    """Check each endpoint against its own archive, never mixing native inputs."""
    models = {k: restore(job, *k, device) for k in job.arms}
    raw = cached_chunks(
        job.src, job.entries, job.panel, job.plan["settings"]["chunk_size_samples"]
    )
    batch = job.plan["batch"]
    ref = (
        job.trace[job.trace.step.eq(job.meta["steps"])]
        .set_index([*ARM, "copies", ID])
        .sort_index()
    )
    parts = {}
    info = []
    for (tag, mode), model in models.items():
        layer = last_layer(model)
        attention = layer.self_attn
        check(
            model.basecaller.stride == GRID
            and model.basecaller.encoder.upsample.scale_factor == 2,
            "unexpected stride",
        )
        info.append(
            dict(
                model=tag,
                encoder=mode,
                heads=attention.nhead,
                left=attention.attn_window[0],
                right=attention.attn_window[1],
                token_samples=2 * GRID,
            )
        )
        for start in range(0, len(raw), batch):
            s = slice(start, start + batch)
            for stage, df in batch_tests(
                models,
                (tag, mode),
                job,
                job.panel.iloc[s],
                raw[s],
                ref.loc[(tag, mode)],
                device,
            ):
                parts.setdefault(stage, []).append(df.assign(model=tag, encoder=mode))
            print(tag, mode, start + batch, "/", len(raw), flush=True)
    config = pd.DataFrame(info)
    check(
        config[["heads", "left", "right"]].drop_duplicates().shape[0] == 1,
        "different attention layouts",
    )
    save_table(config, job.out / "architecture.tsv")
    tables(job, parts, info[0]["heads"])

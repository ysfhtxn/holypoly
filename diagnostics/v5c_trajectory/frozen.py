"""Replay saved trajectory endpoints on matched extensions, prefixes and short reads."""

import numpy as np
import pandas as pd
from backgrounds import PREFIX, context_tests, extension_tests
from cohort import NT, check
from controls import ARMS
from curves import summarize
from layer_patch import measure
from measures import save_table
from perturb import native_forward
from plateau_replay import extend, inputs
from probe import checked
from responses import extensions
from tracking import TAGS


def restore(job, tag, device):
    """Load only verified full endpoint weights, without a training initialization."""
    import torch
    from bonito.util import load_symbol, set_config_defaults
    from frames import serializable

    from holypoly.models.model import HolypolyModel, head_config_from_checkpoint

    path = checked(job.source, f"{tag}/final.pt", job.receipt)
    saved = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    head = head_config_from_checkpoint(saved)
    spec = saved["joint_config"]["trajectory"]
    check(
        spec["arm"] == tag
        and spec["source_sha256"] == job.old["source_sha256"]
        and all(spec[k] == v for k, v in ARMS[tag].items())
        and saved["global_step"] == spec["steps"] == job.steps
        and saved["random_seed"] == job.plan["training_seed"]
        and saved["loss_config"] == job.plan["loss"]
        and saved["model_config"]["standardisation"] == job.plan["standardisation"]
        and serializable(head)
        == dict(job.plan["model_config"], rate_beta=ARMS[tag]["rate_beta"]),
        "invalid trajectory checkpoint",
    )
    cfg = set_config_defaults(saved["model_config"])
    model = HolypolyModel(load_symbol(cfg, "Model")(cfg), **head)
    model.load_state_dict(saved["model_state_dict"], strict=True)
    return model.to(device).requires_grad_(False).eval()


def short_calls(rows):
    """Distinguish false positives on nominal zero, positive misses and failures."""
    df = rows[rows[NT].isin((0, 20, 40, 60))].copy()
    positive = df[NT].gt(0)
    check(
        df.label_status.eq("zero_nt").equals(~positive)
        and df.label_status.eq("poly_present").equals(positive),
        "unexpected short-read status",
    )
    df["false_positive"] = ~positive & df.shared_status.eq("poly_present")
    df["missed_positive"] = positive & df.shared_status.eq("zero_nt")
    df["bias_nt"] = (df.predicted_nt - df[NT]).mask(df.failure)
    records = []
    for (tag, length), g in df.groupby(["model", NT]):
        records.append(
            dict(
                model=tag,
                nominal_length_nt=length,
                n=len(g),
                zero_calls=g.zero.sum(),
                failures=g.failure.sum(),
                success=(~g.failure).sum(),
                false_positive=g.false_positive.sum(),
                missed_positive=g.missed_positive.sum(),
                status_correct_pct=100 * g.status_ok.mean(),
                bias_nt=g.bias_nt.mean(),
                mean_abs_nt=g.abs_nt.mean(),
                within10_pct=g.within10_pct.mean(),
                joint_hit10_pct=g.joint_hit10_pct.mean(),
                mean_gate=g.gate.mean(),
            )
        )
    return dict(p4_reads=df, p4_summary=pd.DataFrame(records))


def intervene(model, tag, job, raw, history, device):
    """Keep native batch order, speed and crop conventions for each intervention."""
    import torch

    old = job.scores[job.scores.model.eq(tag)].set_index("read_id")
    plan = job.plan
    batch = plan["batch"]
    rng = np.random.default_rng(job.seed)
    synthetic, background = [], []
    with torch.no_grad():
        for start in range(0, len(job.probes), batch):
            rows = job.probes.iloc[start : start + batch]
            x = raw[start : start + batch]
            native, _, speed = native_forward(model, rows, x, old, device)
            base = measure(rows, native, plan)
            if "p2" in job.stages and ARMS[tag]["rate_beta"] == 0:
                synthetic.extend(
                    extension_tests(model, rows, x, speed, base, plan, job.spec)
                )
            if "p3" in job.stages:
                h = history[start : start + batch]
                real, _ = extend(model, rows, x, h, PREFIX, plan, speed, native)
                _, results = context_tests(
                    model, rows, x, h, plan, speed, native, base, real, ("p1",), rng
                )
                background.extend(results)
    tables = {}
    if synthetic:
        response = extensions(pd.concat(synthetic, ignore_index=True), plan)
        tables.update({k.replace("p3_", "p2_"): v for k, v in response.items()})
    if background:
        df = pd.concat(background, ignore_index=True)
        check(
            len(df) == 5 * len(job.probes)
            and not df.duplicated(["read_id", "background"]).any(),
            "unpaired background control",
        )
        df["shift_gt10"] = df.abs_delta_nt.gt(10)
        df["zero"] = df.status.eq("zero_nt")
        df["failure"] = df.status.eq("failure")
        fields = [
            "native_nt",
            "nt",
            "delta_nt",
            "abs_delta_nt",
            "delta_vs_zero_nt",
            "abs_delta_vs_zero_nt",
            "delta_effective_ms",
            "delta_gate",
            "shift_gt10",
            "status_changed",
            "zero",
            "failure",
        ]
        tables.update(
            p3_reads=df,
            p3_summary=summarize(df, [NT, "background"], fields),
            p3_duration=summarize(df, [NT, "duration_band", "background"], fields),
        )
    return {k: df.assign(model=tag) for k, df in tables.items()}


def probe(job, device):
    """Reuse one panel of validation signals and load one frozen endpoint at a time."""
    if "p4" in job.stages:
        for key, df in short_calls(job.scores).items():
            save_table(df, job.out / f"{key}.tsv")
    if not job.tags:
        return
    ids = job.probes.index if "p3" in job.stages else job.probes.index[:0]
    x, h = inputs(
        job.src,
        job.entries,
        job.probes,
        ids,
        job.plan["settings"]["chunk_size_samples"],
    )
    tables = {}
    for tag in job.tags:
        print("Restoring", tag, flush=True)
        model = restore(job, tag, device)
        results = intervene(model, tag, job, x, h, device)
        del model
        for key, frame in results.items():
            tables.setdefault(key, []).append(frame)
    for key, parts in tables.items():
        result = pd.concat(parts, ignore_index=True)
        expected = ("c2", "c5") if key.startswith("p2") else TAGS
        check(tuple(result.model.unique()) == expected, "incomplete model grid")
        save_table(result, job.out / f"{key}.tsv")

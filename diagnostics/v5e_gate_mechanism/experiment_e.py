"""V5-E. Frozen V5-D Gate mechanisms on validation data. Default to preflight."""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from archives import PRIORITIES
from audit import setup
from cohort import (
    CLASSES,
    FILE,
    LABEL,
    NT,
    PROJECT,
    check,
    local_roots,
    read_json,
    sha,
    table,
)
from d_metrics import ARMS, FOCUS
from main import parent
from measures import save_table
from mechanism import utc
from mechanism_inputs import NAME
from paired import select
from phase_metrics import units
from physics import cache_size
from probe import checked
from repeat_probe import COPIES, repeat_plan
from run import write_json
from tracking import STEPS

from holypoly.core.config import ConfigError
from holypoly.training.v5b_sampling import fingerprint

HERE = Path(__file__).resolve().parent
GPU_STAGES = {"p0", "p2", "p3", "p4"}
PAIR = ("d4", "d10")
TAGS = (*PAIR, "d6")


def options():
    """Accept individual stages or the shared replay, with bounded panel sizes."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", type=str.lower, choices=("all", *PRIORITIES))
    parser.add_argument("--source", required=True, help="completed V5-D run name")
    parser.add_argument("--name", required=True)
    local = Path("configs/local.yaml")
    parser.add_argument(
        "--config",
        type=Path,
        default=local if local.is_file() else Path("configs/default.yaml"),
    )
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--smoke", action="store_true")
    size.add_argument("--blocks", type=int, choices=(1, 2), default=2)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if not all(NAME.fullmatch(x) for x in (args.name, args.source)):
        parser.error("supply simple run names")
    if args.stage in ("p1", "p5") and args.smoke:
        parser.error("CPU archive stages always use all validation rows")
    return args, PRIORITIES if args.stage == "all" else (args.stage,)


def reference(job, tag):
    """Validate the raw regression, original order and V5-D arm before sampling."""
    spec = ARMS[tag]
    plan = job.plan
    read = table(checked(job.root, f"{tag}/combined.tsv", job.receipt))
    done = read_json(checked(job.root, f"{tag}/complete.json", job.receipt))
    timing = done["timing"]
    loss = dict(plan["loss"], zero_nt_length_weight=spec["zero_nt_length_weight"])
    check(
        job.old["arms"][tag] == spec
        and timing["tag"] == tag
        and all(timing[k] == v and read[k].eq(v).all() for k, v in spec.items())
        and timing["source_hashes"] == plan["hashes"]
        and done["loss"] == loss
        and done["steps"] == job.old["steps"]
        and read.step.eq(done["steps"]).all()
        and done["sha256"] == job.receipt["sha256"][f"{tag}/final.pt"],
        f"{tag} configuration or checkpoint receipt mismatch",
    )
    job.endpoints[tag] = done
    evidence = job.evidence
    keys = [
        NT,
        FILE,
        "chunk_start_sample",
        "chunk_end_sample",
        "valid_frames",
        "label_source",
        "label_status",
        "quality_tier",
        "speed_reliability",
    ]
    speed = "s_original" if spec["timing"] == "local" else "s_reliability"
    check(
        read.index.equals(evidence.index)
        and read[keys].equals(evidence[keys])
        and read.model.eq(tag).all()
        and read.shared_status.isin(CLASSES).all()
        and read.focus.eq(read.index.isin(job.focus)).all()
        and np.allclose(read.original_s_local, evidence.s_original, rtol=1e-7)
        and np.allclose(read.s_local, evidence[speed], rtol=1e-7)
        and read.s_local.gt(0).all()
        and read.alpha.nunique() == 1
        and read.alpha.gt(0).all()
        and read.gate_sum.between(0, read.valid_frames).all()
        and np.allclose(read.rate_correction_nt, 0, atol=1e-6),
        f"{tag} alignment or timing drift",
    )
    read["nt_per_unit"] = units(read, job.head)
    check(
        np.allclose(
            read.gate_sum * read.alpha * read.nt_per_unit,
            read.predicted_nt,
            atol=0.01,
            rtol=0,
        ),
        f"{tag} integral mismatch",
    )
    return read


def attach_replay(job, args, results, sources):
    """Stat just the relevant signal archives and weights. Never open them here."""
    link = sources["length_limits"]
    job.cache, done = parent(
        results, "v5b_length_limits", link["source"], link["sha256"]
    )
    check(not done["smoke"], "need the complete V5-B cache")
    entries = read_json(checked(job.cache, "signals.json", done))["entries"]
    batch = job.plan["batch"]
    panel = select(job.refs["d4"], batch, args.blocks, job.old["seed"])
    if args.smoke:
        panel = panel[panel[NT].eq(150)].iloc[:batch]
    job.panel = panel.join(job.evidence[["matching_spans"]], validate="one_to_one")
    job.entries = [e for e in entries if Path(e["path"]).name in set(panel[FILE])]
    check(
        len(job.entries)
        == panel[FILE].nunique()
        == len({Path(e["path"]).name for e in job.entries}),
        "missing or duplicate signal archives",
    )
    size = cache_size(job.cache, job.entries)
    weights = 0
    for tag in job.models:
        path = job.root / tag / "final.pt"
        check(
            path.resolve() == path and path.is_file(),
            f"missing or unsafe {tag} weights",
        )
        weights += path.stat().st_size
    print(
        "GPU",
        os.getenv("CUDA_VISIBLE_DEVICES") or "unset",
        job.models,
        "panel",
        len(panel),
        "reads",
        panel.groupby(NT).size().to_dict(),
        "cache MiB",
        size,
        "checkpoints MiB",
        round(weights / 2**20, 1),
    )
    if "p2" in job.stages:
        job.spec = repeat_plan(job.panel, job.plan)
        check(job.spec.supported.any(), "no supported donors in panel")
        print(
            "P2 matched donors",
            int(job.spec.supported.sum()),
            "/",
            len(panel),
            "copies",
            COPIES,
        )
    if "p4" in job.stages:
        logs = []
        for tag in TAGS:
            for step in STEPS[1:]:
                saved = read_json(
                    checked(job.root, f"{tag}/step_{step:04d}.json", job.receipt)
                )
                check(
                    saved["end"] == step
                    and saved["alpha"] > 0
                    and saved["b_exit"] == 0,
                    "unexpected scalar history",
                )
                logs.append(dict(model=tag, step=step, alpha=saved["alpha"]))
            check(
                np.allclose(job.refs[tag].alpha, saved["alpha"], atol=1e-6, rtol=0),
                "endpoint alpha drift",
            )
        job.history = pd.DataFrame(logs)


def prepare(args, stages):
    """Follow the receipt chain to the original validation evidence on this host."""
    paths, work, data = local_roots(args.config)
    results = work / paths.results_dir
    out = results / HERE.name / args.name
    root, done = parent(results, "v5d_controls", args.source)
    old = read_json(checked(root, "plan.json", done))
    plan = old["input_plan"]
    deny = [
        PROJECT,
        data,
        Path(plan["raw_root"]).resolve(),
        work / "inputs",
        work / paths.metadata_dir,
        work / paths.models_dir,
    ]
    if paths.pod5_root:
        deny.append(paths.pod5_root.resolve())
    check(
        out.resolve() == out
        and out.is_relative_to(work)
        and not any(out.is_relative_to(path) for path in deny)
        and not out.exists()
        and not out.is_symlink(),
        "unsafe or existing output",
    )
    check(
        not done["smoke"]
        and not old["smoke"]
        and old["training"]
        and old["steps"] == 2048
        and old["stages"] == done["stages"] == list(PRIORITIES)
        and old["validation_order"] == plan["order"]
        and not plan["test_evaluated"]
        and not old["test_evaluated"]
        and old["label_source"] == plan["label_source"] == LABEL
        and old["seed"] == plan["training_seed"]
        and plan["model_config"]["poly_stride"] == 6
        and not plan["model_config"]["use_exit_bias"],
        "need completed V5-D all at 2048 steps",
    )
    trace, receipt = parent(
        results, "v5c_trajectory", old["trajectory"], old["trajectory_sha256"]
    )
    trajectory = read_json(checked(trace, "plan.json", receipt))
    check(
        not receipt["smoke"] and trajectory["input_plan"] == plan, "trajectory mismatch"
    )
    sources = trajectory["sources"]
    link = sources["length_mechanism"]
    base, receipt = parent(
        results, "v5b_length_mechanism", link["source"], link["sha256"]
    )
    meta = read_json(checked(base, "plan.json", receipt))
    evidence = table(checked(base, "08_summary/read_decomposition.tsv", receipt))
    stride = plan["model_config"]["poly_stride"]
    samples = evidence.chunk_end_sample - evidence.chunk_start_sample
    check(
        meta["mode"] == "full"
        and meta["hashes"] == plan["hashes"]
        and meta["order"] == plan["order"] == fingerprint(evidence.index)
        and len(evidence) == plan["selected"]
        and evidence.split.eq("validation").all()
        and evidence.label_source.eq(LABEL).all()
        and samples.gt(0).all()
        and evidence.valid_frames.eq((samples + stride - 1) // stride).all()
        and np.allclose(
            evidence.raw_duration_ms, 1000 * samples / evidence.sample_rate_hz
        ),
        "different validation archive",
    )
    focus = table(checked(root, "p5_focus.tsv", done))
    check(
        focus.cohort.eq(FOCUS).all()
        and len(focus) == old["focus_n"] == 199
        and evidence.loc[focus.index, NT].eq(150).all()
        and evidence[NT].eq(150).sum() == 999,
        "historical cohort drift",
    )
    models = (
        (TAGS if "p4" in stages else PAIR) if GPU_STAGES.intersection(stages) else ()
    )
    job = SimpleNamespace(
        out=out,
        root=root,
        receipt=done,
        old=old,
        plan=plan,
        head=dict(plan["model_config"], rate_beta=0.0),
        stages=stages,
        models=models,
        evidence=evidence,
        focus=focus.index,
        endpoints={},
        sources=sources,
        source_hash=sha(root / "complete.json"),
    )
    tags = TAGS if "p1" in stages or "p4" in stages else models or ("d4",)
    job.refs = {tag: reference(job, tag) for tag in tags}
    if "d10" in job.refs:
        check(
            job.refs["d4"].s_local.equals(job.refs["d10"].s_local),
            "unpaired D4/D10 speeds",
        )
    print(
        "V5-E",
        stages,
        "validation",
        len(evidence),
        "historical focus",
        len(focus),
        "output",
        out,
    )
    if models:
        attach_replay(job, args, results, sources)
    return job


def execute(job, args):
    """Write to a fresh work directory and publish only complete requested stages."""
    from e_audit import curves, timing_audit

    gpu = os.getenv("CUDA_VISIBLE_DEVICES", "")
    check(not job.models or re.fullmatch("[0-9]+", gpu), "export one physical GPU_ID")
    out = job.out
    out.mkdir(parents=True)
    try:
        record = dict(
            started=utc(),
            options=vars(args),
            command=sys.argv,
            config_sha256=sha(args.config),
            source=job.root,
            source_sha256=job.source_hash,
            sources=job.sources,
            stages=job.stages,
            smoke=args.smoke,
            input_plan=job.plan,
            head=job.head,
            endpoints=job.endpoints,
            training=False,
            test_evaluated=False,
            label_source=LABEL,
            seed=job.old["seed"],
            models=job.models,
            focus_n=len(job.focus),
            git=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            bonito=subprocess.check_output(
                ["git", "-C", "src/bonito", "rev-parse", "HEAD"], text=True
            ).strip(),
            python=sys.version,
            numpy=np.__version__,
            pandas=pd.__version__,
            code={p.name: sha(p) for p in HERE.iterdir() if p.suffix in (".sh", ".py")},
        )
        if job.models:
            record.update(
                panel_order=fingerprint(job.panel.index),
                panel_n=len(job.panel),
                cache=job.cache,
            )
            device = setup(out, job.plan, record, gpu)
        write_json(out / "plan.json", record)
        if job.models:
            save_table(job.panel.reset_index(), out / "panel.tsv")
        tables = {}
        if "p1" in job.stages:
            tables.update(curves(job))
        if "p5" in job.stages:
            tables.update(timing_audit(job))
        if job.models:
            from e_replay import replay

            tables.update(replay(job, device))
        check(
            all(
                f"{s}_{k}" in tables and len(tables[f"{s}_{k}"])
                for s in job.stages
                for k in ("reads", "summary")
            ),
            "missing priority table",
        )
        for name, frame in tables.items():
            save_table(frame, out / f"{name}.tsv")
        files = {p.name: sha(p) for p in out.iterdir() if p.is_file()}
        write_json(
            out / "complete.json",
            dict(
                status="complete",
                finished=utc(),
                stages=job.stages,
                smoke=args.smoke,
                test_evaluated=False,
                training=False,
                sha256=files,
            ),
        )
        print("Completed", out)
    except BaseException as exc:
        write_json(
            out / "failure.json",
            dict(status="failure", finished=utc(), reason=str(exc)),
        )
        raise


if __name__ == "__main__":
    args, stages = options()
    try:
        job = prepare(args, stages)
        if args.run:
            execute(job, args)
        else:
            print("Preflight only. No signals, manifests, GPU, weights or writes.")
    except (ConfigError, ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc

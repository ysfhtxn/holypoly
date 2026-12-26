"""Stage I: locate the loss of prefix contribution during platform extension."""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from archives import PRIORITIES, read_long
from audit import intact, setup
from closure import validate_scores
from cohort import NT, PROJECT, check, local_roots, read_json, sha, table
from controls import specs
from insertions import DOSES, GRID, PREFIX, positions
from isolate import PROBE, run_probes
from main import parent
from measures import save_table
from mechanism import utc
from mechanism_inputs import NAME
from paired import cached_chunks
from phase_metrics import units
from physics import cache_size
from plateau import initializer
from probe import checked
from quick import FIELDS
from repeat_probe import DONOR_FRAMES, repeat_plan
from response_trace import train_curves, training_inputs
from run import write_json
from tracking import STEPS, TAGS

from holypoly.core.config import ConfigError
from holypoly.training.v5b_sampling import fingerprint

HERE = Path(__file__).resolve().parent


def options():
    """Keep training behind an explicit p5 subcommand, separate from frozen probes."""
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("stage", choices=("probe", *PRIORITIES), type=str.lower)
    p.add_argument("--source", required=True, help="full v5c_gate_closure run name")
    p.add_argument("--name", required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--models", nargs="+", choices=TAGS, type=str.lower)
    p.add_argument(
        "--frozen-control",
        action="store_true",
        help="P5: repeat each selected trajectory with frozen encoder",
    )
    local = Path("configs/local.yaml")
    p.add_argument(
        "--config",
        type=Path,
        default=local if local.is_file() else Path("configs/default.yaml"),
    )
    p.add_argument("--bonito-model", type=Path, help="P2 pretrained model override")
    p.add_argument(
        "--dataset-dir", type=Path, default=Path("metadata/polyA2p5per-v5-a-70000")
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = p.parse_args()
    if not all(NAME.fullmatch(v) for v in (args.source, args.name)):
        p.error("invalid source or name")
    if args.frozen_control and args.stage != "p5":
        p.error("--frozen-control belongs to p5")
    if args.bonito_model and args.stage not in ("p2", "probe"):
        p.error("--bonito-model belongs to p2 or probe")
    if args.models and len(set(args.models)) != len(args.models):
        p.error("duplicate model")
    return args


def select(panel, full, plan, train, smoke):
    """Keep original validation batch boundaries without selecting on outcomes."""
    b = plan["batch"]
    if smoke:
        selected = panel[panel[NT].eq(150)].head(b)
    elif train:
        selected = pd.concat(
            [
                panel[panel[NT].eq(n)].head(k * b)
                for n, k in [(80, 1), (100, 1), (150, 2)]
            ]
        )
    else:
        selected = panel[panel[NT].isin([80, 100, 150])]
    check(
        len(selected) > 0
        and len(selected) % b == 0
        and selected.index.equals(intact(full, selected.index, b).index)
        and selected[FIELDS].equals(full.loc[selected.index, FIELDS])
        and np.allclose(selected.nt_per_unit, units(selected, plan["model_config"])),
        "panel or batch order mismatch",
    )
    return selected.copy()


def prepare(args):
    """Validate training lineage and the original 4× and 8× reference predictions."""
    paths, work, data = local_roots(args.config)
    results = work / paths.results_dir
    root, done = parent(results, "v5c_gate_closure", args.source)
    prior = read_json(checked(root, "plan.json", done))
    plan = prior["input_plan"]
    out = results / HERE.name / args.name
    deny = [
        PROJECT,
        data,
        work / "inputs",
        work / "metadata",
        work / "models",
        Path(plan["raw_root"]).resolve(),
    ]
    if paths.pod5_root:
        deny.append(paths.pod5_root.resolve())
    check(
        out.resolve() == out
        and out.is_relative_to(work)
        and not any(out.is_relative_to(p) for p in deny),
        "unsafe result path",
    )
    check(
        not out.exists() and not out.is_symlink(), f"use a fresh --name, {out} exists"
    )
    check(
        not prior["smoke"]
        and not done["smoke"]
        and not prior["test_evaluated"]
        and not plan["test_evaluated"]
        and "p3" in done["stages"]
        and set(DOSES) <= set(prior["copies"])
        and prior["donor_frames"] == DONOR_FRAMES
        and prior["controls"] == specs(TAGS)
        and prior["steps"] == STEPS[-1]
        and plan["model_config"]["poly_stride"] == GRID
        and not plan["model_config"]["use_exit_bias"]
        and plan["coordinates"] == "raw sample [start,end)",
        "expected a full closure run with P3",
    )
    phase, rc = parent(
        results, "v5c_gate_phase", prior["source"], prior["source_sha256"]
    )
    meta = read_json(checked(phase, "plan.json", rc))
    source, receipt = parent(
        results, "v5c_trajectory", meta["source"], meta["source_sha256"]
    )
    old = read_json(checked(source, "plan.json", receipt))
    check(
        not meta["smoke"]
        and not old["smoke"]
        and not old["test_evaluated"]
        and all(
            prior[k] == meta[k] == old[k]
            for k in ("steps", "controls", "validation_order", "sources", "input_plan")
        ),
        "inconsistent trajectory and phase inputs",
    )
    scores = read_long(checked(phase, "p5_reads.tsv", rc))
    full = validate_scores(scores, meta)
    panel = table(checked(root, "panel.tsv", done))
    check(
        fingerprint(panel.index) == prior["panel_order"] == meta["panel_order"],
        "different closure panel",
    )
    train = args.stage == "p5"
    panel = select(panel, full, plan, train, args.smoke)
    pos = positions(panel, repeat_plan(panel, plan))
    tags = tuple(args.models or (("c2", "c5") if train else TAGS))
    stages = PROBE if args.stage == "probe" else (args.stage,)
    if "p1" in stages:
        check(pos.position_ok.any(), "no common insertion positions")
    if "p4" in stages:
        check(pos.natural_ok.any(), "no natural windows")
    df = read_long(checked(root, "p3_reads.tsv", done))
    df = df[df.model.isin(tags) & df.copies.isin(DOSES) & df.read_id.isin(panel.index)]
    check(
        len(df) == len(panel) * len(tags) * len(DOSES)
        and df.supported.all()
        and not df.duplicated(["model", "copies", "read_id"]).any()
        and np.array_equal(
            df.donor_end_sample, (pos.center + panel.chunk_start_sample).loc[df.read_id]
        )
        and df.added_samples.eq(df.copies * DONOR_FRAMES * GRID).all(),
        "different extension probes",
    )
    link = prior["sources"]["length_limits"]
    src, limits = parent(results, "v5b_length_limits", link["source"], link["sha256"])
    entries = read_json(checked(src, "signals.json", limits))["entries"]
    job = SimpleNamespace(
        root=root,
        out=out,
        work=work,
        data=data,
        old=old,
        plan=plan,
        source=source,
        receipt=receipt,
        scores=scores,
        panel=panel,
        positions=pos,
        steps=STEPS[-1],
        src=src,
        entries=entries,
        tags=tags,
        stages=stages,
        smoke=args.smoke,
        reference=df.set_index(["model", "copies", "read_id"]).sort_index(),
    )
    print(
        "Stages",
        stages,
        "models",
        tags,
        "panel",
        len(panel),
        panel.groupby(NT).size().to_dict(),
        "position",
        int(pos.position_ok.sum()),
        "natural",
        int(pos.natural_ok.sum()),
        "cache MiB",
        cache_size(src, entries),
    )
    if train:
        training_inputs(job, args, paths, results, src, limits)
    else:
        weights = []
        for tag in tags:
            key = f"{tag}/final.pt"
            path = source / key
            check(
                key in receipt["sha256"] and path.is_file() and path.resolve() == path,
                "missing endpoint",
            )
            weights.append(path)
        if "p2" in stages:
            job.files = initializer(plan, work, args.bonito_model)
            weights.extend(job.files.values())
        print(
            "Frozen parameters MiB",
            round(sum(f.stat().st_size for f in weights) / 2**20, 1),
        )
    print("Output", out)
    return job


def execute(args, job):
    """Isolate caches and only certify a complete set of non-overwritten outputs."""
    gpu = os.getenv("CUDA_VISIBLE_DEVICES", "")
    check(re.fullmatch("[0-9]+", gpu), "export GPU_ID as one physical index")
    out = job.out
    out.mkdir(parents=True)
    try:
        record = dict(
            started=utc(),
            command=sys.argv,
            options=vars(args),
            config_sha256=sha(args.config),
            source=job.root,
            source_sha256=sha(job.root / "complete.json"),
            input_plan=job.plan,
            seed=job.plan["training_seed"],
            controls=specs(job.tags),
            stages=job.stages,
            steps=job.observations[-1] if args.stage == "p5" else job.steps,
            observations=getattr(job, "observations", None),
            smoke=job.smoke,
            test_evaluated=False,
            panel_n=len(job.panel),
            panel_order=fingerprint(job.panel.index),
            prefix_frames=PREFIX,
            donor_frames=DONOR_FRAMES,
            copies=DOSES,
            python=sys.version,
            numpy=np.__version__,
            pandas=pd.__version__,
            git=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            bonito=subprocess.check_output(
                ["git", "-C", "src/bonito", "rev-parse", "HEAD"], text=True
            ).strip(),
            code={
                p.name: sha(p)
                for p in HERE.iterdir()
                if p.suffix in (".py", ".sh", ".html")
            },
        )
        device = setup(out, job.plan, record, gpu)
        write_json(out / "plan.json", record)
        job.record = record
        save_table(job.panel.join(job.positions).reset_index(), out / "panel.tsv")
        raw = cached_chunks(
            job.src, job.entries, job.panel, job.plan["settings"]["chunk_size_samples"]
        )
        if args.stage == "p5":
            train_curves(job, raw, device)
        else:
            run_probes(job, raw, device)
        hashes = {
            str(p.relative_to(out)): sha(p)
            for p in out.rglob("*")
            if p.is_file() and "cache" not in p.relative_to(out).parts
        }
        check(all(s + "_summary.tsv" in hashes for s in job.stages), "missing stage")
        write_json(
            out / "complete.json",
            dict(
                status="complete",
                stages=job.stages,
                finished=utc(),
                smoke=job.smoke,
                test_evaluated=False,
                sha256=hashes,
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
    args = options()
    try:
        job = prepare(args)
        if args.run:
            execute(args, job)
        else:
            print("Preflight only. No signals, manifests, weights, GPU or output.")
    except (ValueError, ConfigError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc

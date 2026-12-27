"""V5-C IV. Compare archived durations and probe matched candidate windows."""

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
from cohort import NT, PROJECT, check, local_roots, read_json, sha, table
from duration_tables import EXTREME, MODELS, TOL, audits, matched, scores
from main import parent
from measures import save_table
from mechanism import utc
from mechanism_inputs import NAME
from probe import checked
from run import write_json
from specificity import inputs_for_replay

from holypoly.core.config import ConfigError
from holypoly.training.v5b_sampling import fingerprint

HERE = Path(__file__).resolve().parent
CPU = ("p0", "p3", "p5")
GPU = ("p1", "p2", "p4")


def options():
    """Require explicit execution and simple, portable run names."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "stage", choices=("all", "gpu", "cpu", *PRIORITIES), type=str.lower
    )
    parser.add_argument("--name", required=True)
    parser.add_argument("--source", required=True)
    local = Path("configs/local.yaml")
    parser.add_argument(
        "--config",
        type=Path,
        default=local if local.is_file() else Path("configs/default.yaml"),
    )
    parser.add_argument(
        "--smoke", action="store_true", help="one intact batch for GPU probes"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not all(NAME.fullmatch(v) for v in (args.name, args.source)):
        parser.error("use simple --source and --name")
    return args


def prepare_gpu(job, results, previous, smoke):
    """Validate stage III batch order and recover its original cache coordinates."""
    from duration_replay import design

    job.trace_root, job.receipt = parent(
        results, "v5c_prefix_suppression", previous["trace"], previous["trace_sha256"]
    )
    job.meta = read_json(checked(job.trace_root, "plan.json", job.receipt))
    check(
        not job.meta["smoke"]
        and job.meta["input_plan"] == job.plan
        and job.meta["panel_order"] == previous["panel_order"]
        and all(job.meta["controls"][m]["rate_beta"] == 0 for m in MODELS),
        "different training or validation source",
    )
    cl, rc = parent(
        results, "v5c_gate_closure", job.meta["source"], job.meta["source_sha256"]
    )
    sources = read_json(checked(cl, "plan.json", rc))["sources"]

    def ancestor(key):
        """Resolve archived runs by their verified completion records."""
        entry = sources[key]
        return parent(results, "v5b_" + key, entry["source"], entry["sha256"])

    batch = job.plan["batch"]
    job.shuffle_seed = job.seed
    if smoke:
        small = job.panel[job.panel[NT].eq(150)].head(batch)
        check(
            len(small) == batch and small.equals(intact(job.panel, small.index, batch)),
            "missing smoke batch",
        )
        job.shuffle_seed += int(job.panel.index.get_loc(small.index[0]))
        job.panel = small
    previous_panel = job.panel
    job.panel = previous_panel.drop(
        columns=["head_start_sample", "p3_reason", "edit_start"]
    )
    inputs_for_replay(job, ancestor)
    check(
        job.panel[["head_start_sample", "edit_start"]].equals(
            previous_panel[["head_start_sample", "edit_start"]]
        ),
        "changed reference head or window",
    )
    job.design = design(job.panel, job.plan["settings"]["chunk_size_samples"])
    print(
        "GPU panel",
        len(job.panel),
        "reads per arm, sliding windows",
        sum(map(len, job.design.windows)),
    )


def prepare(args):
    """Read only completed validation summaries and check external output safety."""
    paths, work, data = local_roots(args.config)
    results = work / paths.results_dir
    root, done = parent(results, "v5c_gate_specificity", args.source)
    previous = read_json(checked(root, "plan.json", done))
    check(
        not done["smoke"]
        and not previous["smoke"]
        and not previous["training"]
        and not previous["test_evaluated"]
        and done["stages"] == previous["stages"] == list(PRIORITIES),
        "use a complete non-smoke stage III all run",
    )
    plan = previous["input_plan"]
    out = results / HERE.name / args.name
    deny = [
        PROJECT,
        data,
        Path(plan["raw_root"]).resolve(),
        work / "inputs",
        work / "models",
        work / "metadata",
    ]
    if paths.pod5_root:
        deny.append(paths.pod5_root.resolve())
    check(
        out.resolve() == out
        and out.is_relative_to(work)
        and not any(out.is_relative_to(p) for p in deny)
        and not out.exists()
        and not out.is_symlink(),
        "unsafe or existing output, use a fresh --name",
    )
    stages = {"all": PRIORITIES, "gpu": GPU, "cpu": CPU}.get(args.stage, (args.stage,))
    full = table(checked(root, "p4_reads.tsv", done))
    panel = table(checked(root, "panel.tsv", done))
    phase = read_long(checked(root, "p5_reads.tsv", done))
    native = phase[
        phase.copies.eq(0) & phase.scale.eq("learned") & phase.variant.eq("native")
    ]
    paired = full.loc[panel.index]
    cols = [NT, "s_local", "valid_frames", "chunk_start_sample", "chunk_end_sample"]
    check(
        len(full) == plan["selected"]
        and len(panel) == previous["panel_n"]
        and paired[cols].equals(panel[cols])
        and fingerprint(panel.index) == previous["panel_order"]
        and paired.replay_panel.all()
        and full.replay_panel.sum() == len(panel)
        and all(
            set(native[native.model.eq(m)].read_id)
            == set(full.index[full.frame_support])
            for m in MODELS
        ),
        "changed validation or replay panel",
    )
    job = SimpleNamespace(
        stages=stages,
        plan=plan,
        root=root,
        source_hash=sha(root / "complete.json"),
        panel=panel,
        full=full,
        scores=scores(full, native, plan["model_config"]),
        seed=previous["seed"],
        out=out,
        arms=tuple((m, "tuned") for m in MODELS),
        gpu=bool(set(stages) & set(GPU)),
        controls=previous["source_controls"],
    )
    print("Stages", stages, "validation", len(full), "output", out)
    if "p3" in stages:
        pairs = matched(full)
        print("Extreme cases", len(pairs), "matched", int(pairs.matched.sum()))
    if job.gpu:
        prepare_gpu(job, results, previous, args.smoke)
    return job


def execute(args, job):
    """Write only under a new work-root run, recording inputs and output digests."""
    gpu = os.getenv("CUDA_VISIBLE_DEVICES", "")
    check(
        not job.gpu or re.fullmatch("[0-9]+", gpu),
        "export GPU_ID as a single physical device",
    )
    out = job.out
    out.mkdir(parents=True)
    try:
        record = dict(
            started=utc(),
            options=vars(args),
            stages=job.stages,
            command=sys.argv,
            config_sha256=sha(args.config),
            source=job.root,
            source_sha256=job.source_hash,
            input_plan=job.plan,
            controls=job.controls,
            seed=job.seed,
            validation_n=len(job.full),
            training=False,
            test_evaluated=False,
            smoke=args.smoke,
            extreme_nt=EXTREME,
            control_tolerance_nt=TOL,
            git=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            bonito=subprocess.check_output(
                ["git", "-C", "src/bonito", "rev-parse", "HEAD"], text=True
            ).strip(),
            python=sys.version,
            numpy=np.__version__,
            pandas=pd.__version__,
            code={p.name: sha(p) for p in HERE.iterdir() if p.suffix in (".py", ".sh")},
        )
        if job.gpu:
            from duration_replay import EXTRA, SIZE, STEP, replay

            device = setup(out, job.plan, record, gpu)
            record.update(
                arms=job.arms,
                shuffle_seed=job.shuffle_seed,
                edit_samples=SIZE,
                step_samples=STEP,
                padding_samples=EXTRA,
                panel_order=fingerprint(job.panel.index),
                panel_n=len(job.panel),
                trace=job.trace_root,
                trace_sha256=sha(job.trace_root / "complete.json"),
            )
        write_json(out / "plan.json", record)
        audits(job)
        if job.gpu:
            save_table(job.panel.reset_index(), out / "panel.tsv")
            replay(job, device)
        files = {p.name: sha(p) for p in out.iterdir() if p.is_file()}
        check(all(f"{s}_summary.tsv" in files for s in job.stages), "missing output")
        write_json(
            out / "complete.json",
            dict(
                status="complete",
                smoke=args.smoke,
                finished=utc(),
                stages=job.stages,
                test_evaluated=False,
                sha256=files,
            ),
        )
        print("Completed", out)
    except BaseException as error:
        write_json(
            out / "failure.json",
            dict(status="failure", reason=str(error), finished=utc()),
        )
        raise


if __name__ == "__main__":
    args = options()
    try:
        job = prepare(args)
        if args.run:
            execute(args, job)
        else:
            print(
                "Preflight only. No signal, weights, training manifest, GPU or writes."
            )
    except (ConfigError, ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc

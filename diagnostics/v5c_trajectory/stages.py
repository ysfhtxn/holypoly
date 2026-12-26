"""V5-C P0/P1 training and P2/P3/P4 endpoint diagnostics in independent runs."""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from archives import lineage, provenance, read_long, validation, verified
from audit import check_window, intact, setup
from backgrounds import extension_plan
from cohort import NT, PROJECT, check, local_roots, read_json, sha, table
from contrasts import sources
from controls import specs
from followup import probe_paths
from frozen import probe
from main import parent
from mechanism import utc
from mechanism_inputs import NAME
from physics import cache_size
from probe import checked
from quick import FIELDS
from run import write_json
from tracking import STEPS, TAGS, train

from holypoly.core.config import ConfigError
from holypoly.training.v5b_sampling import fingerprint

HERE = Path(__file__).resolve().parent
TRAIN = ("p0", "p1")
PROBE = ("p2", "p3", "p4")


def options():
    """Require explicit execution and a completed source."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", choices=("train", "probe", *PROBE), type=str.lower)
    parser.add_argument(
        "--source",
        required=True,
        help="512-step C run for train, trajectory train run for probes",
    )
    parser.add_argument("--name", required=True)
    local = Path("configs/local.yaml")
    parser.add_argument(
        "--config",
        type=Path,
        default=local if local.is_file() else Path("configs/default.yaml"),
    )
    parser.add_argument(
        "--dataset-dir", type=Path, default=Path("metadata/polyA2p5per-v5-a-70000")
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="two steps or replay a two-step training run",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if not all(NAME.fullmatch(v) for v in (args.name, args.source)):
        parser.error("invalid source or name")
    return args


def training_inputs(job, args, paths, results, chain):
    """Verify the 512-step run and the original training inputs."""
    baseline = read_json(checked(job.source, "training_config.json", job.receipt))
    plan = job.plan
    local = probe_paths(plan, paths, job.work)
    job.raw = Path(local["raw_root"])
    check(not job.out.is_relative_to(job.raw), "output under POD5 root")
    job.parent, job.initial, job.files = sources(
        args, results, job.work, job.data, local
    )
    check(
        not job.old["smoke"]
        and baseline["steps"] == 512
        and baseline["seed"] == plan["training_seed"]
        and baseline["loss"] == plan["loss"]
        and baseline["initial_sha256"] == job.initial
        and baseline["joint_config"] == job.parent["joint_config"]
        and all(baseline["controls"][tag] == spec for tag, spec in specs(TAGS).items()),
        "expected the original 512-step C controls",
    )
    job.baseline = baseline
    job.previous = {}
    for tag in TAGS:
        df = read_long(checked(job.source, f"{tag}_reads.tsv", job.receipt))
        check(
            set(df.step) == {128, 256, 512}
            and df.model.eq(tag).all()
            and all(
                fingerprint(g.read_id) == job.old["panel_order"]
                for _, g in df.groupby("step")
            ),
            "different 512 validation panel",
        )
        job.previous[tag] = df
    job.orders = {}
    for stream in ("original", "holdout100"):
        schedule = read_json(
            verified(chain, "length_limits", f"training/{stream}/schedule.json")
        )
        job.orders[stream] = {
            key + "_train": schedule["draws"][0][key]["full_order"]
            for key in ("length", "sequence")
        }
    print(
        "Fresh C0 C2 C3 C5,",
        job.steps,
        "steps each. Inputs",
        round(sum(f.stat().st_size for f in job.files.values()) / 2**20, 1),
        "MiB",
    )


def probe_inputs(job):
    """Bind the exact validation panel and prohibit mixing smoke and full training."""
    check(
        tuple(job.receipt["stages"]) == TRAIN
        and job.receipt["smoke"] == job.old["smoke"] == job.smoke
        and job.old["steps"] == job.steps
        and job.old["controls"] == specs(TAGS)
        and job.old["panel_order"] == fingerprint(job.panel.index)
        and job.old["validation_order"] == fingerprint(job.full.index),
        "use the corresponding completed trajectory train run, with matching --smoke",
    )
    job.scores = read_long(checked(job.source, "p0_reads.tsv", job.receipt))
    check(
        set(job.scores.model) == set(TAGS)
        and job.scores.step.eq(job.steps).all()
        and all(
            group.set_index("read_id")[FIELDS].equals(job.full[FIELDS])
            for _, group in job.scores.groupby("model")
        ),
        "endpoint validation mismatch",
    )
    job.tags = (
        TAGS if "p3" in job.stages else (("c2", "c5") if "p2" in job.stages else ())
    )
    for tag in job.tags:
        path = job.source / tag / "final.pt"
        key = f"{tag}/final.pt"
        check(
            key in job.receipt["sha256"] and path.is_file() and path.resolve() == path,
            f"missing or unsafe checkpoint {path}",
        )
    print("Replay", job.tags, "from", job.source.name)


def prepare(args):
    """Read receipts and small validation tables only. Keep all outputs external."""
    paths, work, data = local_roots(args.config)
    results = work / paths.results_dir
    out = results / HERE.name / args.name
    deny = [PROJECT, data, work / "inputs", work / "metadata", work / "models"]
    if paths.pod5_root:
        deny.append(paths.pod5_root.resolve())
    check(
        out.resolve() == out
        and out.is_relative_to(work)
        and not any(out.is_relative_to(p) for p in deny),
        "unsafe output",
    )
    check(
        not out.exists() and not out.is_symlink(), f"use a fresh --name, {out} exists"
    )
    training = args.stage == "train"
    stages = TRAIN if training else PROBE if args.stage == "probe" else (args.stage,)
    source, receipt = parent(
        results, "v5c_mechanism" if training else HERE.name, args.source
    )
    old = read_json(checked(source, "plan.json", receipt))
    chain = lineage(results, old["sources"]["cap"]["source"])
    plan = chain["cap"][2]["input_plan"]
    check(
        provenance(chain) == old["sources"]
        and old["input_plan"] == plan
        and not old["test_evaluated"]
        and not out.is_relative_to(Path(plan["raw_root"]).resolve()),
        "different training source",
    )
    panel, paired, refs = validation(chain)
    full = refs[0][FIELDS]
    batch = plan["batch"]
    check(
        panel.index.equals(intact(full, panel.index, batch).index)
        and len(panel) % batch == 0,
        "validation panel must keep original batches",
    )
    if args.smoke:
        panel = pd.concat([panel[panel[NT] == n].head(batch) for n in (60, 150)])
        ids = panel.index.union(full.groupby(NT, sort=False).head(1).index, sort=False)
        full = intact(full, ids, batch)
        check(
            len(panel) == 2 * batch
            and panel.index.equals(intact(full, panel.index, batch).index),
            "need two intact smoke batches",
        )
    src, _, _ = chain["length_limits"]
    job = SimpleNamespace(
        stages=stages,
        source=source,
        receipt=receipt,
        old=old,
        plan=plan,
        out=out,
        work=work,
        data=data,
        full=full,
        panel=panel,
        src=src,
        smoke=args.smoke,
        steps=2 if args.smoke else STEPS[-1],
        seed=chain["cap"][2]["seed"],
    )
    if training:
        training_inputs(job, args, paths, results, chain)
    else:
        probe_inputs(job)
    if stages != ("p4",):
        job.entries = read_json(verified(chain, "length_limits", "signals.json"))[
            "entries"
        ]
        print("Archive", cache_size(src, job.entries), "MiB")
        check_window(panel, plan, ("p0",))
        head = plan["model_config"]
        qc = table(
            verified(chain, "length_mechanism", "08_summary/read_decomposition.tsv")
        )
        check(
            qc.split.eq("validation").all() and qc[FIELDS].equals(refs[0][FIELDS]),
            "different provisional platforms",
        )
        job.probes = panel.join(qc[["matching_spans"]]).join(
            paired[["duration_band", "duration_ms"]]
        )
        job.probes["nt_per_unit"] = head["poly_stride"] / panel.s_local.clip(
            *head["s_local_clamp"]
        )
        job.spec = extension_plan(job.probes, plan)
        check(job.spec.common.any(), "no shared extension support")
        print("Extensions common", job.spec.loc[job.spec.common, "read_id"].nunique())
    print("Stages", stages, "validation", len(full), "panel", len(panel), "output", out)
    return job


def execute(args, job):
    """Keep outputs isolated and record failures without publishing partial runs."""
    gpu = os.getenv("CUDA_VISIBLE_DEVICES", "")
    cpu = job.stages == ("p4",)
    check(
        cpu or re.fullmatch("[0-9]+", gpu), "export GPU_ID as a single physical index"
    )
    out = job.out
    out.mkdir(parents=True)
    try:
        record = dict(
            started=utc(),
            command=sys.argv,
            options=vars(args),
            config_sha256=sha(args.config),
            source=job.source,
            source_sha256=sha(job.source / "complete.json"),
            sources=job.old["sources"],
            input_plan=job.plan,
            steps=job.steps,
            seed=job.plan["training_seed"],
            background_seed=job.seed,
            controls=specs(TAGS),
            observations=(0, 2) if job.smoke else STEPS,
            validation_order=fingerprint(job.full.index),
            panel_order=fingerprint(job.panel.index),
            stages=job.stages,
            smoke=job.smoke,
            test_evaluated=False,
            git=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            bonito=subprocess.check_output(
                ["git", "-C", "src/bonito", "rev-parse", "HEAD"], text=True
            ).strip(),
            code={p.name: sha(p) for p in [*HERE.glob("*.py"), HERE / "run.sh"]},
            python=sys.version,
            numpy=np.__version__,
            pandas=pd.__version__,
        )
        device = None if cpu else setup(out, job.plan, record, gpu)
        write_json(out / "plan.json", record)
        job.record = record
        if job.stages == TRAIN:
            train(job, device)
        else:
            probe(job, device)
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
                finished=utc(),
                smoke=job.smoke,
                stages=job.stages,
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
    except (ConfigError, FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

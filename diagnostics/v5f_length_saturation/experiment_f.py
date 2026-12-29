"""V5-F. Frozen endpoint interventions on the completed V5-E validation panel."""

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
from audit import setup
from cohort import FILE, LABEL, NT, PROJECT, check, local_roots, read_json, sha, table
from d_metrics import ARMS
from e_replay import PAIR
from insertions import GRID, PREFIX, positions
from main import parent
from measures import save_table
from mechanism import utc
from mechanism_inputs import NAME
from phase_metrics import units
from physics import cache_size
from probe import checked
from repeat_probe import repeat_plan
from run import write_json

from holypoly.core.config import ConfigError
from holypoly.training.v5b_sampling import fingerprint

HERE = Path(__file__).resolve().parent
TAGS = (*PAIR, "d6")


def options():
    """Select one diagnostic or all six with a single shared GPU replay."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", type=str.lower, choices=("all", *PRIORITIES))
    parser.add_argument("--name", required=True)
    parser.add_argument("--source", required=True, help="completed V5-E all run name")
    local = Path("configs/local.yaml")
    parser.add_argument(
        "--config",
        type=Path,
        default=local if local.is_file() else Path("configs/default.yaml"),
    )
    parser.add_argument("--smoke", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not all(NAME.fullmatch(s) for s in (args.source, args.name)):
        parser.error("use simple run names")
    if args.smoke and args.stage in ("p4", "p5"):
        parser.error("P4 and P5 are CPU-only and always use the archived tables")
    return args, PRIORITIES if args.stage == "all" else (args.stage,)


def cuts_for(panel, plan):
    """Keep the same donor, even phase, and 24 original frames at both ends."""
    spec = repeat_plan(panel, plan)
    check(spec.supported.all(), "V5-E long panel no longer supports matched inserts")
    cuts = positions(panel, spec)
    limit = (cuts.original_samples - PREFIX * GRID) // (2 * GRID) * (2 * GRID)
    cuts["late"] = np.minimum(cuts.late, limit)
    check(
        cuts.position_ok.all() and (cuts.late >= cuts.center + 2 * GRID).all(),
        "cannot separate all three insertion positions",
    )
    return cuts


def bind_gpu(job, results, receipt, smoke):
    """Validate the same batches, cached files and D-series endpoint receipts."""
    e = job.meta
    plan = job.plan
    job.root, job.receipt = parent(
        results, "v5d_controls", e["source"], e["source_sha256"]
    )
    job.old = read_json(checked(job.root, "plan.json", job.receipt))
    check(
        not job.receipt["smoke"]
        and job.old["steps"] == 2048
        and job.old["input_plan"] == plan
        and job.old["validation_order"] == plan["order"],
        "V5-D source mismatch",
    )
    panel = table(checked(job.source, "panel.tsv", receipt))
    batch = plan["batch"]
    check(
        len(panel) == e["panel_n"]
        and fingerprint(panel.index) == e["panel_order"]
        and panel.label_source.eq(LABEL).all()
        and panel.model.eq("d4").all()
        and len(panel) % batch == 0,
        "V5-E panel mismatch",
    )
    if smoke or not set(job.stages).intersection(("p2", "p3")):
        panel = panel[panel[NT].eq(150)]
    if smoke:
        panel = panel.iloc[:batch]
    check(len(panel) >= batch and len(panel) % batch == 0, "incomplete batch")
    job.panel = panel
    job.refs = {}
    weights = 0
    for tag in job.models:
        key = f"{tag}/final.pt"
        path = job.root / key
        spec = ARMS[tag]
        endpoint = read_json(checked(job.root, f"{tag}/complete.json", job.receipt))
        check(
            path.is_file()
            and path.resolve() == path
            and endpoint == e["endpoints"][tag]
            and endpoint["sha256"] == job.receipt["sha256"][key]
            and job.old["arms"][tag] == spec
            and endpoint["timing"]["tag"] == tag
            and endpoint["steps"] == 2048,
            f"missing or changed {tag} endpoint",
        )
        weights += path.stat().st_size
        ref = table(checked(job.root, f"{tag}/combined.tsv", job.receipt))
        idx = ref.index.get_indexer(panel.index).reshape(-1, batch)
        check(
            fingerprint(ref.index) == plan["order"]
            and (idx >= 0).all()
            and (idx[:, 0] % batch == 0).all()
            and (np.diff(idx, axis=1) == 1).all(),
            f"{tag} validation batch drift",
        )
        ref = ref.loc[panel.index].copy()
        keys = [
            NT,
            FILE,
            "valid_frames",
            "chunk_start_sample",
            "chunk_end_sample",
            "focus",
            "label_source",
        ]
        check(
            ref[keys].equals(panel[keys])
            and ref.model.eq(tag).all()
            and ref.rate_beta.eq(0).all()
            and ref.alpha.nunique() == 1
            and (tag == "d6" or ref.s_local.equals(panel.s_local)),
            f"{tag} timing or coordinates changed",
        )
        ref["nt_per_unit"] = units(ref, job.head)
        job.refs[tag] = ref
    link = e["sources"]["length_limits"]
    job.cache, done = parent(
        results, "v5b_length_limits", link["source"], link["sha256"]
    )
    entries = read_json(checked(job.cache, "signals.json", done))["entries"]
    files = set(panel[FILE])
    job.entries = [x for x in entries if Path(x["path"]).name in files]
    check(
        len(job.entries)
        == len(files)
        == len({Path(x["path"]).name for x in job.entries}),
        "missing or duplicate cache",
    )
    print(
        "GPU",
        os.getenv("CUDA_VISIBLE_DEVICES") or "unset",
        job.models,
        "reads",
        panel.groupby(NT).size().to_dict(),
        "cache MiB",
        cache_size(job.cache, job.entries),
        "weights MiB",
        round(weights / 2**20, 1),
    )
    if set(job.stages).intersection(("p0", "p1", "p2")):
        long = panel[panel[NT].eq(150)]
        job.cuts = cuts_for(long, plan)
        ext = read_long(checked(job.source, "p2_reads.tsv", receipt))
        job.center = ext[
            ext.read_id.isin(long.index) & ext.copies.isin([4, 8])
        ].set_index(["model", "copies", "read_id"])
        check(
            job.center.index.is_unique
            and len(job.center) == 4 * len(long)
            and job.center.supported.all(),
            "unpaired V5-E center controls",
        )
        print("Paired 150 nt inserts", len(long))
    if "p2" in job.stages:
        job.cross = table(checked(job.source, "p3_reads.tsv", receipt)).loc[panel.index]
    if "p3" in job.stages:
        check(
            (
                panel.chunk_end_sample - panel.chunk_start_sample + 12
                <= plan["settings"]["chunk_size_samples"]
            ).all(),
            "insufficient phase padding",
        )


def prepare(args, stages):
    """Verify archival input and destination, without reading signals or weights."""
    paths, work, data = local_roots(args.config)
    results = work / paths.results_dir
    source, receipt = parent(results, "v5e_gate_mechanism", args.source)
    meta = read_json(checked(source, "plan.json", receipt))
    plan = meta["input_plan"]
    out = results / HERE.name / args.name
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
        and not any(out.is_relative_to(p) for p in deny)
        and not out.exists()
        and not out.is_symlink(),
        "unsafe or existing output",
    )
    check(
        not receipt["smoke"]
        and not meta["smoke"]
        and not meta["training"]
        and not meta["test_evaluated"]
        and not plan["test_evaluated"]
        and meta["stages"] == receipt["stages"] == list(PRIORITIES)
        and meta["label_source"] == plan["label_source"] == LABEL
        and meta["head"] == dict(plan["model_config"], rate_beta=0.0)
        and meta["head"]["poly_stride"] == GRID
        and not meta["head"]["use_exit_bias"]
        and meta["seed"] == plan["training_seed"]
        and meta["focus_n"] == 199,
        "need completed V5-E all on the fixed historical cohort",
    )
    models = ()
    if "p3" in stages:
        models = TAGS
    elif "p2" in stages:
        models = PAIR
    elif "p0" in stages or "p1" in stages:
        models = ("d4",)
    job = SimpleNamespace(
        out=out,
        source=source,
        source_hash=sha(source / "complete.json"),
        meta=meta,
        plan=plan,
        head=meta["head"],
        stages=stages,
        models=models,
        endpoints=meta["endpoints"],
    )
    print("V5-F", stages, "output", out)
    if "p4" in stages:
        from f_audit import cohorts

        job.cases = cohorts(table(checked(source, "p5_consensus.tsv", receipt)))
        job.times = read_long(checked(source, "p5_reads.tsv", receipt))
        counts = job.cases.group.value_counts().to_dict()
        check(
            counts == {"timing_sensitive": 72, "limited_all": 127, "other_150": 800},
            "different V5-E difficulty groups",
        )
        print("P4", counts)
    if "p5" in stages:
        job.scores = read_long(checked(source, "p1_reads.tsv", receipt))
        groups = job.scores.groupby("model")
        check(
            set(groups.groups) == set(TAGS)
            and job.scores.label_source.eq(LABEL).all()
            and all(
                len(g) == plan["selected"]
                and g.read_id.is_unique
                and fingerprint(g.read_id) == plan["order"]
                for _, g in groups
            ),
            "V5-E validation order changed",
        )
        print("P5", plan["selected"], "validation reads per model")
    if models:
        bind_gpu(job, results, receipt, args.smoke)
    return job


def execute(job, args):
    """Write to a fresh work directory and publish only complete requested stages."""
    from f_audit import controls, timing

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
            source=job.source,
            source_sha256=job.source_hash,
            parent_sha256=job.meta["source_sha256"],
            stages=job.stages,
            smoke=args.smoke,
            input_plan=job.plan,
            head=job.head,
            endpoints=job.endpoints,
            training=False,
            test_evaluated=False,
            label_source=LABEL,
            seed=job.meta["seed"],
            models=job.models,
            focus_n=job.meta["focus_n"],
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
        if "p4" in job.stages:
            tables.update(timing(job))
        if "p5" in job.stages:
            tables.update(controls(job))
        if job.models:
            from f_replay import replay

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

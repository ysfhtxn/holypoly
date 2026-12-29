"""V5-G. Matched content, background and causal activation controls for D4."""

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
from experiment_f import cuts_for
from g_metrics import baselines, design
from insertions import GRID
from main import parent
from measures import save_table
from mechanism import utc
from mechanism_inputs import NAME
from physics import cache_size
from probe import checked
from run import write_json

from holypoly.core.config import ConfigError
from holypoly.training.v5b_sampling import fingerprint

HERE = Path(__file__).resolve().parent


def options():
    """Select one diagnostic or all six with a single shared GPU replay."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", type=str.lower, choices=("all", *PRIORITIES))
    parser.add_argument("--name", required=True)
    parser.add_argument("--source", required=True, help="completed V5-F all run name")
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
    if args.smoke and args.stage == "p5":
        parser.error("P5 always uses the full validation archive on CPU")
    return args, PRIORITIES if args.stage == "all" else (args.stage,)


def ancestor(job, results, name):
    """Resolve a checked V5-B archive under the current results root."""
    link = job.e["sources"][name]
    return parent(results, "v5b_" + name, link["source"], link["sha256"])


def bind(job, results, done, smoke):
    """Rebuild the exact ordered D4 validation batches from V5-F."""
    plan = job.plan
    job.root, job.receipt = parent(
        results, "v5d_controls", job.e["source"], job.e["source_sha256"]
    )
    job.old = read_json(checked(job.root, "plan.json", job.receipt))
    path = job.root / "d4/final.pt"
    endpoint = read_json(checked(job.root, "d4/complete.json", job.receipt))
    check(
        not job.receipt["smoke"]
        and job.old["input_plan"] == plan
        and job.old["steps"] == 2048
        and job.old["arms"]["d4"] == ARMS["d4"]
        and endpoint == job.endpoints["d4"]
        and path.is_file()
        and path.resolve() == path
        and endpoint["sha256"] == job.receipt["sha256"]["d4/final.pt"],
        "D4 endpoint changed",
    )
    panel = table(checked(job.source, "panel.tsv", done))
    ref = table(checked(job.root, "d4/combined.tsv", job.receipt))
    batch = plan["batch"]
    check(
        fingerprint(ref.index) == plan["order"]
        and fingerprint(panel.index) == job.meta["panel_order"] == job.e["panel_order"]
        and len(panel) == job.meta["panel_n"]
        and panel.model.eq("d4").all()
        and panel[ref.columns].equals(ref.loc[panel.index])
        and np.allclose(
            panel.nt_per_unit, GRID / panel.s_local.clip(*job.head["s_local_clamp"])
        ),
        "validation order, speed or D4 reference drift",
    )
    if smoke or not set(job.stages).intersection(("p0", "p1", "p2")):
        panel = panel[panel[NT].eq(150)]
    if smoke:
        panel = panel.iloc[:batch]
    idx = ref.index.get_indexer(panel.index).reshape(-1, batch)
    check(
        len(panel)
        and (idx[:, 0] % batch == 0).all()
        and (np.diff(idx, axis=1) == 1).all()
        and (
            panel[NT].to_numpy().reshape(-1, batch)
            == panel[NT].to_numpy()[::batch, None]
        ).all(),
        "invalid original batches",
    )
    donors = None
    if set(job.stages).intersection(("p0", "p2")):
        src, rc = ancestor(job, results, "gate_transfer")
        b = read_json(checked(src, "plan.json", rc))
        donor = table(checked(src, "panel.tsv", rc))
        keys = [NT, FILE, "chunk_start_sample", "chunk_end_sample", "matching_spans"]
        check(
            not rc["smoke"]
            and b["input_plan"] == plan
            and fingerprint(donor.index) == b["panel_order"]
            and donor.loc[panel.index, keys].equals(panel[keys]),
            "background provenance drift",
        )
        donors = donor.loc[panel.index]
    panel = panel.assign(position=idx.ravel())
    job.panel = design(panel, donors, plan["settings"]["chunk_size_samples"])
    if donors is not None:
        print(
            "Reference head controls",
            int(job.panel.supported.sum()),
            "/",
            len(panel),
            "continuous upstream",
            int(job.panel.continuous_ok.sum()),
        )
    if set(job.stages).intersection(("p3", "p4")):
        long = panel[panel[NT].eq(150)]
        job.cuts = cuts_for(long, plan)
        records = read_long(checked(job.source, "p0_reads.tsv", done))
        job.center = (
            records[records.position.eq("center") & records.copies.eq(8)]
            .set_index("read_id")
            .loc[long.index]
        )
        check(
            job.center.index.equals(long.index)
            and job.center.cut_sample.eq(
                job.cuts.center + long.chunk_start_sample
            ).all(),
            "V5-F insertion coordinates changed",
        )
        print("Prefix intervention pairs", len(long))
    job.cache, rc = ancestor(job, results, "length_limits")
    entries = read_json(checked(job.cache, "signals.json", rc))["entries"]
    files = set(panel[FILE])
    job.entries = [x for x in entries if Path(x["path"]).name in files]
    check(
        len(files)
        == len(job.entries)
        == len({Path(x["path"]).name for x in job.entries}),
        "missing or duplicate caches",
    )
    print(
        "GPU",
        os.getenv("CUDA_VISIBLE_DEVICES") or "unset",
        "D4",
        panel.groupby(NT).size().to_dict(),
        "cache MiB",
        cache_size(job.cache, job.entries),
        "weights MiB",
        round(path.stat().st_size / 2**20, 1),
    )


def prepare(args, stages):
    """Read only required historical reports, stat inputs and check output safety."""
    paths, work, data = local_roots(args.config)
    results = work / paths.results_dir
    source, done = parent(results, "v5f_length_saturation", args.source)
    meta = read_json(checked(source, "plan.json", done))
    prior, rc = parent(
        results, "v5e_gate_mechanism", meta["source"], meta["source_sha256"]
    )
    e = read_json(checked(prior, "plan.json", rc))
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
        all(
            not v["smoke"]
            and not v["training"]
            and not v["test_evaluated"]
            and v["stages"] == list(PRIORITIES)
            for v in (meta, done, e, rc)
        )
        and plan == e["input_plan"]
        and not plan["test_evaluated"]
        and meta["parent_sha256"] == e["source_sha256"]
        and meta["seed"] == plan["training_seed"]
        and meta["label_source"] == plan["label_source"] == LABEL
        and meta["head"] == e["head"] == dict(plan["model_config"], rate_beta=0.0)
        and meta["head"]["poly_stride"] == GRID
        and not meta["head"]["use_exit_bias"],
        "need complete V5-F all and V5-E parent",
    )
    job = SimpleNamespace(
        out=out,
        source=source,
        source_hash=sha(source / "complete.json"),
        meta=meta,
        e=e,
        plan=plan,
        head=meta["head"],
        stages=stages,
        models=("d4",) if set(stages) - {"p5"} else (),
        endpoints={"d4": meta["endpoints"]["d4"]},
    )
    print("V5-G", stages, "output", out)
    if job.models:
        bind(job, results, done, args.smoke)
    if "p5" in stages:
        root, rc = ancestor(job, results, "length_mechanism")
        old = read_json(checked(root, "plan.json", rc))
        data = table(checked(root, "08_summary/read_decomposition.tsv", rc))
        scores = read_long(checked(source, "p5_reads.tsv", done))
        ref = scores[scores.model.eq("d4")].set_index("read_id")
        keys = [NT, FILE, "valid_frames", "label_source", "label_status"]
        check(
            old["hashes"] == plan["hashes"]
            and old["order"] == fingerprint(ref.index) == plan["order"]
            and data.split.eq("validation").all()
            and data.label_source.eq(LABEL).all()
            and ref[keys].equals(data[keys])
            and len(ref) == plan["selected"]
            and ref.index.is_unique
            and np.allclose(ref.raw_duration_ms, data.raw_duration_ms),
            "V5-F / V5-B timing alignment drift",
        )
        job.audit = ref.join(
            data[
                [
                    "chunk_start_sample",
                    "chunk_end_sample",
                    "platform_samples",
                    "matching_spans",
                    "has_platform",
                ]
            ]
        )
        print(
            "P5 D4 validation",
            len(ref),
            "with matched platform",
            int(data.has_platform.sum()),
        )
    return job


def execute(job, args):
    """Write to a fresh work directory and publish only complete requested stages."""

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
            sources=job.e["sources"],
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
        if "p5" in job.stages:
            tables.update(baselines(job))
        if job.models:
            from g_replay import replay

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

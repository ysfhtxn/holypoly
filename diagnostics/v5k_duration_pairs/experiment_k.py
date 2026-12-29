"""V5-K. Matched-duration evidence and D4/D10 frozen endpoint comparisons."""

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
from experiment_e import reference
from experiment_h import archive
from experiment_i import attach
from g_metrics import GRID, ID
from i_signals import selection, signals
from j_probes import DEPTHS, RIDGE, extract
from k_bias import bias_tables, holdout
from k_pairs import LENGTHS, coverage, gate_tables, match, speed_tables
from k_probe import PERMUTATIONS, compare, panel
from main import parent
from measures import save_table
from mechanism import utc
from mechanism_inputs import NAME
from probe import checked
from run import write_json

from holypoly.core.config import ConfigError
from holypoly.training.v5b_sampling import fingerprint

HERE = Path(__file__).resolve().parent
CPU = ("p0", "p1", "p2", "p4", "p5")
MODES = {"all": PRIORITIES, "cpu": CPU, "gpu": ("p3",)}


def options():
    """Accept one priority, CPU-only, GPU-only, or the shared six-stage replay."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", type=str.lower, choices=(*MODES, *PRIORITIES))
    parser.add_argument("--source", required=True, help="V5-J full all run name")
    parser.add_argument("--name", required=True)
    local = Path("configs/local.yaml")
    parser.add_argument(
        "--config",
        type=Path,
        default=local if local.is_file() else Path("configs/default.yaml"),
    )
    parser.add_argument("--smoke", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if not all(NAME.fullmatch(v) for v in (args.name, args.source)):
        parser.error("use simple run names")
    stages = MODES.get(args.stage, (args.stage,))
    if args.smoke and not set(stages) - set(CPU):
        parser.error("CPU stages always use the full validation archive")
    return args, stages


def inputs(job, results, done):
    """Bind V5-J to its original D4 and D10 endpoints via verified receipts."""
    current = job.meta
    chain = {}
    for group in (
        "v5i_speed_layers",
        "v5h_duration_response",
        "v5g_duration_controls",
        "v5f_length_saturation",
        "v5e_gate_mechanism",
    ):
        _, _, current = archive(
            results, group, current["source"], current["source_sha256"]
        )
        check(
            current["input_plan"] == job.plan
            and current["head"] == job.head
            and current["endpoints"]["d4"] == job.meta["endpoints"]["d4"],
            "D4 source drift",
        )
        chain[group] = current
    e = current
    g = chain["v5g_duration_controls"]
    job.root, job.receipt = parent(
        results, "v5d_controls", e["source"], e["source_sha256"]
    )
    job.old = read_json(checked(job.root, "plan.json", job.receipt))
    check(
        not job.receipt["smoke"]
        and not job.old["smoke"]
        and not job.old["test_evaluated"]
        and job.old["input_plan"] == job.plan
        and job.old["steps"] == 2048,
        "need full paired V5-D endpoints",
    )
    job.focus = table(checked(job.root, "p5_focus.tsv", job.receipt)).index
    link = g["sources"]["length_mechanism"]
    base, receipt = parent(
        results, "v5b_length_mechanism", link["source"], link["sha256"]
    )
    evidence = table(checked(base, "08_summary/read_decomposition.tsv", receipt))
    meta = read_json(checked(base, "plan.json", receipt))
    samples = evidence.chunk_end_sample - evidence.chunk_start_sample
    check(
        meta["mode"] == "full"
        and meta["order"] == job.plan["order"] == fingerprint(evidence.index)
        and meta["hashes"] == job.plan["hashes"]
        and len(evidence) == job.plan["selected"]
        and evidence.split.eq("validation").all()
        and evidence.label_source.eq(LABEL).all()
        and evidence[FILE].notna().all()
        and evidence.sample_rate_hz.gt(0).all()
        and samples.between(1, job.plan["settings"]["chunk_size_samples"]).all()
        and evidence.valid_frames.eq((samples + GRID - 1) // GRID).all()
        and np.allclose(
            evidence.raw_duration_ms, 1000 * samples / evidence.sample_rate_hz
        ),
        "inconsistent validation coordinates or timing",
    )
    job.evidence = evidence
    for tag in ("d4", "d10"):
        rows = reference(job, tag)
        failed = rows.shared_status.eq("failure")
        expected = rows.predicted_nt.mask(rows.early_status.eq("zero_nt"), 0).mask(
            failed
        )
        check(
            job.endpoints[tag] == e["endpoints"][tag]
            and np.isclose(
                job.endpoints[tag]["timing"]["train_median"], job.plan["train_median"]
            )
            and rows.early_status.isin(["zero_nt", "poly_present"]).all()
            and rows.status.eq(rows.early_status.mask(failed, "failure")).all()
            and np.allclose(
                expected, rows.combined_nt, atol=0.01, rtol=0, equal_nan=True
            ),
            f"{tag} status or endpoint drift",
        )
        job.refs[tag] = rows.assign(
            failure=failed,
            s_used=GRID / rows.nt_per_unit,
            sample_rate_hz=evidence.sample_rate_hz,
        )
    d4 = job.refs["d4"]
    check(d4.s_local.equals(job.refs["d10"].s_local), "different endpoint speeds")
    prior = read_long(checked(job.source, "p5_reads.tsv", done))
    anchor = prior[
        prior.protocol.eq("leave_file_out") & prior.method.eq("native")
    ].set_index(ID)
    keys = [FILE, NT, "quality_tier", "speed_reliability", "valid_frames", "failure"]
    check(
        anchor[keys].equals(d4[keys])
        and np.allclose(anchor.native_nt, d4.predicted_nt, atol=0.01, rtol=0)
        and np.allclose(
            anchor.estimate_nt, d4.combined_nt, atol=0.01, rtol=0, equal_nan=True
        ),
        "V5-J native readout mismatch",
    )
    return chain["v5h_duration_response"]


def prepare(args, stages):
    """Check source identities, sample order and output safety without signal IO."""
    started = utc()
    paths, work, data = local_roots(args.config)
    results = work / paths.results_dir
    root, done, meta = archive(results, "v5j_length_transfer", args.source)
    plan = meta["input_plan"]
    head = meta["head"]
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
        f"unsafe or existing output {out}",
    )
    check(
        not plan["test_evaluated"]
        and meta["label_source"] == plan["label_source"] == LABEL
        and meta["seed"] == plan["training_seed"]
        and head == dict(plan["model_config"], rate_beta=0.0)
        and head["poly_stride"] == GRID
        and not head["use_exit_bias"]
        and head["s_local_clamp"][0]
        <= plan["train_median"]
        <= head["s_local_clamp"][1],
        "incompatible validation plan or timing units",
    )
    job = SimpleNamespace(
        started=started,
        source=root,
        source_hash=sha(root / "complete.json"),
        stages=stages,
        meta=meta,
        plan=plan,
        head=head,
        endpoints={},
        refs={},
        out=out,
        models=("d4",) if "p3" in stages else (),
    )
    h = inputs(job, results, done)
    d4 = job.refs["d4"]
    job.candidates, job.pairs = match(d4, plan["training_seed"])
    job.matched = job.candidates.index[job.candidates.matched]
    print("V5-K", stages, "output", out)
    print(
        "Validation",
        len(d4),
        "candidates",
        len(job.candidates),
        "pairs",
        len(job.pairs),
        "same samples",
        int(job.pairs.exact_raw.sum()),
        "files",
        job.pairs[FILE].nunique(),
    )
    if job.models:
        job.natural, job.probe_pairs = panel(
            d4, job.pairs, args.smoke, plan["training_seed"]
        )
        job.scan = selection(job)
        # V5-I's cache resolver starts from the V5-H plan.
        cache_job = SimpleNamespace(
            meta=h,
            plan=job.plan,
            head=job.head,
            endpoints=job.endpoints,
            scan=job.scan,
            models=job.models,
        )
        attach(cache_job, results)
        check(
            cache_job.root == job.root and cache_job.receipt == job.receipt,
            "different D4 source for replay",
        )
        job.cache, job.entries = cache_job.cache, cache_job.entries
        print(
            "P3 pairs",
            len(job.probe_pairs),
            "batches",
            (len(job.natural) + plan["batch"] - 1) // plan["batch"],
        )
    return job


def tables_for(job, device=None):
    """Keep single-priority and joint execution on identical paired samples."""
    tables = {}
    for stage in job.stages:
        print("Running", stage)
        if stage == "p0":
            tables.update(coverage(job.candidates, job.pairs))
        elif stage == "p3":
            features = extract(job, signals(job), device)
            tables.update(
                compare(
                    job.natural, job.probe_pairs, features, job.plan["training_seed"]
                )
            )
        else:
            handler = {
                "p1": gate_tables,
                "p2": speed_tables,
                "p4": holdout,
                "p5": bias_tables,
            }
            tables.update(handler[stage](job))
    return tables


def execute(job, args):
    """Commit complete tables to a new external directory, preserving prior runs."""
    gpu = os.getenv("CUDA_VISIBLE_DEVICES", "")
    check(not job.models or re.fullmatch("[0-9]+", gpu), "export one physical GPU_ID")
    out = job.out
    out.mkdir(parents=True)
    try:
        record = dict(
            started=job.started,
            options=vars(args),
            command=sys.argv,
            config_sha256=sha(args.config),
            source=job.source,
            source_sha256=job.source_hash,
            stages=job.stages,
            smoke=args.smoke,
            input_plan=job.plan,
            head=job.head,
            endpoints=job.endpoints,
            models=job.models,
            training=False,
            test_evaluated=False,
            label_source=LABEL,
            seed=job.plan["training_seed"],
            layers=DEPTHS,
            ridge=RIDGE,
            permutations=PERMUTATIONS,
            matched_lengths=LENGTHS,
            matched_pairs=len(job.pairs),
            same_samples=int(job.pairs.exact_raw.sum()),
            matching="same file, same Hz, same frame count, smallest raw gap first",
            d_source=job.root,
            d_receipt_sha256=sha(job.root / "complete.json"),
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
        if hasattr(job, "scan"):
            record.update(
                cache=job.cache,
                cache_order=fingerprint(job.scan.index),
                cache_n=len(job.scan),
                entries=job.entries,
            )
        device = setup(out, job.plan, record, gpu) if job.models else None
        write_json(out / "plan.json", record)
        tables = tables_for(job, device)
        check(
            all(
                len(tables[f"{s}_{key}"])
                for s in job.stages
                for key in ("reads", "summary")
            ),
            "missing priority output",
        )
        for name, data in tables.items():
            save_table(data, out / f"{name}.tsv")
        write_json(
            out / "complete.json",
            dict(
                status="complete",
                finished=utc(),
                stages=job.stages,
                smoke=args.smoke,
                test_evaluated=False,
                training=False,
                sha256={p.name: sha(p) for p in out.iterdir() if p.is_file()},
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

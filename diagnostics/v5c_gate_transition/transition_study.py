"""V5-C stage V. Frozen same-read sweeps and matched duration comparisons."""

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
from cohort import LABEL, NT, PROJECT, check, local_roots, read_json, sha, table
from duration_study import prepare_gpu
from duration_tables import MODELS
from main import parent
from measures import save_table
from mechanism import utc
from mechanism_inputs import NAME
from probe import checked
from run import write_json
from transition_pairs import HIGH, LOW, STEP, audits, frame_pairs, zero_pairs
from window_metrics import ID

from holypoly.core.config import ConfigError
from holypoly.training.v5b_sampling import fingerprint

HERE = Path(__file__).resolve().parent
CPU = ("p0", "p5")
GPU = ("p1", "p2", "p3", "p4")


def options():
    """Make replay opt-in, with a new destination for every run."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "stage", choices=(*PRIORITIES, "all", "gpu", "cpu"), type=str.lower
    )
    parser.add_argument("--source", required=True)
    parser.add_argument("--name", required=True)
    local = Path("configs/local.yaml")
    parser.add_argument(
        "--config",
        type=Path,
        default=local if local.is_file() else Path("configs/default.yaml"),
    )
    parser.add_argument("--smoke", action="store_true", help="one intact GPU batch")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not all(NAME.fullmatch(x) for x in (args.name, args.source)):
        parser.error("use simple --name and --source")
    return args


def load_tables(results, root, done, meta):
    """Verify exact read alignment, acquisition rate and prior control identities."""
    plan = meta["input_plan"]
    prior, rc = parent(
        results, "v5c_gate_specificity", meta["source"], meta["source_sha256"]
    )
    full = table(checked(prior, "p4_reads.tsv", rc))
    qc, receipt = parent(results, "v5b_length_mechanism", plan["output"])
    fields = [NT, "valid_frames", "s_local", "chunk_start_sample", "chunk_end_sample"]
    timing = pd.read_csv(
        checked(qc, "08_summary/read_decomposition.tsv", receipt),
        sep="\t",
        usecols=[ID, "sample_rate_hz", "split", *fields],
        dtype={ID: str},
        float_precision="round_trip",
    ).set_index(ID)
    check(
        timing.split.eq("validation").all()
        and timing.sample_rate_hz.gt(0).all()
        and timing[fields].equals(full[fields])
        and full.label_source.eq(LABEL).all()
        and fingerprint(full.index) == plan["order"]
        and len(full) == meta["validation_n"],
        "incompatible validation timing",
    )
    full = full.assign(
        samples=full.chunk_end_sample - full.chunk_start_sample,
        sample_rate_hz=timing.sample_rate_hz,
    )
    scores = read_long(checked(root, "p5_reads.tsv", done))
    check(
        len(scores) == 2 * len(full) and not scores.duplicated(["model", ID]).any(),
        "invalid score rows",
    )
    for tag in MODELS:
        arm = scores[scores.model.eq(tag)].set_index(ID)
        check(
            arm[[NT, "s_local", "valid_frames"]].equals(
                full[[NT, "s_local", "valid_frames"]]
            )
            and arm.status.equals(full[tag + "_status"])
            and np.allclose(arm.predicted_nt, full[tag + "_nt"], rtol=0, atol=0.01)
            and np.allclose(
                arm.gate_frames, full[tag + "_gate_frames"], rtol=0, atol=0.01
            ),
            "incompatible validation scores",
        )
    return full, scores, sha(qc / "complete.json")


def prepare(args):
    """Require a completed fourth stage and preflight without reading signals."""
    paths, work, data = local_roots(args.config)
    results = work / paths.results_dir
    root, done = parent(results, "v5c_gate_duration", args.source)
    meta = read_json(checked(root, "plan.json", done))
    plan = meta["input_plan"]
    check(
        not done["smoke"]
        and not meta["smoke"]
        and not meta["training"]
        and not meta["test_evaluated"]
        and done["stages"] == meta["stages"] == list(PRIORITIES)
        and plan["model_config"]["poly_stride"] == 6
        and not plan["model_config"]["use_exit_bias"]
        and meta["arms"] == [[k, "tuned"] for k in MODELS],
        "use a complete non-smoke stage IV all run",
    )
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
        "unsafe or existing output, use a new --name",
    )
    stages = {"cpu": CPU, "gpu": GPU, "all": PRIORITIES}.get(args.stage, (args.stage,))
    full, scores, timing_hash = load_tables(results, root, done, meta)
    job = SimpleNamespace(
        out=out,
        root=root,
        source_hash=sha(root / "complete.json"),
        stages=stages,
        gpu=bool(set(GPU) & set(stages)),
        full=full,
        scores=scores,
        plan=plan,
        seed=meta["seed"],
        timing_hash=timing_hash,
        controls=meta["controls"],
        arms=tuple((m, "tuned") for m in MODELS),
    )
    print("Stages", stages, "validation", len(full), "output", out)
    if "p0" in stages:
        job.frame_pairs = frame_pairs(full)
        print("P0 pairs", job.frame_pairs.match.value_counts().to_dict())
    if "p5" in stages:
        job.zero_pairs = zero_pairs(full)
        print("P5 exact duration pairs", len(job.zero_pairs))
    if job.gpu:
        from transition_replay import verify_grid

        job.panel = table(checked(root, "panel.tsv", done))
        check(
            fingerprint(job.panel.index) == meta["panel_order"]
            and job.panel.sample_rate_hz.equals(
                full.loc[job.panel.index, "sample_rate_hz"]
            ),
            "stage IV panel drift",
        )
        prepare_gpu(job, results, meta, args.smoke)
        verify_grid(job)
        if "p4" in stages:
            prev = read_long(checked(root, "p1_reads.tsv", done))
            job.background = prev[prev.condition.eq("background")].set_index(
                ["model", ID]
            )
    return job


def execute(job, args):
    """Keep all generated tables and caches under the verified external run."""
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
            timing_sha256=job.timing_hash,
            input_plan=job.plan,
            seed=job.seed,
            validation_n=len(job.full),
            controls=job.controls,
            arms=job.arms,
            training=False,
            test_evaluated=False,
            smoke=args.smoke,
            frame_grid=[LOW, HIGH, STEP],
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
            from transition_replay import CROSS, EXTRA, SIZE, replay

            device = setup(out, job.plan, record, gpu)
            record.update(
                panel_order=fingerprint(job.panel.index),
                panel_n=len(job.panel),
                trace=job.trace_root,
                trace_sha256=sha(job.trace_root / "complete.json"),
                factor_frames=CROSS,
                padding_samples=EXTRA,
                window_samples=SIZE,
            )
        write_json(out / "plan.json", record)
        audits(job)
        if job.gpu:
            save_table(job.panel.reset_index(), out / "panel.tsv")
            replay(job, device)
        files = {p.name: sha(p) for p in out.iterdir() if p.is_file()}
        check(all(f"{s}_summary.tsv" in files for s in job.stages), "missing stage")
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
    except BaseException as exc:
        write_json(
            out / "failure.json",
            dict(status="failure", reason=str(exc), finished=utc()),
        )
        raise


if __name__ == "__main__":
    args = options()
    try:
        job = prepare(args)
        if args.run:
            execute(job, args)
        else:
            print(
                "Preflight only. No signals, weights, training manifest, GPU or output."
            )
    except (ConfigError, ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc

"""Isolated P0–P5 diagnostic on paired v5 validation reads and cached schedules."""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from cohort import NT, PROJECT, check, local_roots, read_json, relocated, sha, table
from contrasts import sources
from followup import probe_paths
from learning import STEPS, train
from main import alignment_inputs, parent
from mechanism import utc
from mechanism_inputs import NAME
from paired import MODELS
from platforms import select
from probe import checked
from quick import archive
from replay import CONTROLS, replay
from run import write_json

from holypoly.training.v5b_sampling import fingerprint

HERE = Path(__file__).resolve().parent
QUICK = ("p1", "p2", "p3", "p4", "p5-frozen")
TRAIN = ("p0", "p5-train")
GROUPS = {
    "quick": QUICK,
    "train": TRAIN,
    "all": QUICK + TRAIN,
    "p5": ("p5-frozen", "p5-train"),
}


def options():
    """Preflight is the default and never creates output directories."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", choices=(*GROUPS, *QUICK, *TRAIN))
    parser.add_argument(
        "--source", required=True, help="completed v5b_block1 quick run"
    )
    parser.add_argument("--trace", help="completed 512-step v5b_block1 P4 run")
    parser.add_argument("--name", required=True)
    parser.add_argument("--smoke-steps", type=int, choices=(2,))
    local = Path("configs/local.yaml")
    parser.add_argument(
        "--config",
        type=Path,
        default=local if local.is_file() else Path("configs/default.yaml"),
    )
    parser.add_argument(
        "--dataset-dir", type=Path, default=Path("metadata/polyA2p5per-v5-a-70000")
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--dry-run", action="store_true")
    action.add_argument("--run", action="store_true")
    args = parser.parse_args()
    stages = GROUPS.get(args.stage, (args.stage,))
    for value in [
        args.name,
        args.source,
        args.trace if args.trace is not None else "unused",
    ]:
        if not NAME.fullmatch(value):
            parser.error("invalid run name")
    if set(TRAIN).intersection(stages) and not args.trace:
        parser.error("P0 and P5 training require --trace <completed 512-step run>")
    if args.smoke_steps and not set(TRAIN).intersection(stages):
        parser.error("--smoke-steps applies to training only")
    return args, stages


def cache_size(folder, entries):
    """Stat expected cache files without opening any signal."""
    size = 0
    for entry in entries:
        path = folder / "cache" / entry["name"]
        check(
            path.parent == folder / "cache"
            and path.resolve() == path
            and path.is_file(),
            f"missing or unsafe archive {path}",
        )
        size += path.stat().st_size
    return round(size / 2**20, 1)


def training_inputs(args, paths, work, data, results, out, plan, prior, panel, initial):
    """Require the completed 512-step cache, shared validation order and C seed."""
    trace, done = parent(results, "v5b_block1", args.trace)
    old = read_json(checked(trace, "plan.json", done))
    cfg = read_json(checked(trace, "p4_config.json", done))
    entries = read_json(checked(trace, "signals.json", done))["entries"]
    check(
        "p4" in done["stages"]
        and old["options"]["steps"] == STEPS[-1]
        and not old["test_evaluated"]
        and old["source_sha256"] == prior["source_sha256"]
        and old["input_plan"]["standardisation"] == plan["standardisation"]
        and old["input_plan"]["hashes"] == plan["hashes"]
        and cfg["initial_sha256"] == initial
        and cfg["seed"] == plan["training_seed"]
        and table(checked(trace, "panel.tsv", done)).equals(panel),
        "training archive does not match frozen panel",
    )
    for tag in MODELS:
        checked(trace, tag + "/sampling.json", done)
        for step in (0, 32, 64, 128, 256, 512):
            checked(trace, f"{tag}/step_{step:04d}/reads.tsv", done)
    local = probe_paths(plan, paths, work)
    raw = Path(local["raw_root"])
    check(not out.is_relative_to(raw), "unsafe output under POD5")
    base, digest, files = sources(args, results, work, data, local)
    check(digest == initial, "initial C checkpoint mismatch")
    print(
        "Training cache",
        sum(e["count"] for e in entries),
        "reads",
        cache_size(trace, entries),
        "MiB. Inputs",
        round(sum(p.stat().st_size for p in files.values()) / 2**20, 1),
        "MiB",
    )
    return trace, done, entries, raw, base, initial, files


def prepare(args, stages):
    """Check all small archived controls and ensure a fresh external destination."""
    paths, work, data = local_roots(args.config)
    results = work / paths.results_dir
    out = results / "v5b_gate_physics" / args.name
    roots = [PROJECT, data, work / "metadata", work / "inputs", work / "models"]
    if paths.pod5_root:
        roots.append(paths.pod5_root.resolve())
    check(
        out.resolve() == out
        and out.is_relative_to(work)
        and all(not out.is_relative_to(r) for r in roots),
        "unsafe output",
    )
    check(
        not out.exists() and not out.is_symlink(), f"use a fresh --name, {out} exists"
    )
    old, done = parent(results, "v5b_block1", args.source)
    prior = read_json(checked(old, "plan.json", done))
    tcn, receipt = parent(
        results, "v5b_tcn_probe", prior["source"], prior["source_sha256"]
    )
    upstream = read_json(checked(tcn, "plan.json", receipt))
    src, _ = parent(
        results,
        "v5b_length_limits",
        upstream["training_source"],
        upstream["training_sha256"],
    )
    receipt, plan, entries, refs, validation, initial = archive(src)
    panel = table(checked(old, "panel.tsv", done))
    check(
        {"p0", "p3"} <= set(done["stages"])
        and not prior["test_evaluated"]
        and not out.is_relative_to(Path(plan["raw_root"]).resolve())
        and Path(prior["training_source"]).name == src.name
        and fingerprint(panel.index) == prior["panel_order"] == upstream["panel_order"]
        and len(panel) % plan["batch"] == 0
        and panel.equals(validation.loc[panel.index])
        and prior["input_plan"]["hashes"]
        == upstream["input_plan"]["hashes"]
        == plan["hashes"],
        "validation order, inputs or training source changed",
    )
    frozen = training = None
    if set(QUICK).intersection(stages):
        joined, frames = alignment_inputs(results, upstream, src, receipt, panel, plan)
        controls = {}
        if "p1" in stages:
            df = pd.read_csv(
                checked(old, "p0_reads.tsv", done), sep="\t", dtype={"read_id": str}
            )
            for tag in MODELS:
                for key in CONTROLS.values():
                    part = df[df.model.eq(tag) & df.variant.eq(key)].set_index(
                        "read_id"
                    )
                    check(
                        part.index.equals(panel.index) and part[NT].equals(panel[NT]),
                        "unpaired Block 1 controls",
                    )
                    controls[tag, key] = part
        seq = None
        if "p3" in stages:
            seq = relocated(
                plan["files"]["sequence_manifest"],
                Path(plan["output"]).parents[2],
                work,
            )
            check(
                not seq.is_relative_to(data)
                and not seq.is_relative_to(Path(plan["raw_root"])),
                "unsafe sequence manifest",
            )
            print(
                "Reference-head metadata", round(seq.stat().st_size / 2**20, 1), "MiB"
            )
        if set(("p1", "p2", "p3", "p4")).intersection(stages):
            print("Frozen cache", cache_size(src, entries), "MiB")
        if "p2" in stages or "p3" in stages:
            print(
                "Eligible insertions",
                int(select(joined, plan).p2_reason.eq("").sum()),
                "/",
                len(panel),
            )
        frozen = entries, joined, frames, refs, controls, seq
    if set(TRAIN).intersection(stages):
        training = training_inputs(
            args, paths, work, data, results, out, plan, prior, panel, initial
        )
        print(
            "Training",
            2 * len(set(TRAIN).intersection(stages)),
            "arms x",
            args.smoke_steps or STEPS[-1],
            "steps",
        )
    print(
        "Stages",
        stages,
        "GPU",
        os.getenv("CUDA_VISIBLE_DEVICES") or "unset",
        "output",
        out,
    )
    return out, old, src, receipt, panel, plan, frozen, training, data


def execute(args, stages, inputs):
    """Create only new outputs and receipts. Never train from validation checkpoints."""
    out, old, src, receipt, panel, plan, frozen, training, data = inputs
    gpu = bool(training or set(("p1", "p2", "p3")).intersection(stages))
    physical = os.getenv("CUDA_VISIBLE_DEVICES", "")
    check(not gpu or re.fullmatch("[0-9]+", physical), "set GPU_ID to one physical GPU")
    out.mkdir(parents=True)
    try:
        config = dict(
            started=utc(),
            source=old,
            source_sha256=sha(old / "complete.json"),
            training_source=src,
            training_sha256=sha(src / "complete.json"),
            input_plan=plan,
            options=vars(args),
            command=sys.argv,
            stages=stages,
            panel_order=fingerprint(panel.index),
            test_evaluated=False,
            smoke=bool(args.smoke_steps),
            config_sha256=sha(args.config),
            git=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            bonito=subprocess.check_output(
                ["git", "-C", "src/bonito", "rev-parse", "HEAD"], text=True
            ).strip(),
            code={p.name: sha(p) for p in [*HERE.glob("*.py"), HERE / "run.sh"]},
            python=sys.version,
            pandas=pd.__version__,
            numpy=np.__version__,
        )
        if training:
            config.update(
                trace=training[0], trace_sha256=sha(training[0] / "complete.json")
            )
        device = None
        if gpu:
            for key in (
                "TMPDIR",
                "XDG_CACHE_HOME",
                "TORCH_HOME",
                "TRITON_CACHE_DIR",
                "TORCHINDUCTOR_CACHE_DIR",
                "CUDA_CACHE_PATH",
                "NUMBA_CACHE_DIR",
                "TORCH_EXTENSIONS_DIR",
            ):
                folder = out / "cache" / key
                folder.mkdir(parents=True)
                os.environ[key] = str(folder)
            import torch

            from holypoly.training.engine import (
                require_single_cuda_device,
                set_random_seed,
            )

            device = torch.device("cuda:0")
            require_single_cuda_device(device)
            check(torch.cuda.device_count() == 1, "select one GPU")
            set_random_seed(plan["training_seed"])
            config.update(
                physical_gpu=physical,
                gpu=torch.cuda.get_device_name(0),
                torch=str(torch.__version__),
                cuda=torch.version.cuda,
            )
        write_json(out / "plan.json", config)
        panel.to_csv(out / "panel.tsv", sep="\t", mode="x")
        if frozen:
            entries, joined, frames, refs, controls, seq = frozen
            rows = select(joined, plan, seq)
            if seq is not None:
                print(
                    "Matched backgrounds",
                    int(rows.p3_reason.eq("").sum()),
                    "/",
                    len(rows),
                )
            replay(
                src,
                receipt,
                entries,
                rows,
                frames,
                refs,
                plan,
                controls,
                stages,
                out,
                device,
            )
        if training:
            train(out, training, panel, plan, data, device, stages, args.smoke_steps)
        hashes = {
            str(p.relative_to(out)): sha(p)
            for p in out.rglob("*")
            if p.is_file() and "cache" not in p.relative_to(out).parts
        }
        write_json(
            out / "complete.json",
            dict(
                status="complete",
                finished=utc(),
                stages=stages,
                smoke=bool(args.smoke_steps),
                test_evaluated=False,
                sha256=hashes,
                peak_gpu_mib=torch.cuda.max_memory_allocated() / 2**20 if gpu else None,
            ),
        )
        print("Completed", out)
    except BaseException as exc:
        write_json(
            out / "failure.json",
            dict(status="failure", finished=utc(), reason=str(exc)),
        )
        raise


def main():
    """Resolve the stage set exactly once for dry-run and execution."""
    args, stages = options()
    inputs = prepare(args, stages)
    if args.run:
        execute(args, stages, inputs)
    else:
        print("Preflight only. No GPU, weights, manifests, signals or outputs.")


if __name__ == "__main__":
    main()

"""Validation-only V5-B saturation, Rate ablations and length extrapolation."""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from cohort import FILE, NT, PROJECT, check, local_roots, read_json, sha, table
from contrasts import arms, run_training, sources
from followup import archive, probe_paths
from independent import external_paths, run_external
from interventions import select_panel
from mechanism import utc
from mechanism_inputs import NAME
from run import write_json
from saturation import cuts_for, run_probes

from holypoly.training.v5b_sampling import fingerprint

HERE = Path(__file__).resolve().parent
STAGES = ("p0", "p1", "p2", "p3", "p4")


def options():
    """Keep GPU work and training input access out of preflight."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", choices=("all", "probes", "train", *STAGES))
    parser.add_argument(
        "--source", required=True, help="completed length followup run with probes"
    )
    parser.add_argument("--name", required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument(
        "--dataset-dir", type=Path, default=Path("metadata/polyA2p5per-v5-a-70000")
    )
    parser.add_argument("--smoke-steps", type=int, default=0)
    parser.add_argument("--external-manifest", type=Path)
    parser.add_argument("--external-pod5-root", type=Path)
    parser.add_argument("--verified-labels", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()
    check(0 <= args.smoke_steps <= 16, "--smoke-steps must be 1..16 or omitted")
    check(NAME.fullmatch(args.source) and NAME.fullmatch(args.name), "unsafe run name")
    return args


def choose(args):
    """Defer P4 explicitly when no independent observations are available."""
    stages = {"probes": STAGES[:2], "train": STAGES[2:4], "all": STAGES}.get(
        args.stage, (args.stage,)
    )
    supplied = args.external_manifest or args.external_pod5_root or args.verified_labels
    if supplied:
        check(
            "p4" in stages and not args.smoke_steps,
            "external inputs require all or p4 without smoke",
        )
        check(
            args.external_manifest and args.external_pod5_root, "incomplete P4 inputs"
        )
    if args.stage == "all" and not supplied:
        print("P4 pending independent >150 nt data. No P4 results will be claimed.")
        return STAGES[:4]
    if args.stage == "p4":
        check(supplied, "P4 requires --external-manifest and --external-pod5-root")
    return stages


def prepare(args, stages):
    """Verify both prior receipts and the exact selected intervention cohort."""
    paths, work, data = local_roots(args.config)
    results = work / paths.results_dir
    src = results / "v5b_length_followup" / args.source
    out = results / "v5b_length_limits" / args.name
    excluded = [PROJECT, data, work / "metadata", work / "inputs", work / "models"]
    for path in (src, out):
        check(
            path.resolve() == path
            and path.is_relative_to(work)
            and not any(path.is_relative_to(p) for p in excluded),
            f"unsafe path {path}",
        )
    check(
        not out.exists() and not out.is_symlink(),
        f"output exists, choose another --name {out}",
    )
    receipt = read_json(src / "complete.json")
    check(
        receipt["status"] == "complete"
        and not receipt["test_evaluated"]
        and {"plan.json", "panel.tsv", "p2/probe.tsv"} <= receipt["sha256"].keys(),
        "need a completed followup with P2 probes",
    )
    for key, digest in receipt["sha256"].items():
        path = src / key
        check(
            path.is_relative_to(src) and path.resolve() == path and sha(path) == digest,
            f"changed followup result {key}",
        )
    previous = read_json(src / "plan.json")
    source_name = Path(previous["source"]).name
    check(NAME.fullmatch(source_name), "unsafe mechanism source")
    root = results / "v5b_length_mechanism" / source_name
    check(
        root.resolve() == root
        and sha(root / "complete.json") == previous["source_sha256"],
        "wrong mechanism run",
    )
    df, frames, archived = archive(root)
    check(
        archived["checkpoint_sha256"] == previous["input_plan"]["checkpoint_sha256"]
        and not previous["test_evaluated"],
        "checkpoint differs",
    )
    plan = probe_paths(archived, paths, work)
    check(not out.is_relative_to(Path(plan["raw_root"])), "unsafe raw root")
    panel = select_panel(
        df, plan, previous["options"]["seed"], previous["options"]["per_group"]
    )
    stored = table(src / "panel.tsv")
    check(
        fingerprint(panel.index) == previous["panel_order"]
        and panel.index.equals(stored.index)
        and all(
            np.array_equal(panel[k], stored[k])
            for k in (NT, FILE, "panel", "cut_frame", "valid_frames")
        ),
        "intervention panel mismatch",
    )
    if args.smoke_steps:
        panel = panel.groupby("panel").head(1)
    inputs = None
    if {"p2", "p3"}.intersection(stages):
        inputs = sources(args, results, work, data, plan)
        steps = args.smoke_steps or plan["global_step"]
        print(
            "Fresh training",
            arms(stages),
            "steps per arm",
            steps,
            "total",
            len(arms(stages)) * steps,
        )
        print(
            "Smoke includes V5-A metadata audit. Full run caches about 3.5 GiB signal."
        )
    if {"p0", "p1"}.intersection(stages):
        for row in panel.itertuples():
            cuts_for(row, plan["model_config"]["poly_stride"])
        print(
            "Probes",
            len(panel),
            "reads",
            round(4 * panel.raw_signal_length.sum() / 2**20, 2),
            "MiB",
        )
    external = external_paths(args, out, work) if "p4" in stages else None
    print("Stages", stages, "GPU", os.getenv("CUDA_VISIBLE_DEVICES"), "output", out)
    return work, data, src, out, df, frames, plan, panel, inputs, external


def execute(args, stages, prepared):
    """Publish a new external run and separate pending stages from completed work."""
    work, data, src, out, df, frames, plan, panel, inputs, external = prepared
    physical = os.getenv("CUDA_VISIBLE_DEVICES", "")
    check(re.fullmatch("[0-9]+", physical), "set GPU_ID to a single physical device")
    out.mkdir(parents=True)
    try:
        for key in (
            "TMPDIR",
            "TORCH_HOME",
            "XDG_CACHE_HOME",
            "CUDA_CACHE_PATH",
            "TRITON_CACHE_DIR",
            "TORCHINDUCTOR_CACHE_DIR",
            "TORCH_EXTENSIONS_DIR",
            "NUMBA_CACHE_DIR",
        ):
            path = out / "cache" / key
            path.mkdir(parents=True)
            os.environ[key] = str(path)
        import torch

        from holypoly.training.engine import require_single_cuda_device, set_random_seed

        device = torch.device("cuda:0")
        require_single_cuda_device(device)
        check(torch.cuda.device_count() == 1, "select one GPU")
        set_random_seed(plan["training_seed"])
        pending = ["p4"] if args.stage == "all" and not external else []
        record = dict(
            started=utc(),
            source=str(src),
            output=str(out),
            source_sha256=sha(src / "complete.json"),
            input_plan=plan,
            test_evaluated=False,
            command=sys.argv,
            options=vars(args),
            stages=stages,
            pending=pending,
            smoke=bool(args.smoke_steps),
            panel_order=fingerprint(panel.index),
            python=sys.version,
            numpy=np.__version__,
            pandas=pd.__version__,
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(0),
            physical_gpu=physical,
            git=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            bonito=subprocess.check_output(
                ["git", "-C", "src/bonito", "rev-parse", "HEAD"], text=True
            ).strip(),
            code={p.name: sha(p) for p in [*HERE.glob("*.py"), HERE / "run.sh"]},
        )
        write_json(out / "plan.json", record)
        if {"p0", "p1"}.intersection(stages):
            run_probes(out, panel, frames, plan, device, stages)
        if inputs:
            run_training(
                out,
                stages,
                args.smoke_steps,
                df,
                plan,
                inputs,
                device,
                record,
                work,
                data,
            )
        if external:
            run_external(out, external, plan, device)
        files = [
            p
            for p in out.rglob("*")
            if p.is_file() and "cache" not in p.relative_to(out).parts
        ]
        write_json(
            out / "complete.json",
            dict(
                status="complete",
                finished=utc(),
                stages=stages,
                pending=pending,
                smoke=bool(args.smoke_steps),
                test_evaluated=False,
                peak_gpu_mib=torch.cuda.max_memory_allocated() / 2**20,
                sha256={str(p.relative_to(out)): sha(p) for p in files},
            ),
        )
        print("Completed", stages, "pending", pending, out / "complete.json")
    except BaseException as error:
        write_json(
            out / "failure.json",
            dict(status="failure", finished=utc(), reason=str(error)),
        )
        raise


def main():
    """Default to read-only preflight on the target host."""
    args = options()
    stages = choose(args)
    prepared = prepare(args, stages)
    if args.run:
        execute(args, stages, prepared)
    else:
        print("Dry run only. No manifest, signals, weights, GPU or outputs.")


if __name__ == "__main__":
    main()

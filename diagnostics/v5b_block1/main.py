"""Follow up a completed TCN probe. Training is a separate opt-in stage."""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from alignment import region_masks, run_alignment
from cohort import FILE, NT, PROJECT, check, local_roots, read_json, sha, table
from contrasts import sources
from followup import probe_paths
from mechanism import utc
from mechanism_inputs import NAME
from paired import MODELS
from probe import checked
from quick import archive
from run import write_json
from swaps import run_swaps, variants
from trajectory import run_trace

from holypoly.training.v5b_sampling import fingerprint

HERE = Path(__file__).resolve().parent
QUICK = ("p0", "p1", "p2", "p3")


def options():
    """Only --run executes probes. Quick and single stages share one interface."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", choices=("quick", *QUICK, "p4"))
    parser.add_argument("--source", required=True, help="completed v5b_tcn_probe run")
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
    parser.add_argument("--steps", type=int, choices=(256, 512))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()
    check(NAME.fullmatch(args.source) and NAME.fullmatch(args.name), "unsafe run name")
    check(args.steps is None or args.stage == "p4", "--steps is for P4 only")
    if args.stage == "p4" and args.steps is None:
        args.steps = 512
    return args


def parent(results, group, path, digest=None):
    """Locate a trusted completed source by run name even on a new mount point."""
    name = Path(path).name
    check(NAME.fullmatch(name), "unsafe source")
    folder = results / group / name
    file = folder / "complete.json"
    check(
        file.resolve() == file and (not digest or sha(file) == digest),
        f"changed {group} receipt",
    )
    done = read_json(file)
    check(
        done["status"] == "complete" and not done.get("test_evaluated", False),
        "incomplete source",
    )
    return folder, done


def alignment_inputs(results, prior, src, receipt, panel, plan):
    """Verify the historical archive chain and join only same-coordinate platforms."""
    gate, done = parent(
        results, "v5b_gate_dependence", prior["source"], prior["source_sha256"]
    )
    frames = pd.read_csv(
        checked(gate, "p0_frames.tsv", done), sep="\t", dtype={"read_id": str}
    )
    previous = read_json(checked(src, "plan.json", receipt))
    follow, summary = parent(
        results, "v5b_length_followup", previous["source"], previous["source_sha256"]
    )
    saved = read_json(checked(follow, "plan.json", summary))
    root, confirmation = parent(
        results, "v5b_length_mechanism", saved["source"], saved["source_sha256"]
    )
    path = checked(root, "08_summary/read_decomposition.tsv", confirmation)
    cols = [
        NT,
        FILE,
        "valid_frames",
        "chunk_start_sample",
        "chunk_end_sample",
        "label_source",
    ]
    df = pd.read_csv(
        path,
        sep="\t",
        usecols=["read_id", *cols, "matching_spans", "platform_samples", "split"],
        dtype={"read_id": str, FILE: str},
    ).set_index("read_id")
    check(
        df.index.is_unique
        and fingerprint(df.index) == plan["order"]
        and df.split.eq("validation").all()
        and panel[cols].equals(df.loc[panel.index, cols])
        and plan["coordinates"] == "raw sample [start,end)",
        "platform coordinates do not match the validation panel",
    )
    joined = panel.join(
        df[["matching_spans", "platform_samples"]], validate="one_to_one"
    )
    groups = frames.groupby("read_id")
    check(set(groups.groups) == set(panel.index), "different frame IDs")
    for row in joined.itertuples():
        region_masks(
            row, groups.get_group(row.Index), plan["model_config"]["poly_stride"]
        )
    print(
        "P3 provisional platforms",
        int(joined.platform_samples.gt(0).sum()),
        "/",
        len(joined),
    )
    return joined, frames


def prepare(args, stages):
    """Preflight never opens a signal archive, checkpoint or training manifest."""
    paths, work, data = local_roots(args.config)
    results = work / paths.results_dir
    out = results / "v5b_block1" / args.name
    excluded = [PROJECT, data, work / "metadata", work / "inputs", work / "models"]
    if paths.pod5_root:
        excluded.append(paths.pod5_root.resolve())
    check(
        out.resolve() == out
        and out.is_relative_to(work)
        and not any(out.is_relative_to(p) for p in excluded),
        "unsafe output",
    )
    check(not out.exists() and not out.is_symlink(), f"use a new --name, {out} exists")
    old, done = parent(results, "v5b_tcn_probe", args.source)
    prior = read_json(checked(old, "plan.json", done))
    src, receipt = parent(
        results, "v5b_length_limits", prior["training_source"], prior["training_sha256"]
    )
    panel = table(checked(old, "panel.tsv", done))
    plan = prior["input_plan"]
    check(
        "p0" in done["stages"]
        and not prior["test_evaluated"]
        and fingerprint(panel.index) == prior["panel_order"]
        and len(panel) % plan["batch"] == 0
        and not out.is_relative_to(Path(plan["raw_root"]).resolve()),
        "invalid TCN source",
    )
    alignment = None
    if "p3" in stages:
        alignment = alignment_inputs(results, prior, src, receipt, panel, plan)
    frozen = training = None
    if variants(stages) or "p4" in stages:
        receipt, plan, entries, _, base, initial = archive(src)
        check(
            panel.equals(base.loc[panel.index])
            and plan["hashes"] == prior["input_plan"]["hashes"],
            "validation or training inputs changed",
        )
        check(
            not out.is_relative_to(Path(plan["raw_root"]).resolve()), "unsafe raw root"
        )
        if variants(stages):
            df = pd.read_csv(
                checked(old, "p0_reads.tsv", done), sep="\t", dtype={"read_id": str}
            )
            previous = {}
            for tag in MODELS:
                for key in ("native", "block1", "block4"):
                    rows = df[df.model.eq(tag) & df.swap.eq(key)].set_index("read_id")
                    check(
                        rows.index.equals(panel.index) and rows[NT].equals(panel[NT]),
                        "unpaired controls",
                    )
                    previous[tag, key] = rows
            size = 0
            for entry in entries:
                path = src / "cache" / entry["name"]
                check(
                    path.resolve() == path
                    and path.parent == src / "cache"
                    and path.is_file(),
                    f"missing or unsafe cache {path}",
                )
                size += path.stat().st_size
            print(
                "Frozen replay",
                len(panel),
                "reads, cache files",
                round(size / 2**30, 2),
                "GiB",
            )
            frozen = entries, previous
        if "p4" in stages:
            plan = probe_paths(plan, paths, work)
            raw = Path(plan["raw_root"])
            check(not out.is_relative_to(raw), "unsafe POD5 root")
            training = (raw, *sources(args, results, work, data, plan))
            check(initial == training[2], "training initialization changed")
            print(
                "P4 fresh from step 0, two arms x",
                args.steps,
                "steps. At most",
                len(panel) + 2 * args.steps * (plan["batch"] + 1),
                "POD5 reads.",
            )
    print("Stages", stages, "output", out)
    return out, old, src, receipt, panel, plan, alignment, frozen, training, data


def execute(args, stages, inputs):
    """Run in a fresh external directory, preserving previous outputs."""
    out, old, src, receipt, panel, plan, alignment, frozen, training, data = inputs
    physical = os.getenv("CUDA_VISIBLE_DEVICES", "")
    use_cuda = bool(frozen or training)
    if use_cuda:
        check(re.fullmatch("[0-9]+", physical), "set GPU_ID to a single physical GPU")
    out.mkdir(parents=True)
    try:
        record = dict(
            started=utc(),
            source=old,
            source_sha256=sha(old / "complete.json"),
            training_source=src,
            input_plan=plan,
            options=vars(args),
            command=sys.argv,
            stages=stages,
            panel_order=fingerprint(panel.index),
            test_evaluated=False,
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
        if use_cuda:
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

            from holypoly.training.engine import (
                require_single_cuda_device,
                set_random_seed,
            )

            device = torch.device("cuda:0")
            require_single_cuda_device(device)
            check(torch.cuda.device_count() == 1, "select one GPU")
            set_random_seed(plan["training_seed"])
            record.update(
                physical_gpu=physical,
                gpu=torch.cuda.get_device_name(0),
                torch=str(torch.__version__),
                cuda=torch.version.cuda,
            )
        write_json(out / "plan.json", record)
        panel.to_csv(out / "panel.tsv", sep="\t", mode="x")
        if alignment:
            run_alignment(*alignment, plan, out)
        if frozen:
            entries, previous = frozen
            run_swaps(src, receipt, plan, entries, panel, previous, stages, out, device)
        if training:
            run_trace(src, out, training, plan, data, panel, args.steps, device)
            (out / "p2_summary.tsv").rename(out / "p4_summary.tsv")
            (out / "p2_config.json").rename(out / "p4_config.json")
            result = pd.read_csv(out / "p4_summary.tsv", sep="\t")
            print(result[result[NT].eq(150)].round(4).to_string(index=False))
        hashes = {
            str(f.relative_to(out)): sha(f)
            for f in out.rglob("*")
            if f.is_file() and "cache" not in f.relative_to(out).parts
        }
        write_json(
            out / "complete.json",
            dict(
                status="complete",
                stages=stages,
                test_evaluated=False,
                finished=utc(),
                peak_gpu_mib=torch.cuda.max_memory_allocated() / 2**20
                if use_cuda
                else None,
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


def main():
    """Separate fast frozen contrasts, longer training and independent evaluation."""
    args = options()
    stages = QUICK if args.stage == "quick" else (args.stage,)
    inputs = prepare(args, stages)
    if args.run:
        execute(args, stages, inputs)
    else:
        print("Preflight only. No GPU, weights, manifests, signals or outputs.")


if __name__ == "__main__":
    main()

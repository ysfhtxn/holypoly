"""Gate interruption, saturation and boundary probes. Frozen models only."""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from alignment import region_masks
from archives import audit, rate_tables, rates, timing
from cohort import NT, PROJECT, check, local_roots, read_json, sha, table
from main import parent
from mechanism import utc
from mechanism_inputs import NAME
from physics import cache_size
from platforms import BACKGROUND
from probe import checked
from probes import GPU, positions, replay, treatments
from quick import FIELDS, archive
from run import write_json

from holypoly.training.v5b_sampling import fingerprint

CPU = ("p4", "p5")
GROUPS = dict(all=GPU + CPU, gpu=GPU, cpu=CPU)
HERE = Path(__file__).resolve().parent


def options():
    """Run one stage, the shared GPU sweep, the CPU tables or both."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", choices=(*GROUPS, *GPU, *CPU))
    parser.add_argument("--source", required=True, help="v5b_gate_physics quick run")
    parser.add_argument("--name", required=True)
    local = Path("configs/local.yaml")
    parser.add_argument(
        "--config",
        type=Path,
        default=local if local.is_file() else Path("configs/default.yaml"),
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="GPU stages only, first intact 150 nt batch",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    stages = GROUPS.get(args.stage, (args.stage,))
    if not (NAME.fullmatch(args.source) and NAME.fullmatch(args.name)):
        parser.error("invalid run name")
    if args.smoke and set(stages).intersection(CPU):
        parser.error("--smoke applies to gpu or individual GPU stages only")
    return args, stages


def frame_table(results, prior, rows, plan):
    """Verify linked archive digests back to the native frames."""
    for group in ("v5b_block1", "v5b_tcn_probe", "v5b_gate_dependence"):
        root, done = parent(results, group, prior["source"], prior["source_sha256"])
        prior = read_json(checked(root, "plan.json", done))
    frames = pd.read_csv(
        checked(root, "p0_frames.tsv", done), sep="\t", dtype={"read_id": str}
    )
    groups = frames.groupby("read_id")
    check(set(groups.groups) == set(rows.index), "validation frame IDs changed")
    stride = plan["model_config"]["poly_stride"]
    for row in rows.itertuples():
        region_masks(row, groups.get_group(row.Index), stride)
        if not row.p3_reason:
            positions(row, stride)
            check(
                row.head_start_sample >= 0
                and row.head_start_sample + BACKGROUND * stride
                <= row.chunk_start_sample,
                "archived reference-head window overlaps candidate",
            )
    return frames


def prepare(args, stages):
    """Verify only archived tables and metadata. Stat large inputs for GPU runs."""
    paths, work, data = local_roots(args.config)
    results = work / paths.results_dir
    out = results / "v5b_gate_context" / args.name
    roots = [PROJECT, data, work / "inputs", work / "metadata", work / "models"]
    if paths.pod5_root:
        roots.append(paths.pod5_root.resolve())
    check(
        out.resolve() == out
        and out.is_relative_to(work)
        and all(not out.is_relative_to(r) for r in roots),
        "unsafe output directory",
    )
    check(
        not out.exists() and not out.is_symlink(), f"use a fresh --name, {out} exists"
    )
    old, done = parent(results, "v5b_gate_physics", args.source)
    prior = read_json(checked(old, "plan.json", done))
    check(
        not done["smoke"]
        and not prior["test_evaluated"]
        and {"p2", "p3", "p5-frozen"} <= set(done["stages"]),
        "use a complete v5b_gate_physics quick source",
    )
    src, receipt = parent(
        results, "v5b_length_limits", prior["training_source"], prior["training_sha256"]
    )
    plan = read_json(checked(src, "plan.json", receipt))["input_plan"]
    panel = table(checked(old, "panel.tsv", done))
    rows = table(checked(old, "selection.tsv", done))
    check(
        not receipt["smoke"]
        and not plan["test_evaluated"]
        and plan == prior["input_plan"]
        and plan["coordinates"] == "raw sample [start,end)"
        and not out.is_relative_to(Path(plan["raw_root"]).resolve())
        and panel.equals(rows[FIELDS])
        and panel[NT].gt(0).all()
        and fingerprint(panel.index) == prior["panel_order"]
        and len(panel) % plan["batch"] == 0,
        "validation panel or training source differs",
    )
    for col in ("p2_reason", "p3_reason"):
        rows[col] = rows[col].fillna("")
    head = plan["model_config"]
    check(
        np.allclose(
            rows.nt_per_unit,
            head["poly_stride"] / rows.s_local.clip(*head["s_local_clamp"]),
        )
        and rows.p3_reason.eq("").any(),
        "no supported paired controls or changed s_local units",
    )
    duration = timing(results, src, receipt, rows, plan) if "p4" in stages else None
    tables = rate_tables(src, receipt, plan, panel) if "p5" in stages else None
    if tables:
        print(
            "P5 archived validation",
            len(tables["original"][0]),
            "reads per model, 3 arms",
        )
    frozen = None
    if set(stages).intersection(GPU):
        _, _, entries, refs, base, _ = archive(src)
        check(panel.equals(base.loc[panel.index]), "native validation archive changed")
        frames = frame_table(results, prior, rows, plan)
        if args.smoke:
            batch = plan["batch"]
            start = next(
                i
                for i in range(0, len(rows), batch)
                if rows[NT].iloc[i : i + batch].eq(150).all()
            )
            rows = rows.iloc[start : start + batch]
        print(
            "Frozen cache",
            cache_size(src, entries),
            "MiB, panel",
            len(rows),
            "eligible",
            int(rows.p3_reason.eq("").sum()),
            "conditions",
            len(treatments(stages)),
            "per model plus native",
        )
        frozen = entries, frames, refs
    print("Stages", stages, "output", out)
    return out, old, src, receipt, plan, rows, duration, tables, frozen


def execute(args, stages, inputs):
    """Use exclusive external outputs and a single explicit GPU only when required."""
    out, old, src, receipt, plan, rows, duration, tables, frozen = inputs
    physical = os.getenv("CUDA_VISIBLE_DEVICES", "")
    check(
        not frozen or re.fullmatch("[0-9]+", physical),
        "export GPU_ID as a single physical GPU index",
    )
    out.mkdir(parents=True)
    try:
        record = dict(
            started=utc(),
            source=old,
            source_sha256=sha(old / "complete.json"),
            training_source=src,
            training_sha256=sha(src / "complete.json"),
            input_plan=plan,
            stages=stages,
            options=vars(args),
            smoke=args.smoke,
            test_evaluated=False,
            panel_order=fingerprint(rows.index),
            command=sys.argv,
            config_sha256=sha(args.config),
            conditions=list(treatments(stages)),
            python=sys.version,
            numpy=np.__version__,
            pandas=pd.__version__,
            git=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            bonito=subprocess.check_output(
                ["git", "-C", "src/bonito", "rev-parse", "HEAD"], text=True
            ).strip(),
            code={p.name: sha(p) for p in [*HERE.glob("*.py"), HERE / "run.sh"]},
        )
        if frozen:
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
            record.update(
                physical_gpu=physical,
                gpu=torch.cuda.get_device_name(0),
                torch=str(torch.__version__),
                cuda=torch.version.cuda,
            )
        write_json(out / "plan.json", record)
        rows.to_csv(out / "panel.tsv", sep="\t", mode="x")
        if duration is not None:
            audit(duration, plan, out)
        if tables:
            rates(tables, rows, out)
        if frozen:
            entries, frames, refs = frozen
            replay(src, receipt, plan, entries, rows, frames, refs, stages, out, device)
        hashes = {p.name: sha(p) for p in out.iterdir() if p.is_file()}
        write_json(
            out / "complete.json",
            dict(
                finished=utc(),
                status="complete",
                stages=stages,
                test_evaluated=False,
                smoke=args.smoke,
                sha256=hashes,
                peak_gpu_mib=torch.cuda.max_memory_allocated() / 2**20
                if frozen
                else None,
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
    args, stages = options()
    inputs = prepare(args, stages)
    if args.run:
        execute(args, stages, inputs)
    else:
        print("Preflight only. No GPU, signals, model weights, manifests or outputs.")

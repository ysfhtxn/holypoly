"""Gate context, training cap and synthetic duration diagnostics on validation only."""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from audit import ALL, archived_inputs, check_window, intact, setup
from backgrounds import TARGETS, extension_plan
from cap_compare import align, compare
from cap_replay import FRACTIONS, SEGMENTS, replay
from cohort import NT, PROJECT, check, local_roots, read_json, sha, table
from encoder_trace import PREFIX
from main import parent
from mechanism import utc
from mechanism_inputs import NAME
from physics import cache_size
from plateau import initializer
from probe import checked
from run import write_json

from holypoly.training.v5b_sampling import fingerprint

HERE = Path(__file__).resolve().parent
GROUPS = dict(all=ALL, cpu=("p5",), gpu=ALL[:5])


def options():
    """Require explicit execution and simple source and output run names."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", choices=(*GROUPS, *ALL))
    parser.add_argument("--source", required=True)
    parser.add_argument("--name", required=True)
    local = Path("configs/local.yaml")
    parser.add_argument(
        "--config",
        type=Path,
        default=local if local.is_file() else Path("configs/default.yaml"),
    )
    parser.add_argument(
        "--bonito-model", type=Path, default=os.getenv("HOLYPOLY_BONITO_MODEL")
    )
    parser.add_argument("--seed", type=int, default=20261226)
    parser.add_argument("--smoke", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if not (
        NAME.fullmatch(args.name) and NAME.fullmatch(args.source) and args.seed >= 0
    ):
        parser.error("invalid name, source or seed")
    return args, GROUPS.get(args.stage, (args.stage,))


def upstream(results, source):
    """Follow signed-off archive receipts, including the full two-arm training run."""
    current, receipt = parent(results, "v5b_gate_plateau", source)
    old = read_json(checked(current, "plan.json", receipt))
    plan = old["input_plan"]
    check(
        not old["smoke"]
        and not receipt["smoke"]
        and not old["test_evaluated"]
        and not plan["test_evaluated"]
        and set(receipt["stages"]) == set(ALL)
        and old["prefix_samples"] == PREFIX
        and not plan["model_config"]["use_exit_bias"]
        and plan["coordinates"] == "raw sample [start,end)",
        "use a full plateau run",
    )
    prev = old
    for folder in ("v5b_boundary_audit", "v5b_speed_validation", "v5b_speed_limits"):
        root, done = parent(results, folder, prev["source"], prev["source_sha256"])
        prev = read_json(checked(root, "plan.json", done))
        check(
            not done["smoke"]
            and prev["input_plan"] == plan
            and prev["original_sha256"] == old["original_sha256"],
            "different baseline",
        )
        if folder == "v5b_speed_validation":
            speed = (root, done, prev)
    src, rc = parent(
        results, "v5b_length_limits", prev["training_source"], prev["training_sha256"]
    )
    check(
        not rc["smoke"]
        and rc["sha256"]["training/original/final.pt"] == old["original_sha256"]
        and read_json(checked(src, "plan.json", rc))["input_plan"] == plan,
        "training receipt drift",
    )
    return current, receipt, old, speed, src, rc


def panel_controls(current, receipt, old, full, stages, smoke):
    """Bind interventions to native and shifted endpoints from the same intact panel."""
    plan = old["input_plan"]
    batch = plan["batch"]

    def read(name):
        """Only open verified, small, previously generated diagnostic tables."""
        return pd.read_csv(
            checked(current, name, receipt),
            sep="\t",
            float_precision="round_trip",
            dtype={"read_id": str},
        )

    df = read("p3_reads.tsv")
    controls = {
        arm: df[df.encoder.eq(arm)].set_index("read_id")
        for arm in ("tuned", "pretrained")
    }
    ids = controls["tuned"].index
    if "p2" in stages:
        p = read("p2_reads.tsv")
        controls["layer14"] = p[p.depth.eq(14) & p.patch.eq("update")].set_index(
            "read_id"
        )
    check(
        ids.is_unique
        and fingerprint(ids) == old["panel_order"]
        and len(ids) % batch == 0
        and ids.equals(intact(full, ids, batch).index)
        and all(
            t.index.equals(ids) and t[NT].equals(full.loc[ids, NT])
            for t in controls.values()
        )
        and np.allclose(
            controls["tuned"].native_nt,
            full.loc[ids, "predicted_nt"],
            rtol=0,
            atol=0.01,
        ),
        "intervention panel changed",
    )
    panel = full.loc[ids].join(controls["tuned"][["duration_band"]])
    if smoke:
        panel = panel[panel[NT] == 150].iloc[:batch]
        check(
            len(panel) == batch
            and panel.index.equals(intact(full, panel.index, batch).index),
            "smoke requires one intact batch",
        )
    if any(k in stages for k in ("p0", "p1", "p2", "p3")):
        check_window(panel, plan, stages)
    return panel, controls


def prepare(args, stages):
    """Validate training caps and support without opening weights or signals."""
    paths, work, data = local_roots(args.config)
    results = work / paths.results_dir
    out = results / HERE.name / args.name
    current, receipt, old, speed, src, rc = upstream(results, args.source)
    plan = old["input_plan"]
    excluded = [
        data,
        PROJECT,
        work / "inputs",
        work / "models",
        work / "metadata",
        Path(plan["raw_root"]).resolve(),
    ]
    if paths.pod5_root:
        excluded.append(paths.pod5_root.resolve())
    check(
        out.resolve() == out
        and out.is_relative_to(work)
        and not any(out.is_relative_to(root) for root in excluded),
        "unsafe output",
    )
    check(not out.exists() and not out.is_symlink(), f"use a new name, {out} exists")
    paired = frozen = controls = spec = None
    files = {}
    if "p5" in stages:
        prior = table(checked(current, "p0_reads.tsv", receipt))
        paired = align(src, rc, plan, prior)
        if args.smoke:
            paired = paired.groupby([NT, "duration_band"], sort=False).head(4)
        print(
            "P5 archive pairs",
            len(paired),
            "matched training steps",
            plan["global_step"],
        )
    if set(stages).intersection(GROUPS["gpu"]):
        folder, done, calibration = speed
        observed = table(checked(folder, "p0_reads.tsv", done))
        base, _, ref, full = archived_inputs(results, calibration, observed, plan)
        check(base == src, "different source folder")
        panel, controls = panel_controls(
            current, receipt, old, full, stages, args.smoke
        )
        entries = read_json(checked(src, "signals.json", rc))["entries"]
        weights = src / "training/original/final.pt"
        check(
            weights.is_file() and weights.resolve() == weights,
            "missing or unsafe model",
        )
        if "p3" in stages:
            files = initializer(plan, work, args.bonito_model)
        if "p4" in stages:
            spec = extension_plan(panel, plan)
            check(spec.supported.any(), "no suitable donors")
            print(
                "P4 supported by target",
                spec.groupby("target_equiv_nt").supported.sum().to_dict(),
                "common",
                spec[spec.common].read_id.nunique(),
            )
        frozen = src, rc, entries, ref, panel
        print(
            "GPU panel",
            len(panel),
            "cache MiB",
            cache_size(src, entries),
            "model MiB",
            round(
                (weights.stat().st_size + sum(x.stat().st_size for x in files.values()))
                / 2**20,
                1,
            ),
        )
    print("Stages", stages, "output", out)
    return out, current, old, rc, paired, frozen, controls, files, spec


def execute(args, stages, prepared):
    """Write reproducible paired tables exclusively to a fresh external directory."""
    out, current, old, rc, paired, frozen, controls, files, spec = prepared
    plan = old["input_plan"]
    gpu = os.getenv("CUDA_VISIBLE_DEVICES", "")
    check(
        not frozen or re.fullmatch("[0-9]+", gpu), "export GPU_ID as one physical index"
    )
    out.mkdir(parents=True)
    try:
        record = dict(
            started=utc(),
            source=current,
            source_sha256=sha(current / "complete.json"),
            input_plan=plan,
            options=vars(args),
            command=sys.argv,
            config_sha256=sha(args.config),
            stages=stages,
            smoke=args.smoke,
            test_evaluated=False,
            initializer=files,
            original_sha256=old["original_sha256"],
            holdout_sha256=rc["sha256"].get("training/holdout100/final.pt"),
            prefix_samples=PREFIX,
            segments=SEGMENTS,
            tuned_fractions=FRACTIONS,
            targets_equiv_nt=TARGETS,
            seed=args.seed,
            panel_order=fingerprint(frozen[-1].index) if frozen else None,
            paired_order=fingerprint(paired.index) if paired is not None else None,
            python=sys.version,
            pandas=pd.__version__,
            numpy=np.__version__,
            git=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            bonito=subprocess.check_output(
                ["git", "-C", "src/bonito", "rev-parse", "HEAD"], text=True
            ).strip(),
            code={p.name: sha(p) for p in [*HERE.glob("*.py"), HERE / "run.sh"]},
        )
        device = setup(out, plan, record, gpu) if frozen else None
        write_json(out / "plan.json", record)
        if paired is not None:
            compare(paired, out)
        peak = None
        if frozen:
            import torch

            replay(frozen, controls, files, spec, plan, stages, args.seed, out, device)
            peak = torch.cuda.max_memory_allocated() / 2**20
        hashes = {p.name: sha(p) for p in out.iterdir() if p.is_file()}
        check(
            all(stage + "_summary.tsv" in hashes for stage in stages),
            "incomplete stage",
        )
        write_json(
            out / "complete.json",
            dict(
                status="complete",
                finished=utc(),
                stages=stages,
                smoke=args.smoke,
                test_evaluated=False,
                sha256=hashes,
                peak_gpu_mib=peak,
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
    prepared = prepare(args, stages)
    if args.run:
        execute(args, stages, prepared)
    else:
        print("Preflight only. No signals, weights, GPU, manifests or output.")

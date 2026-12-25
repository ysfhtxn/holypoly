"""Short TCN block probes on an archived V5-B Gate panel."""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from cohort import FILE, NT, PROJECT, check, local_roots, read_json, sha, table
from contrasts import sources
from followup import probe_paths
from layers import LAYERS, SWAPS, frozen
from mechanism import utc
from mechanism_inputs import NAME
from paired import MODELS
from quick import archive
from run import write_json
from trajectory import STEPS, run_trace

from holypoly.training.v5b_sampling import fingerprint

HERE = Path(__file__).resolve().parent


def options():
    """Only --run starts GPU work. The training prefix is opt-in."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--source", help="completed v5b_gate_dependence run")
    parser.add_argument("--name", required=True)
    parser.add_argument(
        "--steps",
        choices=STEPS,
        default=0,
        type=int,
        help="P2 steps per model. 0 for frozen replay only",
    )
    local = Path("configs/local.yaml")
    parser.add_argument(
        "--config",
        type=Path,
        default=local if local.is_file() else Path("configs/default.yaml"),
    )
    parser.add_argument(
        "--dataset-dir", type=Path, default=Path("metadata/polyA2p5per-v5-a-70000")
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument(
        "--verify", action="store_true", help="P5 only, read saved small outputs"
    )
    args = parser.parse_args()
    check(
        NAME.fullmatch(args.name)
        and (args.verify or args.source and NAME.fullmatch(args.source)),
        "provide --source and a safe --name",
    )
    return args


def checked(root, key, receipt):
    """Verify one local small result file against its parent receipt."""
    path = root / key
    check(
        path.is_relative_to(root)
        and path.resolve() == path
        and path.is_file()
        and sha(path) == receipt["sha256"][key],
        f"changed result {key}",
    )
    return path


def prepare(args, paths, results, work, data, out):
    """Re-use the previous unmodified validation batches and local training inputs."""
    old = results / "v5b_gate_dependence" / args.source
    check(
        old.resolve() == old
        and (old / "complete.json").resolve() == old / "complete.json",
        "unsafe Gate archive",
    )
    parent = read_json(old / "complete.json")
    check(
        parent["status"] == "complete"
        and not parent["test_evaluated"]
        and "p1" in parent["stages"],
        "require a completed Gate dependence result",
    )
    prior = read_json(checked(old, "plan.json", parent))
    name = Path(prior["source"]).name
    check(NAME.fullmatch(name), "unsafe length-limits archive")
    src = results / "v5b_length_limits" / name
    check(
        src.resolve() == src
        and (src / "complete.json").resolve() == src / "complete.json"
        and sha(src / "complete.json") == prior["source_sha256"],
        "changed training source",
    )
    receipt, plan, entries, refs, base, initial = archive(src)
    check(not out.is_relative_to(Path(plan["raw_root"]).resolve()), "unsafe output")
    panel = table(checked(old, "panel.tsv", parent))
    cross = table(checked(old, "p1_reads.tsv", parent))
    check(
        panel.index.equals(cross.index)
        and panel.equals(base.loc[panel.index])
        and fingerprint(panel.index) == prior["panel_order"]
        and not prior["test_evaluated"],
        "Gate panel drift",
    )
    batch = plan["batch"]
    idx = base.index.get_indexer(panel.index).reshape(-1, batch)
    lengths = panel[NT].to_numpy().reshape(-1, batch)
    check(
        (idx[:, 0] % batch == 0).all()
        and (np.diff(idx, axis=1) == 1).all()
        and (np.diff(lengths, axis=1) == 0).all()
        and set(panel[NT]) == {60, 80, 100, 150},
        "whole native batches required",
    )
    caches = set()
    size = 0
    for entry in entries:
        path = src / "cache" / entry["name"]
        check(
            path.resolve() == path and path.parent == src / "cache" and path.is_file(),
            f"missing or unsafe signal cache {path}",
        )
        caches.add(Path(entry["path"]).name)
        size += path.stat().st_size
    check(set(panel[FILE]) <= caches, "incomplete signal cache")
    print("Frozen P0/P1/P3", len(panel), "reads, cache", round(size / 2**30, 2), "GiB")
    inputs = None
    if args.steps:
        plan = probe_paths(plan, paths, work)
        raw = Path(plan["raw_root"])
        check(not out.is_relative_to(raw), "unsafe POD5 root")
        inputs = (raw, *sources(args, results, work, data, plan))
        check(initial == inputs[2], "initial parameters do not match")
        print(
            "P2 two training prefixes",
            args.steps,
            "steps each. Observations",
            [s for s in STEPS if s <= args.steps],
            "POD5 reads at most",
            len(panel) + 2 * args.steps * (batch + 1),
        )
    else:
        print("P2 skipped. No training.")
    print("P4 pending independent >150 nt data. P5 included. Output", out)
    return old, src, receipt, plan, entries, refs, panel, cross, inputs


def report(out, steps):
    """P5 checks coverage, additive logit readouts and paired initial conditions."""
    panel = table(out / "panel.tsv")
    counts = panel.groupby(NT).size()
    tables = {}
    for key, cols in (
        ("p0", {"swap": SWAPS}),
        ("p1", {"layer": LAYERS, "third": (-1, 0, 1, 2)}),
        ("p3", {"layer": LAYERS}),
    ):
        values = pd.read_csv(out / f"{key}_summary.tsv", sep="\t")
        index = ["model", NT, *cols]
        expected = pd.MultiIndex.from_product([MODELS, counts.index, *cols.values()])
        check(
            not values.duplicated(index).any()
            and len(values) == len(expected)
            and expected.isin(pd.MultiIndex.from_frame(values[index])).all()
            and values.n.eq(values[NT].map(counts)).all(),
            f"{key} incomplete",
        )
        tables[key] = values
    swaps = tables["p0"]
    layers = tables["p1"]
    grad = tables["p3"]
    native = swaps[swaps.swap == "native"].set_index(["model", NT])
    final = layers[(layers.third == -1) & (layers.layer == LAYERS[-1])].set_index(
        ["model", NT]
    )
    check(
        np.allclose(native.gate, final.gate.reindex(native.index), atol=1e-5)
        and np.allclose(native.gate_delta, 0, atol=1e-5)
        and np.allclose(native.delta_nt, 0, atol=0.01),
        "native readout drift",
    )
    increments = layers.groupby(["model", NT, "third"]).logit_increment.sum()
    end = layers[layers.layer == LAYERS[-1]].set_index(["model", NT, "third"])
    check(
        np.allclose(
            increments, end.logit.reindex(increments.index), atol=0.001, rtol=1e-4
        ),
        "logit increments disagree",
    )
    check(
        grad.cosine.dropna().abs().le(1.000001).all()
        and grad.both_nonzero.eq(0).equals(grad.cosine.isna()),
        "invalid gradient summary",
    )
    lines = [
        "P5 paired checks passed. Weak construct labels. P4 pending.",
        "150 nt: swaps into holdout100 (donor original)",
        swaps[(swaps.model == MODELS[1]) & (swaps[NT] == 150)]
        .round(5)
        .to_string(index=False),
        "150 nt: middle third readouts",
        layers[(layers[NT] == 150) & (layers.third == 1)]
        .round(4)
        .to_string(index=False),
        "150 nt: Huber gradients at shared hidden states",
        grad[grad[NT] == 150].round(6).to_string(index=False),
    ]
    if steps:
        early = pd.read_csv(out / "p2_summary.tsv", sep="\t")
        index = ["model", NT, "step"]
        expected = pd.MultiIndex.from_product(
            [MODELS, counts.index, [s for s in STEPS if s <= steps]]
        )
        check(
            len(early) == len(expected)
            and not early.duplicated(index).any()
            and expected.isin(pd.MultiIndex.from_frame(early[index])).all()
            and early.n.eq(early[NT].map(counts)).all(),
            "incomplete P2",
        )
        init = early[early.step == 0].groupby(NT)[
            ["gate", "mean_prediction_nt", "alpha"]
        ]
        check(
            np.allclose(init.min(), init.max(), atol=1e-5), "P2 initial outputs differ"
        )
        lines.extend(
            [
                "150 nt: early observations only",
                early[early[NT] == 150]
                .sort_values(["step", "model"])
                .round(5)
                .to_string(index=False),
            ]
        )
    else:
        lines.append("P2 not requested")
    return "\n".join(lines) + "\n"


def execute(args, prepared, data, out):
    """Publish new results under work_root, excluding caches from the report."""
    old, src, receipt, plan, entries, refs, panel, cross, inputs = prepared
    physical = os.getenv("CUDA_VISIBLE_DEVICES", "")
    check(re.fullmatch("[0-9]+", physical), "set GPU_ID to one physical GPU")
    started = utc()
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
        stages = ["p0", "p1", "p3"] + (["p2"] if inputs else []) + ["p5"]
        record = dict(
            started=started,
            options=vars(args),
            command=sys.argv,
            source=old,
            source_sha256=sha(old / "complete.json"),
            training_source=src,
            training_sha256=sha(src / "complete.json"),
            input_plan=plan,
            stages=stages,
            pending=["p4"],
            test_evaluated=False,
            panel_order=fingerprint(panel.index),
            physical_gpu=physical,
            gpu=torch.cuda.get_device_name(0),
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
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
        write_json(out / "plan.json", record)
        panel.to_csv(out / "panel.tsv", sep="\t", mode="x")
        frozen(src, receipt, plan, panel, refs, cross, entries, out, device)
        if inputs:
            run_trace(src, out, inputs, plan, data, panel, args.steps, device)
        summary = report(out, args.steps)
        (out / "p5_summary.txt").write_text(summary)
        outputs = {
            str(p.relative_to(out)): sha(p)
            for p in out.rglob("*")
            if p.is_file() and "cache" not in p.relative_to(out).parts
        }
        write_json(
            out / "complete.json",
            dict(
                status="complete",
                finished=utc(),
                sha256=outputs,
                peak_gpu_mib=torch.cuda.max_memory_allocated() / 2**20,
                stages=stages,
                test_evaluated=False,
                pending=["p4"],
            ),
        )
        print(summary, "Completed", out)
    except BaseException as error:
        write_json(
            out / "failure.json",
            dict(status="failure", finished=utc(), reason=str(error)),
        )
        raise


def main():
    """Provide a read-only preflight and a separate CPU-only result check."""
    args = options()
    paths, work, data = local_roots(args.config)
    results = work / paths.results_dir
    out = results / "v5b_tcn_probe" / args.name
    excluded = [PROJECT, data, work / "metadata", work / "inputs", work / "models"]
    if paths.pod5_root:
        excluded.append(paths.pod5_root.resolve())
    check(
        out.resolve() == out
        and out.is_relative_to(work)
        and not any(out.is_relative_to(p) for p in excluded),
        "unsafe results path",
    )
    if args.verify:
        receipt = read_json(out / "complete.json")
        check(
            receipt["status"] == "complete" and not receipt["test_evaluated"],
            "incomplete probe",
        )
        for key in receipt["sha256"]:
            checked(out, key, receipt)
        print(report(out, read_json(out / "plan.json")["options"]["steps"]))
        return
    check(
        not out.exists() and not out.is_symlink(), f"choose a new --name, {out} exists"
    )
    prepared = prepare(args, paths, results, work, data, out)
    if args.run:
        execute(args, prepared, data, out)
    else:
        print("Preflight only. No GPU, weights, manifests, signals or writes.")


if __name__ == "__main__":
    main()

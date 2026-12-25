"""CPU archive analyses and short single-GPU frozen boundary diagnostics."""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from cohort import FILE, LABEL, NT, PROJECT, check, local_roots, read_json, sha, table
from consensus import consistency, ensemble, validate_panel
from counterfactual import META
from encoder_trace import BLOCK, OFFSETS, PREFIX, replay, variants
from main import parent
from matched import match, signals
from mechanism import utc
from mechanism_inputs import NAME
from physics import cache_size
from probe import checked
from quick import FIELDS
from run import write_json
from speed_grid import predict

from holypoly.training.v5b_sampling import fingerprint

HERE = Path(__file__).resolve().parent
ALL = tuple(f"p{i}" for i in range(6))
GPU = ("p1", "p2", "p3")
GROUPS = dict(all=ALL, cpu=("p0", "p4", "p5"), gpu=GPU)


def options():
    """Preflight by default, using a linked full speed validation source."""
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
    parser.add_argument("--match-ms", type=float, default=20.0)
    parser.add_argument("--match-speed", type=float, default=1.0)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="eight matched pairs and one intact 150 nt batch",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not (
        NAME.fullmatch(args.name)
        and NAME.fullmatch(args.source)
        and 0 < args.match_ms < np.inf
        and 0 < args.match_speed < np.inf
    ):
        parser.error("invalid output name, source or matching tolerance")
    return args, GROUPS.get(args.stage, (args.stage,))


def archived_inputs(results, prior, observed, plan):
    """Align current and move metadata only. All model values come from original."""
    speed, sr = parent(
        results, "v5b_speed_limits", prior["source"], prior["source_sha256"]
    )
    old = read_json(checked(speed, "plan.json", sr))
    src, receipt = parent(
        results, "v5b_length_limits", old["training_source"], old["training_sha256"]
    )
    prev = read_json(checked(src, "plan.json", receipt))
    check(
        not sr["smoke"]
        and not receipt["smoke"]
        and prev["input_plan"] == old["input_plan"] == plan
        and receipt["sha256"]["training/original/final.pt"]
        == prior["original_sha256"]
        == old["original_sha256"],
        "incompatible frozen checkpoint or plan",
    )
    ref = table(checked(src, "training/original/reads.tsv", receipt))
    for key in ("v5b_length_followup", "v5b_length_mechanism"):
        root, done = parent(results, key, prev["source"], prev["source_sha256"])
        prev = read_json(checked(root, "plan.json", done))
    keep = [
        "matching_spans",
        "platform_samples",
        "move_anomaly_spans",
        "move_anomaly",
        "move_anomaly_fraction",
        "signal_mad_pa",
        "platform_coverage",
        "platform_stability",
        "head_gap_ms",
        "tail_gap_ms",
        "internal_interruption",
        "uncertain_boundary",
        "right_edge_unknown",
    ]
    qc = pd.read_csv(
        checked(root, "08_summary/read_decomposition.tsv", done),
        sep="\t",
        usecols=["read_id", "split", *FIELDS, *keep],
        dtype={"read_id": str, FILE: str},
        float_precision="round_trip",
    ).set_index("read_id")
    check(
        qc.split.eq("validation").all()
        and qc[FIELDS].equals(ref[FIELDS])
        and ref[META].equals(observed[META])
        and ref.model.eq("original").all()
        and np.allclose(ref.s_local, observed.s_local)
        and np.allclose(ref.predicted_nt, observed.prediction_nt, rtol=0, atol=0.01),
        "validation IDs, timing evidence or original predictions changed",
    )
    data = ref.join(qc[keep]).join(
        observed[["duration_ms", "speed_log_sd", "prediction_nt", "nt_max"]]
    )
    head = plan["model_config"]
    data["nt_per_unit"] = head["poly_stride"] / data.s_local.clip(
        *head["s_local_clamp"]
    )
    data["gate_mean"] = data.gate_sum / data.valid_frames
    denom = data.nt_per_unit * data.gate_sum
    data["effective_rate"] = data.prediction_nt / denom.where(denom > 0)
    data["ae_gain_max_nt"] = (data.prediction_nt - data[NT]).abs() - (
        data.nt_max - data[NT]
    ).abs()
    check(
        np.allclose(
            data.duration_ms,
            (data.chunk_end_sample - data.chunk_start_sample)
            * 1000
            / plan["settings"]["calibration"]["sample_rate_hz"],
        ),
        "candidate time changed",
    )
    return src, receipt, ref, data


def intact(data, ids, step):
    """Preserve batch size, original order, and the last partial native batch."""
    positions = data.index.get_indexer(ids)
    check((positions >= 0).all(), "unknown validation read")
    return data.iloc[np.isin(np.arange(len(data)) // step, positions // step)]


def check_window(rows, plan, stages):
    """Reject unsupported offsets and short history before loading any signals."""
    stride = plan["model_config"]["poly_stride"]
    width = plan["settings"]["chunk_size_samples"]
    lengths = rows.chunk_end_sample - rows.chunk_start_sample
    check(
        width % (2 * stride) == 0
        and all(k % (2 * stride) == 0 for k in OFFSETS)
        and rows.chunk_start_sample.ge(PREFIX).all()
        and (lengths + PREFIX).le(width).all()
        and ("p2" not in stages or lengths.ge(PREFIX + 2 * stride).all()),
        "panel window cannot support phase-aligned offsets",
    )


def prepare(args, stages):
    """Check external sources and estimate replay without opening signals or weights."""
    paths, work, data = local_roots(args.config)
    results = work / paths.results_dir
    out = results / HERE.name / args.name
    excluded = [PROJECT, data, work / "inputs", work / "metadata", work / "models"]
    if paths.pod5_root:
        excluded.append(paths.pod5_root.resolve())
    check(
        out.resolve() == out
        and out.is_relative_to(work)
        and not any(out.is_relative_to(p) for p in excluded),
        "unsafe output path",
    )
    check(not out.exists() and not out.is_symlink(), f"use a new name, {out} exists")
    source, done = parent(results, "v5b_speed_validation", args.source)
    prior = read_json(checked(source, "plan.json", done))
    plan = prior["input_plan"]
    check(
        not done["smoke"]
        and not prior["smoke"]
        and not prior["test_evaluated"]
        and not plan["test_evaluated"]
        and set(done["stages"]) == set(ALL)
        and plan["coordinates"] == "raw sample [start,end)"
        and not plan["model_config"]["use_exit_bias"]
        and not out.is_relative_to(Path(plan["raw_root"]).resolve()),
        "use a complete non-smoke speed validation all run",
    )
    observed = table(checked(source, "p0_reads.tsv", done))
    check(
        fingerprint(observed.index) == prior["order"] == plan["order"]
        and observed.label_source.eq(LABEL).all()
        and np.allclose(observed.nt_local, observed.prediction_nt, rtol=0, atol=1e-6)
        and np.allclose(
            observed.nt_max,
            predict(observed, plan, prior["fixed"], ("max",))["max"],
            rtol=0,
            atol=1e-6,
        ),
        "original Max baseline changed",
    )
    raw = pd.read_csv(
        checked(source, "p5_reads.tsv", done),
        sep="\t",
        dtype={"read_id": str},
        float_precision="round_trip",
    )
    obs = validate_panel(raw, observed, plan, prior["fixed"])
    ids = pd.Index(obs.read_id.unique(), name="read_id")
    step = plan["batch"]
    check(
        fingerprint(ids) == prior["panel_order"]
        and ids.equals(intact(observed, ids, step).index),
        "not the original intact panel",
    )
    panel = observed.loc[ids]
    if args.smoke:
        panel = panel[panel[NT] == 150].iloc[:step]
        obs = obs[obs.read_id.isin(panel.index)]
    group = None
    frozen = None
    if set(stages).intersection(("p0", *GPU)):
        src, receipt, ref, full = archived_inputs(results, prior, observed, plan)
        if {"p0", "p1"}.intersection(stages):
            group = match(full, prior["fixed"][0], args.match_ms, args.match_speed)
            if args.smoke:
                group = group[group.pair.le(8).fillna(False)]
            print("P0/P1 candidates", len(group), "pairs", group.pair.nunique())
        if set(stages).intersection(GPU):
            need = panel.index if {"p2", "p3"}.intersection(stages) else pd.Index([])
            if len(need):
                check_window(full.loc[need], plan, stages)
            if "p1" in stages:
                need = need.union(group.index)
            rows = intact(full, need, step)
            check(
                panel.index.equals(intact(full, panel.index, step).index),
                "mixed replay batch",
            )
            entries = read_json(checked(src, "signals.json", receipt))["entries"]
            checkpoint = src / "training/original/final.pt"
            check(
                checkpoint.resolve() == checkpoint
                and checkpoint.is_file()
                and checkpoint.stat().st_size > 0,
                "missing original checkpoint",
            )
            size = cache_size(src, entries)
            print(
                "Frozen original",
                round(checkpoint.stat().st_size / 2**20, 1),
                "MiB, cache",
                size,
                "MiB",
            )
            print(
                "GPU native reads",
                len(rows),
                "additional panel conditions",
                len(variants(stages)),
            )
            frozen = src, receipt, entries, ref, rows
    print("Stages", stages, "panel", len(panel), "output", out)
    return out, source, prior, obs, panel, group, frozen


def setup(out, plan, record, gpu):
    """Isolate caches and use one explicitly mapped device."""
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

    from holypoly.training.engine import require_single_cuda_device, set_random_seed

    device = torch.device("cuda:0")
    require_single_cuda_device(device)
    check(torch.cuda.device_count() == 1, "select one GPU")
    set_random_seed(plan["training_seed"])
    record.update(
        physical_gpu=gpu,
        gpu=torch.cuda.get_device_name(0),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
    )
    return device


def execute(args, stages, inputs):
    """Publish only in a new external directory, recording configuration and hashes."""
    out, source, prior, obs, panel, group, frozen = inputs
    plan = prior["input_plan"]
    gpu = os.getenv("CUDA_VISIBLE_DEVICES", "")
    check(
        not frozen or re.fullmatch("[0-9]+", gpu),
        "export GPU_ID as a single physical GPU index",
    )
    out.mkdir(parents=True)
    try:
        record = dict(
            started=utc(),
            source=source,
            source_sha256=sha(source / "complete.json"),
            input_plan=plan,
            original_sha256=prior["original_sha256"],
            fixed=prior["fixed"],
            stages=stages,
            options=vars(args),
            smoke=args.smoke,
            test_evaluated=False,
            panel_order=fingerprint(panel.index),
            comparison_order=fingerprint(group.index) if group is not None else None,
            replay_order=fingerprint(frozen[-1].index) if frozen else None,
            offsets_samples=OFFSETS,
            prefix_samples=PREFIX,
            block_samples=BLOCK,
            command=sys.argv,
            config_sha256=sha(args.config),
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
        device = setup(out, plan, record, gpu) if frozen else None
        write_json(out / "plan.json", record)
        if "p0" in stages:
            signals(group, out)
        if "p4" in stages:
            consistency(obs, panel, out)
        if "p5" in stages:
            ensemble(obs, panel, out)
        peak = None
        if frozen:
            import torch

            replay(frozen, group, panel, plan, stages, out, device)
            peak = torch.cuda.max_memory_allocated() / 2**20
        hashes = {p.name: sha(p) for p in out.iterdir() if p.is_file()}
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
    inputs = prepare(args, stages)
    if args.run:
        execute(args, stages, inputs)
    else:
        print("Preflight only. No signals, GPU, weights, manifests or output.")

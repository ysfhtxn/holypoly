"""Frozen original model. Compare artificial and natural Gate responses."""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from cohort import FILE, NT, PROJECT, check, local_roots, read_json, sha, table
from context import frame_table
from main import parent
from mechanism import utc
from mechanism_inputs import NAME
from natural import natural_tables
from paired import cached_chunks, restore
from perturb import (
    EXTENSIONS,
    GAPS,
    SHIFTS_MS,
    WIDTHS,
    native_forward,
    panel_tests,
    summaries,
)
from physics import cache_size
from platforms import BACKGROUND
from probe import checked
from quick import FIELDS, archive
from review import review_batch, review_tables
from run import write_json

from holypoly.training.v5b_sampling import fingerprint

HERE = Path(__file__).resolve().parent
PANEL = ("p0", "p2", "p3", "p5")
FULL = ("p1", "p4")
ALL = tuple(f"p{i}" for i in range(6))
GROUPS = dict(all=ALL, panel=PANEL, validation=FULL)


def options():
    """Default to a read-only archive check."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", choices=(*GROUPS, *ALL))
    parser.add_argument(
        "--source", required=True, help="completed v5b_gate_context name"
    )
    parser.add_argument("--name", required=True)
    local = Path("configs/local.yaml")
    parser.add_argument(
        "--config",
        type=Path,
        default=local if local.is_file() else Path("configs/default.yaml"),
    )
    parser.add_argument("--smoke", action="store_true", help="one intact 150 nt batch")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not (NAME.fullmatch(args.source) and NAME.fullmatch(args.name)):
        parser.error("invalid run name")
    return args, GROUPS.get(args.stage, (args.stage,))


def evidence(results, src, receipt, base, plan):
    """Link signal and move evidence only. Do not import old model predictions."""
    prev = read_json(checked(src, "plan.json", receipt))
    for group in ("v5b_length_followup", "v5b_length_mechanism"):
        root, done = parent(results, group, prev["source"], prev["source_sha256"])
        prev = read_json(checked(root, "plan.json", done))
    keep = [
        "matching_spans",
        "platform_samples",
        "move_anomaly_spans",
        "internal_interruption",
        "uncertain_boundary",
        "right_edge_unknown",
        "move_anomaly",
        "multiple_platforms",
    ]
    meta = pd.read_csv(
        checked(root, "08_summary/read_decomposition.tsv", done),
        sep="\t",
        usecols=["read_id", "split", *FIELDS, *keep],
        dtype={FILE: str, "read_id": str},
        float_precision="round_trip",
    ).set_index("read_id")
    check(
        meta["split"].eq("validation").all()
        and base.equals(meta[FIELDS])
        and prev["primary_ms"] == plan["primary_ms"]
        and prev["settings"] == plan["settings"],
        "different signal evidence or validation order",
    )
    cols = [
        "read_id",
        "kind",
        "start_sample",
        "end_sample",
        "flank_ms",
        "meets_min_duration",
    ]
    events = pd.read_csv(
        checked(root, "05_interruption/events.tsv", done),
        sep="\t",
        usecols=cols,
        dtype={"read_id": str},
    )
    events = events[
        events.kind.isin(["unstable", "platform_gap"])
        & events.flank_ms.eq(plan["primary_ms"])
    ]
    check(
        events.read_id.isin(base.index).all()
        and not events.duplicated(cols[:4]).any()
        and events.meets_min_duration.dtype == bool,
        "invalid signal events",
    )
    return meta[keep], events


def prepare(args, stages):
    """Verify linked validation-only sources. No weights, GPU or signal reads."""
    paths, work, data = local_roots(args.config)
    results = work / paths.results_dir
    out = results / HERE.name / args.name
    roots = [PROJECT, data, work / "inputs", work / "metadata", work / "models"]
    if paths.pod5_root:
        roots.append(paths.pod5_root.resolve())
    check(
        out.resolve() == out
        and out.is_relative_to(work)
        and all(not out.is_relative_to(r) for r in roots),
        "unsafe output",
    )
    check(not out.exists() and not out.is_symlink(), f"use a new name, {out} exists")
    old, done = parent(results, "v5b_gate_context", args.source)
    prev = read_json(checked(old, "plan.json", done))
    check(
        not done["smoke"]
        and not prev["test_evaluated"]
        and set(ALL) <= set(done["stages"]),
        "use a completed context all run",
    )
    physics, receipt = parent(
        results, "v5b_gate_physics", prev["source"], prev["source_sha256"]
    )
    prior = read_json(checked(physics, "plan.json", receipt))
    src, _ = parent(
        results, "v5b_length_limits", prev["training_source"], prev["training_sha256"]
    )
    receipt, plan, entries, refs, base, _ = archive(src)
    panel = table(checked(old, "panel.tsv", done))
    stride = plan["model_config"]["poly_stride"]
    check(
        prior["training_sha256"] == prev["training_sha256"]
        and plan == prev["input_plan"] == prior["input_plan"]
        and not out.is_relative_to(Path(plan["raw_root"]).resolve())
        and plan["coordinates"] == "raw sample [start,end)"
        and plan["settings"]["chunk_size_samples"] == WIDTHS[0]
        and plan["settings"]["calibration"]["sample_rate_hz"] == 5000
        and fingerprint(panel.index) == prev["panel_order"] == prior["panel_order"]
        and len(panel) % plan["batch"] == 0
        and base.loc[panel.index].equals(panel[FIELDS])
        and np.allclose(
            panel.nt_per_unit,
            stride / panel.s_local.clip(*plan["model_config"]["s_local_clamp"]),
        ),
        "panel, coordinates, or model config differs",
    )
    panel["p3_reason"] = panel.p3_reason.fillna("")
    frames = frame_table(results, prior, panel, plan)
    meta, events = evidence(results, src, receipt, base, plan)
    check(
        panel[["matching_spans", "platform_samples"]].equals(
            meta.loc[panel.index, ["matching_spans", "platform_samples"]]
        ),
        "platform drift",
    )
    step = plan["batch"]
    ix = base.index.get_indexer(panel.index).reshape(-1, step)
    check(
        (ix[:, 0] % step == 0).all() and (np.diff(ix) == 1).all(),
        "panel not composed of native batches",
    )
    if args.smoke:
        start = next(
            i
            for i in range(0, len(panel), step)
            if panel[NT].iloc[i : i + step].eq(150).all()
        )
        panel = panel.iloc[start : start + step]
    ids = (
        base.index if set(FULL).intersection(stages) and not args.smoke else panel.index
    )
    rows = (
        base.loc[ids]
        .join(meta)
        .assign(
            nt_per_unit=stride
            / base.s_local.clip(*plan["model_config"]["s_local_clamp"])
        )
    )
    events = events[events.read_id.isin(ids)]
    print(
        "Stages",
        stages,
        "native",
        len(rows),
        "panel",
        len(panel),
        "signal events ≥ cutoff",
        int(events.meets_min_duration.sum()),
    )
    print(
        "Frozen original. Signal caches", cache_size(src, entries), "MiB. Output", out
    )
    return (
        out,
        old,
        src,
        receipt,
        plan,
        entries,
        refs["original"],
        rows,
        panel,
        frames,
        events,
    )


def gather(src, entries, rows, panel, plan, stages):
    """Read cache once. Store the pre-candidate history only for selected panel IDs."""
    width = plan["settings"]["chunk_size_samples"]
    stride = plan["model_config"]["poly_stride"]
    extra = (
        max(WIDTHS) - WIDTHS[0] if "p5" in stages else (400 if "p2" in stages else 0)
    )
    extended = rows.copy()
    extended.loc[panel.index, "chunk_start_sample"] = (
        panel.chunk_start_sample - extra
    ).clip(lower=0)
    if "p0" in stages:
        ids = panel.index[panel.p3_reason.eq("")]
        extended.loc[ids, "chunk_start_sample"] = np.minimum(
            extended.loc[ids, "chunk_start_sample"], panel.loc[ids, "head_start_sample"]
        )
    sizes = rows.chunk_end_sample - extended.chunk_start_sample
    raw = cached_chunks(src, entries, extended, int(sizes.max()))
    signals = np.zeros((len(rows), width), dtype=np.float32)
    history = np.zeros((len(panel), extra), dtype=np.float32)
    heads = np.zeros((len(panel), BACKGROUND * stride), dtype=np.float32)
    for k, row in enumerate(rows.itertuples()):
        n = row.chunk_end_sample - row.chunk_start_sample
        offset = int(sizes.iloc[k]) - n
        check(0 < n <= width and offset >= 0, "candidate size mismatch")
        signals[k, :n] = raw[k, offset : offset + n]
        if row.Index in panel.index:
            j = panel.index.get_loc(row.Index)
            m = min(extra, offset)
            history[j, extra - m :] = raw[k, offset - m : offset]
            if "p0" in stages and not panel.p3_reason.iloc[j]:
                a = (
                    int(panel.head_start_sample.iloc[j])
                    - row.chunk_start_sample
                    + offset
                )
                check(a >= 0 and a + heads.shape[1] <= offset, "invalid background")
                heads[j] = raw[k, a : a + heads.shape[1]]
    return signals, history, heads


def replay(inputs, stages, device):
    """Replay the original intact batches once, including the final partial batch."""
    import torch

    out, _, src, receipt, plan, entries, ref, rows, panel, frames, events = inputs
    signals, history, heads = gather(src, entries, rows, panel, plan, stages)
    model = restore(src, "original", receipt, plan, device)
    grouped = frames.groupby("read_id", sort=False)
    long = panel[panel[NT].eq(150) & panel.platform_samples.gt(0)]
    deviation = (
        long.platform_samples * long.nt_per_unit / plan["model_config"]["poly_stride"]
        - long[NT]
    )
    chosen = deviation.nlargest(10).index if "p3" in stages else []
    native, probes, reviews = {}, [], []
    step = plan["batch"]
    with torch.no_grad():
        for start in range(0, len(rows), step):
            sl = slice(start, start + step)
            batch = rows.iloc[sl]
            x = signals[sl]
            output, base, speed = native_forward(model, batch, x, ref, device)
            native.update(zip(batch.index, base, strict=True))
            if batch.index[0] in panel.index:
                idx = panel.index.get_indexer(batch.index)
                check((idx >= 0).all(), "unexpected mixed batch")
                for uid, (gate, rate) in zip(batch.index, base, strict=True):
                    old = grouped.get_group(uid)
                    check(
                        np.allclose(gate, old.gate_0, atol=0.001, rtol=0)
                        and np.allclose(rate, old.rate_0, atol=0.001, rtol=0),
                        "original panel Gate/Rate drift",
                    )
                probes.extend(
                    panel_tests(
                        model,
                        panel.iloc[idx],
                        x,
                        history[idx],
                        heads[idx],
                        plan,
                        stages,
                        output,
                        base,
                        speed,
                    )
                )
                if "p3" in stages:
                    reviews.extend(
                        review_batch(model, batch, x, output, base, chosen, plan)
                    )
            if start % (step * 25) == 0 or start + step >= len(rows):
                print(utc(), "Native", min(start + step, len(rows)), "/", len(rows))
    check(list(native) == list(rows.index), "missing native predictions")
    summaries(probes, stages, out)
    if "p3" in stages:
        check(len(reviews) == len(chosen) > 0, "missing P3 review")
        review_tables(reviews, out)
    if set(FULL).intersection(stages):
        natural_tables(rows, events, native, ref.loc[rows.index], plan, stages, out)


def execute(args, stages, inputs):
    """Create a fresh external result and record linked hashes and execution details."""
    out, old, src, receipt, plan, *_ = inputs
    gpu = os.getenv("CUDA_VISIBLE_DEVICES", "")
    check(re.fullmatch("[0-9]+", gpu), "export GPU_ID as one physical index")
    out.mkdir(parents=True)
    try:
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
        record = dict(
            started=utc(),
            source=old,
            source_sha256=sha(old / "complete.json"),
            training_source=src,
            training_sha256=sha(src / "complete.json"),
            original_sha256=receipt["sha256"]["training/original/final.pt"],
            input_plan=plan,
            stages=stages,
            options=vars(args),
            smoke=args.smoke,
            test_evaluated=False,
            order=fingerprint(inputs[7].index),
            panel_order=fingerprint(inputs[8].index),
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
            physical_gpu=gpu,
            gpu=torch.cuda.get_device_name(0),
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            extensions_frames=EXTENSIONS,
            gaps_frames=GAPS,
            shift_ms=SHIFTS_MS,
            widths_samples=WIDTHS,
        )
        write_json(out / "plan.json", record)
        inputs[8].to_csv(out / "panel.tsv", sep="\t", mode="x")
        replay(inputs, stages, device)
        hashes = {p.name: sha(p) for p in out.iterdir() if p.is_file()}
        write_json(
            out / "complete.json",
            dict(
                finished=utc(),
                status="complete",
                stages=stages,
                smoke=args.smoke,
                test_evaluated=False,
                sha256=hashes,
                peak_gpu_mib=torch.cuda.max_memory_allocated() / 2**20,
            ),
        )
        print("Completed", out)
    except BaseException as exc:
        write_json(
            out / "failure.json",
            dict(finished=utc(), status="failure", reason=str(exc)),
        )
        raise


if __name__ == "__main__":
    args, stages = options()
    inputs = prepare(args, stages)
    if args.run:
        execute(args, stages, inputs)
    else:
        print("Preflight only. No GPU, signals, model weights, manifests or outputs.")

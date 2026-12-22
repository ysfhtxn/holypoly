"""Explain the selected V5-B length estimate, with a single validation replay."""

import argparse
import io
import os
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from cohort import ARCHIVE, PROJECT, check, read_json, sha, table
from interpret import FOLDERS, decompose, publish
from measures import PREDICTION_ATOL_NT, save_table
from mechanism_inputs import NAME, TAG, enrich, prepare
from run import write_json

from holypoly.training.v5b_sampling import fingerprint

HERE = Path(__file__).resolve().parent


def utc():
    """Record UTC timestamps for every run."""
    return datetime.now(UTC).isoformat()


def options():
    """Require both explicit execution and a single visible physical GPU."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--name", required=True)
    parser.add_argument("--source", help="completed v5b_stability run with P0")
    parser.add_argument("--config", type=Path, default=Path("configs/local.yaml"))
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument(
        "--dataset-dir", type=Path, default=Path("metadata/polyA2p5per-v5-a-70000")
    )
    parser.add_argument("--seed", type=int, default=20260923)
    parser.add_argument("--per-group", type=int, default=10)
    parser.add_argument("--gate-cut", type=float, default=0.5)
    parser.add_argument("--edge", type=float, default=0.01)
    parser.add_argument("--windows-ms", type=float, nargs="+", default=[2.0, 5.0, 10.0])
    parser.add_argument("--primary-ms", type=float, default=5.0)
    scale = parser.add_mutually_exclusive_group()
    scale.add_argument("--full", action="store_true")
    scale.add_argument("--smoke", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    check(
        NAME.fullmatch(args.name) and (args.verify or args.source),
        "use --source and a safe --name",
    )
    check(
        args.seed >= 0
        and args.per_group >= 1
        and 0 < args.gate_cut < 1
        and 0 < args.edge < 0.5
        and all(v > 0 and np.isfinite(v) for v in args.windows_ms)
        and args.primary_ms in args.windows_ms
        and len(set(args.windows_ms)) == len(args.windows_ms),
        "invalid case or window settings",
    )
    return args


def render(out, pa, review, base):
    """Send only selected calibrated chunks to the parent Matplotlib interpreter."""
    traces = {}
    for uid in review.index:
        row = base.loc[uid]
        traces[uid] = pa[uid][int(row.chunk_start_sample) : int(row.chunk_end_sample)]
    pipe = io.BytesIO()
    np.savez(pipe, **traces)
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        PYTHONPATH="",
        MPLBACKEND="Agg",
        MPLCONFIGDIR=str(out / "cache/matplotlib"),
    )
    subprocess.run(
        [str(PROJECT / ".venv/bin/python"), "-B", str(HERE / "atlas.py")],
        cwd=out,
        input=pipe.getvalue(),
        env=env,
        check=True,
    )


def verify(out, receipt=None):
    """Check all result digests and reconstruct per-read nt without loading Torch."""
    if receipt is None:
        receipt = read_json(out / "complete.json")
    check(receipt["status"] == "complete", "incomplete result")
    for key, digest in receipt["sha256"].items():
        path = out / key
        check(
            path.resolve() == path and path.is_relative_to(out) and sha(path) == digest,
            f"corrupt output {key}",
        )
    plan = read_json(out / "plan.json")
    df = table(out / "08_summary/read_decomposition.tsv")
    pages = table(out / "07_read_atlas/pages.tsv")
    check(
        len(df) == plan["selected"]
        and fingerprint(df.index) == plan["order"]
        and df.split.eq("validation").all()
        and df.label_source.eq(plan["label_source"]).all()
        and len(pages) == plan["pages"]
        and pages.index.isin(df.index).all()
        and pages.page.tolist() == list(range(1, len(pages) + 1)),
        "wrong cohort or review IDs",
    )
    with np.load(out / "00_replay/frames.npz", allow_pickle=False) as f:
        g, r, ix = f["gate"].astype(float), f["rate"].astype(float), f["offsets"]
        check(
            np.array_equal(f["read_id"], df.index)
            and ix[0] == 0
            and ix[-1] == len(g) == len(r)
            and np.array_equal(np.diff(ix), df.valid_frames),
            "ragged frames changed",
        )
        y = (
            np.add.reduceat(g * r, ix[:-1])
            * plan["model_config"]["poly_stride"]
            / df.s_used
        )
        for values in (df.predicted_nt, df.D_nt + df.G_nt + df.R_nt, f["estimate"]):
            check(np.allclose(y, values, rtol=1e-5, atol=0.001), "integral mismatch")
        check(
            np.allclose(df.predicted_nt, df.saved_nt, rtol=0, atol=PREDICTION_ATOL_NT),
            "changed prediction",
        )
    print("Verified", len(df), "reads", len(pages), "pages", out)


def main():
    """Run all six analyses in a new external result directory."""
    args = options()
    if args.verify:
        from cohort import local_roots

        paths, work, data = local_roots(args.config)
        out = work / paths.results_dir / "v5b_length_mechanism" / args.name
        check(
            out.resolve() == out
            and out.is_relative_to(work)
            and not out.is_relative_to(data),
            "unsafe result path",
        )
        verify(out)
        return
    df, pages, plan = prepare(args)
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    plan.update(
        gate_cut=args.gate_cut,
        edge=args.edge,
        windows_ms=args.windows_ms,
        primary_ms=args.primary_ms,
        per_group=args.per_group,
        physical_gpu=gpu,
    )
    print("Checkpoint", plan["checkpoint"], "\nOutput", plan["output"])
    print(
        plan["mode"],
        "validation",
        len(df),
        "atlas",
        len(pages),
        "GPU",
        gpu or "not selected",
    )
    print("MiB", {k: plan[k] for k in ("signal_mib", "model_mib", "metadata_mib")})
    print(pages.groupby(["nominal_length_nt", "band"]).size().unstack(fill_value=0))
    if not args.run:
        print("Dry run complete. No weights, signals or GPU loaded. No files written.")
        return
    check(re.fullmatch("[0-9]+", gpu), "export GPU_ID with one physical index")
    out = Path(plan["output"])
    plan.update(
        started=utc(),
        command=sys.argv,
        config=str(args.config),
        python=sys.version,
        numpy=np.__version__,
        pandas=pd.__version__,
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        bonito=subprocess.check_output(
            ["git", "-C", "src/bonito", "rev-parse", "HEAD"], text=True
        ).strip(),
        code={p.name: sha(p) for p in [*HERE.glob("*.py"), HERE / "run.sh"]},
    )
    out.mkdir(parents=True)
    try:
        for folder in FOLDERS:
            (out / folder).mkdir()
        for key in (
            "XDG_CACHE_HOME",
            "CUDA_CACHE_PATH",
            "TORCH_HOME",
            "TMPDIR",
            "TRITON_CACHE_DIR",
            "TORCHINDUCTOR_CACHE_DIR",
            "TORCH_EXTENSIONS_DIR",
            "NUMBA_CACHE_DIR",
        ):
            path = out / "cache" / key
            path.mkdir(parents=True)
            os.environ[key] = str(path)
        write_json(out / "plan.json", plan)
        print(utc(), "Verifying quality and move windows")
        df = enrich(df, plan)
        from replay import replay

        store = out / "00_replay"
        arrays, pa, details = replay(df, plan, store)
        write_json(store / "model.json", details)
        np.savez_compressed(store / "frames.npz", **arrays)
        drift = df[[TAG]].assign(
            replay_nt=arrays["estimate"], delta_nt=arrays["estimate"] - df[TAG]
        )
        save_table(drift.reset_index(), store / "replay.tsv")
        print(
            utc(),
            "Computing coverage, duration, rate, timing, interruptions and boundaries",
        )
        base, gaps, edges = decompose(df, arrays, pa, plan, details["alpha"])
        publish(out, base, gaps, edges, pages, plan)
        print(utc(), "Rendering atlas")
        render(out, pa, pages, base)
        files = [
            out / "plan.json",
            *(p for key in FOLDERS for p in (out / key).iterdir()),
        ]
        check(all(p.is_file() and p.stat().st_size for p in files), "empty output")
        receipt = dict(
            status="complete",
            finished=utc(),
            **details,
            max_delta_nt=float(drift.delta_nt.abs().max()),
            max_integral_error_nt=float(base.replay_error_nt.abs().max()),
            sha256={str(p.relative_to(out)): sha(p) for p in files},
        )
        verify(out, receipt)
        write_json(out / "complete.json", receipt)
        print(utc(), "Completed", out / "08_summary/REPORT.md")
    except BaseException as error:
        write_json(
            out / "failure.json",
            dict(status="failure", finished=utc(), reason=str(error)),
        )
        raise


if __name__ == "__main__":
    main()

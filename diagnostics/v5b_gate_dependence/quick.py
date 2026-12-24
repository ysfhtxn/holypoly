"""Small, paired V5-B Gate probes from a completed length-limits training run."""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from cohort import FILE, LABEL, NT, PROJECT, check, local_roots, read_json, sha, table
from contrasts import LENGTHS, sources
from followup import probe_paths
from measures import save_table
from mechanism import utc
from mechanism_inputs import NAME
from paired import MODELS, archive_comparison, replay, select
from run import write_json

from holypoly.training.v5b_sampling import fingerprint

HERE = Path(__file__).resolve().parent
FIELDS = [
    NT,
    FILE,
    "label_source",
    "label_status",
    "quality_tier",
    "speed_reliability",
    "s_local",
    "valid_frames",
    "chunk_start_sample",
    "chunk_end_sample",
]


def options():
    """Require explicit opt-in to training and execution, and cap the short budget."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--source", required=True, help="completed v5b_length_limits run name"
    )
    parser.add_argument("--name", required=True)
    config = Path("configs/local.yaml")
    parser.add_argument(
        "--config",
        type=Path,
        default=config if config.is_file() else Path("configs/default.yaml"),
    )
    parser.add_argument(
        "--dataset-dir", type=Path, default=Path("metadata/polyA2p5per-v5-a-70000")
    )
    parser.add_argument(
        "--blocks",
        type=int,
        choices=range(1, 5),
        default=2,
        help="96 validation reads per block",
    )
    parser.add_argument(
        "--p2-steps",
        type=int,
        choices=(0, 16, 32, 64, 128),
        default=0,
        help="joint steps per arm for five fresh early trials, default off",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()
    check(NAME.fullmatch(args.source) and NAME.fullmatch(args.name), "unsafe run name")
    return args


def archive(src):
    """Read only receipts and paired validation TSVs. Stat heavy inputs for now."""
    receipt_path = src / "complete.json"
    check(receipt_path.resolve() == receipt_path, "unsafe receipt")
    receipt = read_json(receipt_path)
    check(
        receipt["status"] == "complete"
        and not receipt["test_evaluated"]
        and not receipt["smoke"]
        and {"p2", "p3"} <= set(receipt["stages"]),
        "source must be a complete non-smoke length-limits run with P2 and P3",
    )

    def verified(key):
        """Check the digest of a small source file."""
        path = src / key
        check(
            path.resolve() == path and sha(path) == receipt["sha256"][key],
            f"changed result {key}",
        )
        return path

    previous = read_json(verified("plan.json"))
    plan = previous["input_plan"]
    head = plan["model_config"]
    check(
        not previous["test_evaluated"]
        and not plan["test_evaluated"]
        and plan["label_source"] == LABEL
        and plan["batch"] == 16
        and head["head_type"] == "tcn"
        and head["length_head_type"] == "gated_rate_integral"
        and not head["use_exit_bias"]
        and head["poly_stride"] == 6
        and head["rate_beta"] == 0.25
        and head["s_local_clamp"] == [4, 60],
        "incompatible input plan",
    )
    entries = read_json(verified("signals.json"))["entries"]
    refs = {}
    initial = set()
    checkpoint_bytes = 0
    for tag, cap in zip(MODELS, (150, 100), strict=True):
        folder = f"training/{tag}/"
        cfg = read_json(verified(folder + "schedule.json"))
        done = read_json(verified(folder + "complete.json"))
        key = folder + "final.pt"
        path = src / key
        check(
            path.resolve() == path
            and path.is_file()
            and path.stat().st_size > 0
            and receipt["sha256"][key] == done["checkpoint_sha256"]
            and done["frozen_verified"]
            and done["global_step"] == plan["global_step"]
            and cfg["variant"] == tag
            and cfg["inputs"] == plan["hashes"]
            and cfg["sampling"] == "C"
            and cfg["max_training_nt"] == cap
            and cfg["validation"]["length_validation"] == plan["order"],
            f"missing or incompatible {tag} checkpoint or schedule",
        )
        checkpoint_bytes += path.stat().st_size
        initial.add(done["initial_parameters_sha256"])
        allowed = {str(nt) for nt in LENGTHS if nt <= cap}
        steps = 0
        for epoch in cfg["draws"]:
            for stream in ("length", "sequence"):
                draws = epoch[stream]
                check(
                    set(draws["counts"]) == allowed
                    and sum(draws["counts"].values()) == draws["n"],
                    f"invalid {tag} {stream} schedule",
                )
            check(
                (epoch["length"]["n"] + plan["batch"] - 1) // plan["batch"]
                == epoch["sequence"]["n"],
                "unpaired epochs",
            )
            steps += epoch["sequence"]["n"]
        check(
            steps == plan["global_step"] and len(cfg["draws"]) == 6,
            "incomplete schedule",
        )
        frame = table(verified(folder + "reads.tsv"))
        check(
            fingerprint(frame.index) == plan["order"]
            and frame.model.eq(tag).all()
            and frame.label_source.eq(LABEL).all()
            and frame.target_nt.equals(frame[NT])
            and frame.shared_status.isin(["zero_nt", "poly_present"]).all()
            and np.isfinite(
                frame[
                    [
                        "s_local",
                        "predicted_nt",
                        "gate_sum",
                        "alpha",
                        "rate_correction_nt",
                    ]
                ]
            )
            .all()
            .all()
            and frame.s_local.gt(0).all()
            and frame.valid_frames.gt(0).all(),
            f"invalid {tag} validation archive",
        )
        refs[tag] = frame
    base = refs[MODELS[0]][FIELDS]
    check(
        len(initial) == 1 and base.equals(refs[MODELS[1]][FIELDS]),
        "unmatched training or validation inputs",
    )
    print("Final checkpoints", round(checkpoint_bytes / 2**20, 1), "MiB")
    return receipt, plan, entries, refs, base, initial.pop()


def prepare(args):
    """Validate the requested output location and the selected validation batches."""
    paths, work, data = local_roots(args.config)
    results = work / paths.results_dir
    src = results / "v5b_length_limits" / args.source
    out = results / "v5b_gate_dependence" / args.name
    excluded = [PROJECT, data, work / "metadata", work / "inputs", work / "models"]
    if paths.pod5_root:
        excluded.append(paths.pod5_root.resolve())
    for path in (src, out):
        check(
            path.resolve() == path
            and path.is_relative_to(work)
            and not any(path.is_relative_to(p) for p in excluded),
            f"unsafe path {path}",
        )
    check(
        not out.exists() and not out.is_symlink(), f"choose a new --name, {out} exists"
    )
    receipt, plan, entries, refs, base, initial = archive(src)
    check(not out.is_relative_to(Path(plan["raw_root"]).resolve()), "unsafe raw root")
    panel = select(base, plan["batch"], args.blocks, plan["seed"])
    names = set(panel[FILE])
    cache_bytes = 0
    for entry in entries:
        key = Path(entry["path"]).name
        if key in names:
            name = entry["name"]
            path = src / "cache" / name
            check(
                Path(name).name == name
                and path.resolve() == path
                and path.is_file()
                and path.stat().st_size > 0,
                f"missing or invalid signal cache {path}",
            )
            cache_bytes += path.stat().st_size
            names.remove(key)
    check(not names, "incomplete signal cache index")
    print(
        "P0/P1/P3 validation",
        len(panel),
        panel[NT].value_counts().sort_index().to_dict(),
        "cache files",
        round(cache_bytes / 2**30, 2),
        "GiB",
    )
    inputs = None
    if args.p2_steps:
        plan = probe_paths(plan, paths, work)
        raw = Path(plan["raw_root"])
        check(not out.is_relative_to(raw), "unsafe local POD5 root")
        inputs = (raw, *sources(args, results, work, data, plan))
        check(initial == inputs[2], "short trials need the original initialization")
        print(
            "P2 early training only, 5 x",
            args.p2_steps,
            "steps, up to",
            5 * args.p2_steps * (plan["batch"] + 1) + len(panel),
            "POD5 reads including validation",
        )
    else:
        print("P2 archive only. Only 150 nt was held out. No training.")
    print(
        "P4 pending independent >150 nt data. GPU",
        os.getenv("CUDA_VISIBLE_DEVICES"),
        "output",
        out,
    )
    return src, out, data, receipt, plan, entries, refs, panel, inputs


def execute(args, prepared):
    """Share frozen forwards across P0/P1/P3 and optionally run short P2 training."""
    src, out, data, receipt, plan, entries, refs, panel, inputs = prepared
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
        stages = ["p0", "p1", "p2_archive", "p3"]
        if inputs:
            stages.append("p2_early")
        pending = ["p4"] if inputs else ["p2_early", "p4"]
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
        save_table(panel.reset_index(), out / "panel.tsv")
        summary = archive_comparison(refs)
        save_table(summary, out / "p2_archive.tsv")
        print(
            "P2 archived validation",
            summary[summary[NT] >= 60].round(3).to_string(index=False),
        )
        replay(src, receipt, plan, panel, refs, entries, out, device)
        if inputs:
            from leaveout import short_runs

            short_runs(out, inputs, plan, data, panel, args.p2_steps, device)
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
    """Default to preflight, without opening weights, raw signals or manifests."""
    args = options()
    prepared = prepare(args)
    if args.run:
        execute(args, prepared)
    else:
        print("Preflight only. No GPU, weights, manifests, signals or writes.")


if __name__ == "__main__":
    main()

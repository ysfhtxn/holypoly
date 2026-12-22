"""Isolated follow-up on an archived V5-B epoch-six pooling comparison."""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from analysis_tables import frame_audit
from cohort import ARCHIVE, PROJECT, check, local_roots, read_json, relocated, sha
from portable import input_paths, replay_inputs
from run import write_json
from status_replay import prepare
from study import collect, load_cache, requests, select, utc

from holypoly.training.v5b_sampling import fingerprint

HERE = Path(__file__).resolve().parent
STAGES = ("p0", "p1", "p2", "p3", "p4")


def options():
    """Choose explicit stages and one external run name. Writing requires --run."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", choices=(*STAGES, "all"))
    parser.add_argument(
        "--source", required=True, help="completed status_recovery P2 name"
    )
    parser.add_argument("--name", required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/local.yaml"))
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument(
        "--dataset-dir", type=Path, default=Path("metadata/polyA2p5per-v5-a-70000")
    )
    parser.add_argument("--signals", choices=("cache", "pod5"), default="cache")
    parser.add_argument(
        "--frame-edges", type=int, nargs="+", default=[40, 72, 100, 200]
    )
    parser.add_argument("--gradient-batches", type=int, default=16)
    parser.add_argument("--steps", type=int, help="limit P3/P4 to a paired prefix")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()
    check(
        all(
            re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9._-]*", s)
            for s in (args.name, args.source)
        ),
        "invalid run name",
    )
    check(
        args.frame_edges == sorted(set(args.frame_edges)) and args.frame_edges[0] > 0,
        "frame edges must be positive and strictly increasing",
    )
    args.stages = STAGES if args.stage == "all" else (args.stage,)
    return args


def safe(path, work, roots):
    """Reject output traversal and symlink redirection before any experiment I/O."""
    check(
        path == path.resolve()
        and path.is_relative_to(work)
        and not any(path.is_relative_to(root) for root in roots),
        f"unsafe path {path}",
    )
    return path


def snapshots(plan, train, source):
    """Enumerate both modes at every archived step, never infer mode from weights."""
    for step in [*plan["save_steps"], plan["steps"]]:
        full = step == plan["steps"]
        name = "epoch_0006.pt" if full else f"step_{step:04d}.pt"
        for mode in ("sum", "mean"):
            path = source / f"control_{mode}" / name
            check(
                path.resolve() == path and path.is_file() and path.stat().st_size > 0,
                f"snapshot missing {path}",
            )
            yield mode, step, path, train["arms"][mode]["sha256"][name]


def order(sets):
    """Match the archived per-stream read order, including repeated samples."""
    return {
        k: dict(n=len(v), order=fingerprint([r.read_id for r in v]))
        for k, v in sets.items()
    }


def required_records(sixth, stages, width, steps, slots):
    """Read only the required IDs when rebuilding from POD5 for a single stage."""
    result = {}
    for key, rows in sixth.items():
        if key.endswith("_validation"):
            if "p1" in stages or "p3" in stages:
                result[key] = rows
            continue
        batch = width if key == "length_train" else 1
        result[key] = list(rows[: steps * batch]) if "p3" in stages else []
        if "p2" in stages:
            for slot in slots:
                result[key].extend(rows[slot * batch : (slot + 1) * batch])
    return result


class Inputs:
    """Resolve the trusted archive without modifying its cache, outputs or models."""

    family = "v5b_status_ablation"
    cache_prefix = "ablation-"

    def __init__(self, args, *, pilot_epochs=(1,)):
        self.args = args
        self.pilot_epochs = pilot_epochs if "p4" in args.stages else ()
        paths, self.work, self.data = local_roots(args.config)
        roots = (PROJECT, self.data)
        results = self.work / paths.results_dir
        self.source = safe(
            results / "v5b_status_recovery" / args.source, self.work, roots
        )
        self.plan = read_json(self.source / "plan.json")
        self.train = read_json(self.source / "train.json")
        self.prep = read_json(self.source / "prepare.json")
        plan = self.plan
        check(
            plan.get("experiment") == "p2"
            and plan["start_epoch"] == 5
            and plan["models"] == ["C_e5"]
            and not plan["test_evaluated"]
            and self.prep["status"]
            == self.train["status"]
            == read_json(self.source / "complete.json")["status"]
            == "complete"
            and self.prep["plan_sha256"] == sha(self.source / "plan.json")
            and self.train["matched_rng"]
            and self.train["checkpoint_sha256"] == plan["checkpoint_sha256"]
            and all(
                a["frozen_verified"]
                and a["status_pooling"] == mode
                and a["global_step"] == 6 * plan["steps"]
                for mode, a in self.train["arms"].items()
            ),
            "expected a verified, completed paired sixth epoch",
        )
        self.raw = paths.resolve_pod5_root() or Path(plan["pod5_root"]).resolve()
        roots = (*roots, self.raw)
        self.out = safe(results / self.family / args.name, self.work, roots)
        self.cache = safe(
            self.work / paths.cache_dir / (self.cache_prefix + args.name),
            self.work,
            roots,
        )
        check(
            not self.out.exists() and not self.cache.exists(), "choose a fresh --name"
        )
        self.digests = {
            k: sha(self.source / k)
            for k in (
                "plan.json",
                "prepare.json",
                "probe.json",
                "train.json",
                "complete.json",
            )
        }
        print("Source", self.source, "Output", self.out, sep="\n")
        if args.stage == "p0":
            return
        check(self.raw.is_dir(), f"missing POD5 root {self.raw}")
        args.prefix = plan["runs"][0].removesuffix("-C")
        args.full = True
        args.thresholds = plan["thresholds"]
        _, self.frame, jobs, self.meta, self.raw, validation = prepare(
            args, c_only=True
        )
        _, self.c5, self.parent = jobs["C_e5"]
        self.cfg = cfg = self.parent["joint_config"]
        self.files = input_paths(
            args, self.parent, self.meta, self.work, self.data, self.raw
        )
        check(
            self.parent["checkpoint_sha256"] == plan["checkpoint_sha256"]
            and self.parent["global_step"] == 5 * plan["steps"]
            and plan["steps"] == cfg["v5b"]["draws_per_epoch"]["sequence"]
            and cfg["v5b"]["inputs"] == plan["source"]
            and plan["seed"] == cfg["random_seed"]
            and plan["loss"] == self.parent["loss_config"]
            and plan["lambda_basecall"] == cfg["lambda_basecall"]
            and plan["loss"]["lambda_location"] == 0
            and not cfg.get("isolate_status_gradients", False)
            and self.meta["head"] == plan["model"]
            and all(
                plan[k] == validation[k]
                for k in ("input_sha256", "order_sha256", "label_source", "selected")
            ),
            "C5, split, model or training inputs changed",
        )
        self.steps = plan["steps"] if args.steps is None else args.steps
        check(
            0 < self.steps <= plan["steps"]
            and 0 < args.gradient_batches <= plan["steps"],
            "invalid step count",
        )
        self.jobs = []
        rng = np.random.default_rng(plan["seed"])
        self.slots = sorted(
            rng.choice(plan["steps"], args.gradient_batches, replace=False).tolist()
        )
        if any(stage in args.stages for stage in ("p1", "p2")):
            self.jobs = list(snapshots(plan, self.train, self.source))
        if self.pilot_epochs:
            pilot_name = self.parent["branch_origin"]["parent_run_id"]
            check(re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9._-]*", pilot_name), "bad pilot")
            pilot = read_json(
                safe(
                    results / "training_evaluation" / pilot_name / "run_summary.json",
                    self.work,
                    roots,
                )
            )
            first = pilot["joint_config"]
            check(
                pilot["run_id"] == pilot_name
                and pilot["initialize_from"] is None
                and first == dict(cfg, v5b=first["v5b"])
                and first["v5b"]["arm"] == "C"
                and first["v5b"]["inputs"] == plan["source"]
                and pilot["loss_config"] == plan["loss"],
                "different C pilot",
            )
            self.initial = pilot["initial_parameters_sha256"]
            self.pilot_orders = first["v5b"]["order_sha256"]
            check(
                all(1 <= e <= len(self.pilot_orders) for e in self.pilot_epochs),
                "pilot schedule unavailable",
            )
        self.entries = []
        if args.signals == "cache":
            self.prior_cache = safe(
                self.work / paths.cache_dir / args.source, self.work, roots
            )
            for entry in self.prep["files"]:
                path = relocated(entry["path"], Path(plan["pod5_root"]), self.raw)
                local = self.prior_cache / entry["name"]
                check(
                    local.parent == self.prior_cache
                    and local.resolve() == local
                    and local.is_file(),
                    f"missing {local}, select --signals pod5 to rebuild",
                )
                self.entries.append(dict(entry, path=str(path)))
        print(
            "Validation",
            len(self.frame),
            "snapshots",
            len(self.jobs),
            "epoch-six signal MiB",
            round(plan["raw_mib"], 1),
            "source",
            args.signals,
        )
        print(
            "Training steps per epoch per arm",
            self.steps,
            "pilot epochs",
            self.pilot_epochs,
            "physical GPU",
            os.getenv("CUDA_VISIBLE_DEVICES") or "not selected",
        )
        if "p2" in args.stages:
            print("P2 batches", args.gradient_batches)

    def prepare_signals(self):
        """Verify all schedules before reading signals. Reuse each calibrated read."""
        args = self.args
        plan = self.plan
        study = replay_inputs(self.parent, self.files, self.data, self.raw, self.cache)
        study.verify_weights()
        sixth = select(study, self.frame, plan["steps"], plan["per_nt"], 6)
        check(order(sixth) == plan["streams"], "epoch-six draw order changed")
        self.index_orders = {6: {k: fingerprint(v) for k, v in study.indices.items()}}
        self.sixth = sixth
        self.study = study
        needed = required_records(
            sixth, args.stages, self.cfg["length_batch_size"], self.steps, self.slots
        )
        self.pilot_streams = {}
        for epoch in self.pilot_epochs:
            selected = select(study, self.frame, self.steps, plan["per_nt"], epoch)
            self.pilot_streams[epoch] = selected
            if epoch == 1:
                self.first = selected
            self.index_orders[epoch] = self.pilot_orders[epoch - 1]
            check(
                {k: fingerprint(v) for k, v in study.indices.items()}
                == self.index_orders[epoch],
                f"pilot epoch {epoch} schedule changed",
            )
            for k, rows in selected.items():
                if k.endswith("validation"):
                    check(
                        order({k: rows})[k] == plan["streams"][k],
                        "different validation",
                    )
                needed[k] = [*needed.get(k, []), *rows]
        if args.signals == "cache":
            print(utc(), "Checking archived signal cache")
            reader = load_cache(sixth, self.raw, self.prior_cache, self.entries)
            seen = {r.read_id for rows in sixth.values() for r in rows}
            needed = {
                k: [r for r in rows if r.read_id not in seen]
                for k, rows in needed.items()
            }
        else:
            reader = None
        pending = requests(needed, self.raw)
        raw_mib = sum(sum(rs.values()) for rs in pending.values()) * 4 / 2**20
        print(
            utc(),
            "Additional POD5 reads",
            sum(map(len, pending.values())),
            "float32 MiB",
            round(raw_mib, 2),
        )
        if not pending:
            return reader
        entries = collect(needed, self.raw, self.meta["standardisation"], self.cache)
        write_json(
            self.out / "additional_signals.json", dict(files=entries, raw_mib=raw_mib)
        )
        extra = load_cache(needed, self.raw, self.cache, entries)
        if reader is None:
            return extra
        return lambda path, uid: reader(path, uid) if uid in seen else extra(path, uid)


def git(repo):
    """Record the actual checkout used on this host."""
    return subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()


def prepare_device(inputs, info):
    """Set up isolated runtime caches and a verified single-device signal reader."""
    gpu = os.getenv("CUDA_VISIBLE_DEVICES", "")
    check(re.fullmatch("[0-9]+", gpu), "select one physical GPU_ID")
    inputs.cache.mkdir(parents=True)
    for key in (
        "TMPDIR",
        "XDG_CACHE_HOME",
        "CUDA_CACHE_PATH",
        "TORCH_HOME",
        "TORCHINDUCTOR_CACHE_DIR",
        "TRITON_CACHE_DIR",
        "TORCH_EXTENSIONS_DIR",
    ):
        dest = inputs.cache / key
        dest.mkdir()
        os.environ[key] = str(dest)
    import torch

    from holypoly.training.engine import require_single_cuda_device

    inputs.device = torch.device("cuda:0")
    require_single_cuda_device(inputs.device)
    check(torch.cuda.device_count() == 1, "select exactly one GPU")
    info.update(
        gpu=torch.cuda.get_device_name(0),
        physical_gpu=gpu,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
    )
    inputs.reader = inputs.prepare_signals()


def main():
    """Keep all five stages separate, retaining earlier results on failure."""
    args = options()
    inputs = Inputs(args)
    print("Stages", args.stages)
    if not args.run:
        if "p0" in args.stages:
            frame_audit(
                inputs.source, inputs.plan, inputs.train, None, args.frame_edges
            )
        print("Dry run complete. No signals, weights or GPU loaded.")
        return
    gpu = os.getenv("CUDA_VISIBLE_DEVICES", "")
    check(
        args.stage == "p0" or re.fullmatch("[0-9]+", gpu), "select one physical GPU_ID"
    )
    out = inputs.out
    out.mkdir(parents=True)
    plan = inputs.plan
    info = dict(
        started=utc(),
        git=git(PROJECT),
        bonito=git(PROJECT / "src/bonito"),
        command=sys.argv,
        config=str(args.config),
        settings=vars(args),
        source=str(inputs.source),
        source_sha256=inputs.digests,
        seed=plan["seed"],
        order=plan["order_sha256"],
        label_source=plan["label_source"],
        coordinates=plan["coordinates"],
        manifest_schema=plan["manifest_schema"],
        model=plan["model"],
        model_source=plan["source"],
        checkpoint_sha256=plan["checkpoint_sha256"],
        loss=plan["loss"],
        lambda_basecall=plan["lambda_basecall"],
        test_evaluated=False,
        python=sys.version,
        code={f.name: sha(f) for f in [HERE / "run.sh", *HERE.glob("*.py")]},
    )
    stage = "setup"
    try:
        ready = False
        for stage in args.stages:
            folder = out / stage
            folder.mkdir()
            print(utc(), "Starting", stage, folder)
            started = utc()
            if stage == "p0":
                frame_audit(inputs.source, plan, inputs.train, folder, args.frame_edges)
            else:
                if not ready:
                    prepare_device(inputs, info)
                    from operations import run_gpu

                    ready = True
                run_gpu(stage, folder, inputs, info)
            write_json(
                folder / "complete.json",
                dict(
                    **info,
                    stage=stage,
                    stage_started=started,
                    finished=utc(),
                    status="complete",
                    sha256={p.name: sha(p) for p in folder.glob("*.tsv")},
                ),
            )
            print(utc(), stage, "complete")
        write_json(
            out / "complete.json",
            dict(**info, stages=args.stages, finished=utc(), status="complete"),
        )
    except BaseException as exc:
        write_json(
            out / "failure.json",
            dict(
                **info, stage=stage, finished=utc(), status="failure", reason=str(exc)
            ),
        )
        raise


if __name__ == "__main__":
    main()

"""Prepare a paired, bounded V5-B diagnostic in a new external run directory."""

import argparse
import os
import re
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from cohort import ARCHIVE, NT, PROJECT, check, local_roots, read_json, sha
from portable import input_paths, replay_inputs
from run import write_json
from status_replay import add_predictions, prepare

from holypoly.training.v5b_sampling import fingerprint

HERE = Path(__file__).resolve().parent


def utc():
    """Timestamp a stage in UTC."""
    return datetime.now(UTC).isoformat()


def select(study, frame, steps, per_nt, epoch=6):
    """Take paired draws, including the unpadded final batch for a full epoch."""
    study.epochs = epoch
    study._generate("C", epoch)
    check(0 < steps <= study.draws["sequence"], "invalid epoch length")
    sets = {}
    for key, source in (("length", study.records), ("sequence", study.sequences)):
        training = [row for row in source if row.split == "train"]
        valid = [row for row in source if row.split == "validation"]
        width = study.batch if key == "length" else 1
        draws = study.draws[key]
        check(len(study.indices[key]) == draws, f"short {key} schedule")
        count = min(steps * width, draws)
        check((steps - 1) * width < count, "missing last training batch")
        positions = study.indices[key][:count]
        records = [training[i] for i in positions]
        check(len(records) == count, "short training stream")
        sets[key + "_train"] = records
        if key == "length":
            check(
                [r.read_id for r in valid] == frame.index.tolist(),
                "validation order changed",
            )
            for r, (uid, row) in zip(valid, frame.iterrows(), strict=True):
                check(
                    r.read_id == uid
                    and r.nominal_length_nt == row[NT]
                    and r.chunk_start_sample == row.chunk_start_sample
                    and r.chunk_end_sample == row.chunk_end_sample
                    and r.label_source == row.label_source
                    and np.isclose(r.s_local, row.s_local),
                    "record mismatch",
                )
        else:
            groups = defaultdict(list)
            for r in valid:
                groups[study.members[r.read_id].nt].append(r)
            valid = []
            for nt, group in sorted(groups.items()):
                check(len(group) >= per_nt > 0, "insufficient validation head reads")
                indices = np.random.default_rng(study.seed + nt).choice(
                    len(group), size=per_nt, replace=False
                )
                valid.extend(group[i] for i in sorted(indices))
        sets[key + "_validation"] = valid
    train_ids = {
        r.read_id for k, rows in sets.items() if k.endswith("_train") for r in rows
    }
    check(train_ids.isdisjoint(frame.index), "train / validation overlap")
    return sets


def earlier_job(paths, work, data, raw, frame, parent, plan):
    """Use the C3 checkpoint identified by the C5 continuation's origin receipt."""
    origin = parent["branch_origin"]
    name = origin["parent_run_id"]
    check(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", name), "bad C3 run name")
    folder = work / paths.results_dir / "training_evaluation" / name
    path = work / paths.models_dir / name / "heads.epoch_0003.pt"
    for source in (path, folder / "run_summary.json", folder / "validation_0003.tsv"):
        check(
            source.resolve() == source
            and source.is_file()
            and source.is_relative_to(work)
            and not any(source.is_relative_to(root) for root in (PROJECT, raw, data)),
            f"missing or unsafe C3 input {source}",
        )
    pilot = read_json(folder / "run_summary.json")
    cfg = pilot["joint_config"]
    schedule = dict(cfg["v5b"])
    schedule.pop("study_budget", None)
    schedule.pop("order_sha256")
    later = dict(parent["joint_config"]["v5b"])
    for key in ("order_sha256", "schedule_epochs", "ablation"):
        later.pop(key)
    check(
        origin["epoch"] == pilot["completed_epoch"] == 3
        and origin["global_step"] == 3 * schedule["draws_per_epoch"]["sequence"]
        and pilot["run_id"] == name
        and pilot["loss_config"] == parent["loss_config"]
        and cfg == dict(parent["joint_config"], v5b=cfg["v5b"])
        and schedule == later
        and Path(origin["checkpoint"]).parts[-2:] == path.parts[-2:],
        "C3 inputs or training configuration differ from C5 origin",
    )
    plan["input_sha256"]["C_e3"] = add_predictions(
        frame, folder / "validation_0003.tsv", "C_e3"
    )
    plan["runs"].append(name)
    return (
        3,
        path,
        dict(
            pilot, global_step=origin["global_step"], checkpoint_sha256=origin["sha256"]
        ),
    )


def requests(sets, raw):
    """Deduplicate reads before requesting only the selected IDs from each POD5."""
    by_file = defaultdict(dict)
    indexed = {}
    for stream, rows in sets.items():
        for row in rows:
            path = row.pod5_path
            uid = row.read_id
            signature = path, row.raw_signal_length, row.split
            check(
                row.split == stream.split("_")[-1]
                and row.split in ("train", "validation")
                and indexed.setdefault(uid, signature) == signature,
                "identity or split mismatch",
            )
            by_file[path][uid] = row.raw_signal_length
    for path in by_file:
        check(path.resolve(strict=True).is_relative_to(raw), "POD5 root mismatch")
    return by_file


def collect(sets, raw, norm, cache):
    """Cache standardized float32 samples for selected IDs in POD5 file order."""
    import pod5
    import torch

    from holypoly.training.data import Pod5SignalReader

    stats = []
    files = requests(sets, raw)
    for i, (path, ids) in enumerate(sorted(files.items())):
        print(utc(), "POD5", i + 1, "/", len(files), "selected", len(ids))
        cache_path = cache / f"selected_{i:02d}.npz"
        seen = []
        values = []
        with pod5.Reader(path) as reader:
            for read in reader.reads(selection=list(ids), preload={"samples"}):
                uid = str(read.read_id)
                x = torch.from_numpy(read.signal.astype("float32"))
                check(len(x) == ids[uid], "raw sample count mismatch")
                x = read.calibration.scale * (x + read.calibration.offset)
                signal = (x - norm["mean"]) / norm["stdev"]
                check(torch.isfinite(signal).all(), "nonfinite input")
                values.append(signal.numpy())
                seen.append(uid)
                if len(seen) % 500 == 0:
                    print(utc(), len(seen), "/", len(ids))
        check(len(seen) == len(ids) and set(seen) == set(ids), "POD5 IDs differ")
        with Pod5SignalReader(
            signal_shift=norm["mean"], signal_scale=norm["stdev"]
        ) as reference:
            check(
                np.array_equal(reference(path, seen[0]).numpy(), values[0]),
                "grouped signal differs from ordinary reader",
            )
        with cache_path.open("xb") as handle:
            np.savez(
                handle,
                read_ids=np.array(seen),
                signal=np.concatenate(values),
                offsets=np.r_[0, np.cumsum([len(v) for v in values])],
            )
        stats.append(
            dict(
                name=cache_path.name,
                sha256=sha(cache_path),
                count=len(seen),
                path=str(path),
            )
        )
    return stats


def load_cache(sets, raw, cache, entries):
    """Reject changed caches and expose exactly the selected records by ID."""
    import torch

    pending = requests(sets, raw)
    values = {}
    for entry in entries:
        path = Path(entry["path"])
        pending_ids = pending.pop(path)
        source = cache / entry["name"]
        check(
            source.resolve().parent == cache and sha(source) == entry["sha256"],
            "cache digest differs",
        )
        with np.load(source, allow_pickle=False) as saved:
            ids = saved["read_ids"].tolist()
            offsets = saved["offsets"]
            signals = torch.from_numpy(saved["signal"])
            check(
                set(ids) == set(pending_ids)
                and len(ids) == len(pending_ids)
                and offsets[0] == 0
                and offsets[-1] == len(signals)
                and np.diff(offsets).tolist() == [pending_ids[uid] for uid in ids],
                "cache index mismatch",
            )
            for uid, start, end in zip(ids, offsets[:-1], offsets[1:], strict=True):
                values[path, uid] = signals[start:end]
    check(not pending, "missing input file")
    return lambda path, uid: values[path, uid]


def options():
    """Keep replay and training isolated from production entrypoints."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "stage", choices=("all", "prepare", "probe", "train", "finish", "report")
    )
    parser.add_argument("--name", required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/local.yaml"))
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--prefix", default="v5b-extend-20261219T150416Z")
    parser.add_argument(
        "--dataset-dir", type=Path, default=Path("metadata/polyA2p5per-v5-a-70000")
    )
    parser.add_argument("--experiment", choices=("p1", "p2"))
    parser.add_argument("--steps", type=int)
    parser.add_argument("--per-nt", type=int, default=32)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.full = True
    args.thresholds = [0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999]
    check(re.fullmatch("[0-9]+", os.environ["CUDA_VISIBLE_DEVICES"]), "select one GPU")
    check(args.per_nt > 0, "expected positive sample count")
    check(args.experiment != "p2" or args.steps is None, "P2 uses a full epoch")
    return args


def main():
    """Run the requested stages and preserve each independent receipt."""
    args = options()
    paths, work, data = local_roots(args.config)
    _, frame, jobs, meta, raw, plan = prepare(args, c_only=bool(args.experiment))
    out = work / paths.results_dir / "v5b_status_recovery" / args.name
    cache = work / paths.cache_dir / args.name
    for path in (out, cache):
        check(
            path.resolve() == path
            and path.is_relative_to(work)
            and all(not path.is_relative_to(root) for root in (PROJECT, raw, data)),
            f"unsafe destination {path}",
        )
    parent = jobs["C_e5"][2]
    files = input_paths(args, parent, meta, work, data, raw)
    cfg = parent["joint_config"]
    draws = cfg["v5b"]["draws_per_epoch"]
    if args.experiment == "p1":
        jobs = {"C_e3": earlier_job(paths, work, data, raw, frame, parent, plan)}
    if args.experiment == "p2":
        args.steps = draws["sequence"]
    else:
        args.steps = 256 if args.steps is None else args.steps
        check(0 < args.steps < draws["sequence"], "require a partial epoch")
    epoch, path, start = next(iter(jobs.values()))
    if args.experiment:
        plan.update(
            experiment=args.experiment,
            models=list(jobs),
            start_epoch=epoch,
            checkpoint_sha256=start["checkpoint_sha256"],
            model_mib=round(
                (path.stat().st_size + files["bonito_weights"].stat().st_size) / 2**20,
                2,
            ),
            save_steps=([256, 1024, 2048, 3072] if args.experiment == "p2" else []),
        )
        check(all(0 < s < args.steps for s in plan["save_steps"]), "short P2 schedule")
        print(
            args.experiment,
            "from",
            path,
            "to epoch",
            epoch + 1,
            "steps per arm",
            args.steps,
            "intermediate snapshots",
            plan["save_steps"],
        )
        print(
            "Training draws per arm",
            min(args.steps * cfg["length_batch_size"], draws["length"]),
            "length,",
            args.steps,
            "sequence",
        )
        if args.run and args.stage != "report":
            check(sha(path) == start["checkpoint_sha256"], "changed starting weights")
    print(utc(), args.stage, "GPU", os.environ["CUDA_VISIBLE_DEVICES"])
    print("Work root", work, "POD5 root", raw, "Output", out, sep="\n")
    stages = {
        "all": ("prepare", "probe", "train", "report"),
        "finish": ("probe", "train", "report"),
        "train": ("train", "report"),
    }.get(args.stage, (args.stage,))
    if stages[0] == "prepare":
        check(not cache.exists() and not out.exists(), "use a fresh name")
    else:
        check(out.is_dir() and cache.is_dir(), "prepare inputs first")
    if not args.run:
        print(
            "Plan only",
            len(frame),
            "validation reads",
            args.steps,
            "steps per arm",
            "models",
            list(jobs),
            "stages",
            stages,
        )
        return
    if stages[0] == "prepare":
        out.mkdir(parents=True)
        cache.mkdir(parents=True)
    if stages[0] == "report":
        from decision import report

        report(out)
        return
    for key in (
        "TMPDIR",
        "XDG_CACHE_HOME",
        "CUDA_CACHE_PATH",
        "TORCH_HOME",
        "TORCHINDUCTOR_CACHE_DIR",
        "TRITON_CACHE_DIR",
        "TORCH_EXTENSIONS_DIR",
    ):
        path = cache / key
        check(path.resolve() == path, "redirected cache")
        path.mkdir(exist_ok=True)
        os.environ[key] = str(path)
    stage = stages[0]
    started = utc()
    try:
        import torch

        from diagnostics.v5b_d1 import train as driver

        device = torch.device("cuda:0")
        driver.require_single_cuda_device(device)
        check(torch.cuda.device_count() == 1, "expected one GPU")
        driver.set_random_seed(plan["seed"])
        common = dict(
            command=sys.argv,
            gpu=torch.cuda.get_device_name(0),
            physical_gpu=os.environ["CUDA_VISIBLE_DEVICES"],
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            python=sys.version,
            git=driver.git_commit(PROJECT),
            bonito=driver.git_commit(PROJECT / "src/bonito"),
            code={p.name: sha(p) for p in [HERE / "run.sh", *HERE.glob("*.py")]},
        )
        print(utc(), common["gpu"], "checking input hashes and schedules")
        study = replay_inputs(parent, files, data, raw, cache)
        sets = select(study, frame, args.steps, args.per_nt, epoch + 1)
        by_file = requests(sets, raw)
        plan.update(
            output=str(out),
            streams={
                k: dict(n=len(rows), order=fingerprint([r.read_id for r in rows]))
                for k, rows in sets.items()
            },
            raw_mib=sum(sum(v.values()) for v in by_file.values()) * 4 / 2**20,
            steps=args.steps,
            per_nt=args.per_nt,
            manifest_schema=meta["manifest_schema"],
            source=study.source.hashes,
            config=str(args.config),
            model=meta["head"],
            model_source=meta["files"]["model_config"],
            coordinates="raw sample [start,end)",
            order_seed=study.seed,
            test_evaluated=False,
            loss=parent["loss_config"],
            lambda_basecall=parent["joint_config"]["lambda_basecall"],
        )
        del study
        print(utc(), "verified", plan["streams"], "signal MiB", plan["raw_mib"])
        reader = None
        for stage in stages:
            if stage == "report":
                from decision import report

                report(out)
                continue
            receipt = out / (stage + ".json")
            check(not receipt.exists(), f"stage already completed: {stage}")
            torch.cuda.reset_peak_memory_stats(device)
            info = dict(common, started=started)
            if stage == "prepare":
                write_json(out / "plan.json", plan)
                info["files"] = collect(sets, raw, meta["standardisation"], cache)
                info["plan_sha256"] = sha(out / "plan.json")
            else:
                prior = read_json(out / "prepare.json")
                check(
                    prior["status"] == "complete"
                    and prior["plan_sha256"] == sha(out / "plan.json")
                    and read_json(out / "plan.json") == plan,
                    "changed source or selection",
                )
                if reader is None:
                    reader = load_cache(sets, raw, cache, prior["files"])
                if stage == "probe":
                    from probe import run_probes

                    run_probes(out, sets, reader, frame, jobs, meta, device, plan, info)
                else:
                    from control import run_control

                    run_control(
                        out,
                        sets,
                        reader,
                        frame,
                        jobs,
                        meta,
                        device,
                        plan,
                        info,
                        work,
                        data,
                    )
            info.update(
                status="complete",
                finished=utc(),
                peak_gpu_mib=torch.cuda.max_memory_allocated() / 2**20,
            )
            write_json(receipt, info)
            print(utc(), "Completed", receipt)
            started = utc()
    except BaseException as error:
        write_json(
            out / f"{stage}-failure-{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json",
            dict(
                status="failure", time=utc(), reason=str(error) or type(error).__name__
            ),
        )
        raise


if __name__ == "__main__":
    main()

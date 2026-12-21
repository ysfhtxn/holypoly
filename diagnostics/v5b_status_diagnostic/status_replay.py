"""Compare fixed shared-status decisions on the paired C and D3 validation reads."""

import argparse
import os
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from cohort import (
    ARCHIVE,
    CLASSES,
    FILE,
    FLAGS,
    LABEL,
    NT,
    PRED,
    PROJECT,
    check,
    local_files,
    local_roots,
    read_json,
    sha,
    table,
)
from measures import measure, save_table
from run import write_json

from holypoly.core.config import ConfigError
from holypoly.training.v5b_sampling import fingerprint

HERE = Path(__file__).resolve().parent
MODELS = (("C", 5), ("D3", 4), ("D3", 5))


def smoke_rows(frame, batch_size):
    """Take one intact original validation batch per nominal value, in order."""
    indices = []
    for nt in sorted(frame[NT].unique()):
        matches = np.flatnonzero(frame[NT].to_numpy() == nt)
        middle = matches[len(matches) // 2]
        start = middle // batch_size * batch_size
        indices.extend(range(start, min(start + batch_size, len(frame))))
    return frame.iloc[sorted(set(indices))].copy()


def add_predictions(frame, source, tag):
    """Attach the archived regression and status only for identical validation rows."""
    pred = table(source)
    check(
        pred.index.equals(frame.index)
        and all(
            pred[k].eq(frame[k]).all()
            for k in (
                NT,
                FILE,
                "split",
                "label_source",
                "quality_tier",
                "speed_reliability",
            )
        )
        and pred.shared_status.isin(CLASSES).all()
        and np.isfinite(pred[PRED]).all(),
        f"mismatched predictions {tag}",
    )
    frame[tag] = pred[PRED]
    frame[tag + "_status"] = pred.shared_status
    return sha(source)


def prepare(args, *, c_only=False):
    """Check validation order, paired settings and paths without loading weights."""
    paths, work, data = local_roots(args.config)
    results = (work / paths.results_dir).resolve(strict=True)
    root = results / "training_evaluation"
    for item in (args.prefix, args.name):
        check(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", item), "bad run name")
    summaries = {}
    for arm in ("C",) if c_only else ("C", "D3"):
        name = f"{args.prefix}-{arm}"
        summary = read_json(root / name / "run_summary.json")
        cfg = summary["joint_config"]
        study = cfg["v5b"]
        check(
            summary["run_id"] == name
            and summary["status"] == "complete"
            and not summary["smoke"]
            and not summary["test_evaluated"]
            and summary["completed_epoch"] == 5
            and study["arm"] == "C"
            and study["ablation"] == arm
            and study["validation_only"]
            and study["schedule_epochs"] == [4, 5],
            f"unexpected continuation {name}",
        )
        summaries[arm] = summary
    first = summaries["C"]
    cfg = first["joint_config"]
    study = cfg["v5b"]
    if not c_only:
        second = summaries["D3"]
        check(
            second["joint_config"]
            == dict(
                cfg,
                v5b=dict(study, ablation="D3"),
                encoder_learning_rate=second["joint_config"]["encoder_learning_rate"],
            )
            and first["loss_config"] == second["loss_config"]
            and first["pod5_root"] == second["pod5_root"],
            "incompatible C and D3 schedules or inputs",
        )
    raw = (paths.resolve_pod5_root() or Path(first["pod5_root"])).resolve(strict=True)
    out = results / "v5b_status_diagnostic" / args.name
    check(
        raw.is_dir()
        and out == out.resolve()
        and out.is_relative_to(work)
        and not any(out.is_relative_to(p) for p in (raw, data, PROJECT))
        and not out.exists()
        and not out.is_symlink(),
        f"unsafe or existing destination {out}",
    )
    quality = root / "v5a_epoch15_validation"
    ref = read_json(quality / "analysis.json")
    hashes = {
        "provenance": sha(args.archive / "provenance.json"),
        "validation": sha(args.archive / "validation.tsv"),
        "quality_join": sha(quality / "validation_join.tsv"),
    }
    check(
        hashes["provenance"] == study["inputs"]["provenance"]
        and hashes["validation"] == ref["source_hashes"]["validation.tsv"]
        and hashes["quality_join"] == ref["sha256"]["validation_join.tsv"],
        "changed validation archive",
    )
    meta = local_files(read_json(args.archive / "provenance.json"), first, work, data)
    frame = table(args.archive / "validation.tsv")
    check(
        frame.split.eq("validation").all()
        and frame.label_source.eq(LABEL).all()
        and frame[NT].ge(0).all()
        and frame.prediction_status.eq("ok").all()
        and fingerprint(frame.index) == study["validation_sha256"]["length"]
        and len(frame) == study["validation_counts"]["length"]
        and cfg["length_manifest_sha256"] == meta["sha256"]["length_manifest"]
        and cfg["model_config_sha256"] == meta["sha256"]["model_config"],
        "invalid validation cohort",
    )
    quality_rows = table(quality / "validation_join.tsv").loc[frame.index]
    check(quality_rows.split.eq("validation").all(), "wrong quality split")
    frame = frame.join(quality_rows[[*FLAGS, "matching_spans"]])
    jobs = {}
    for arm, epoch in MODELS:
        if arm not in summaries:
            continue
        tag = f"{arm}_e{epoch}"
        run = summaries[arm]["run_id"]
        source = root / run / f"validation_{epoch:04d}.tsv"
        hashes[tag] = add_predictions(frame, source, tag)
        path = work / paths.models_dir / run / f"heads.epoch_{epoch:04d}.pt"
        check(
            path.is_file()
            and path.resolve() == path
            and path.is_relative_to(work)
            and not any(path.is_relative_to(p) for p in (data, raw, PROJECT))
            and path.stat().st_size > 0,
            f"bad checkpoint {path}",
        )
        jobs[tag] = (epoch, path, summaries[arm])
    if not args.full:
        frame = smoke_rows(frame, cfg["length_batch_size"])
    plan = dict(
        mode="full" if args.full else "smoke",
        output=str(out),
        runs=[s["run_id"] for s in summaries.values()],
        models=list(jobs),
        selected=len(frame),
        order_sha256=fingerprint(frame.index),
        signal_mib=round(4 * frame.raw_signal_length.sum() / 2**20, 2),
        model_mib=round(
            (
                sum(job[1].stat().st_size for job in jobs.values())
                + Path(meta["files"]["bonito_weights"]).stat().st_size
            )
            / 2**20,
            2,
        ),
        thresholds=args.thresholds,
        tolerance_nt=10,
        seed=cfg["random_seed"],
        input_sha256=hashes,
        label_source=LABEL,
        pod5_root=str(raw),
    )
    return out, frame, jobs, meta, raw, plan


def compare(rows, thresholds):
    """Score saved regression and hypothetical zeroing without changing any labels."""
    nt = rows[NT]
    valid = rows.shared_status.ne("failure")
    called = rows.shared_status.eq("zero_nt")
    within = (rows.saved_nt - nt).abs().le(10) & valid
    policies = {"raw": pd.Series(False, index=rows.index), "argmax": called}
    policies.update({f"p>={t}": called & rows.prob_zero_nt.ge(t) for t in thresholds})
    result = []
    for policy, mask in policies.items():
        length = rows.saved_nt.mask(mask, 0.0).where(valid)
        diff = (length - nt).abs()
        hit = diff.le(10)
        for label, group in [("all", rows.index), *rows.groupby(NT).groups.items()]:
            pos = nt.loc[group].gt(0)
            zero = nt.loc[group].eq(0)
            ok = hit.loc[group]
            result.append(
                dict(
                    model=rows.model.iloc[0],
                    policy=policy,
                    nominal_length_nt=label,
                    n=len(group),
                    failures=int((~valid.loc[group]).sum()),
                    zero_n=int(zero.sum()),
                    zero_over_10=int((zero & length.loc[group].gt(10)).sum()),
                    zero_gained=int((zero & ok & ~within.loc[group]).sum()),
                    positive_n=int(pos.sum()),
                    positive_zeroed=int((pos & mask.loc[group]).sum()),
                    positive_lost=int((pos & ~ok & within.loc[group]).sum()),
                    positive_within_10=int((pos & ok).sum()),
                    within_10_pct=round(100 * ok.mean(), 3),
                    mean_abs_nt=round(diff.loc[group].mean(), 4),
                )
            )
    return pd.DataFrame(result)


def replay(out, frame, jobs, meta, raw, plan):
    """Load validation signals once and check each forward against training outputs."""
    import torch
    from frames import extract, load_examples, restore

    from holypoly.models.poly_heads import ReadStatus
    from holypoly.training.engine import require_single_cuda_device, set_random_seed

    device = torch.device("cuda:0")
    require_single_cuda_device(device)
    check(torch.cuda.device_count() == 1, "select exactly one GPU")
    check([x.name.lower() for x in ReadStatus] == CLASSES, "changed status order")
    set_random_seed(plan["seed"])
    for key in ("bonito_weights", "model_config"):
        check(sha(Path(meta["files"][key])) == meta["sha256"][key], f"bad {key}")
    details = {}
    tables = []
    model = examples = None
    for tag, (epoch, path, summary) in jobs.items():
        print("Restoring", tag, path)
        cfg = summary["joint_config"]
        # Both branches use sampling arm C. The full stored config checks ablation.
        model, info = restore(path, f"C{epoch}", summary, meta, model, device)
        check(
            info["global_step"] == epoch * cfg["v5b"]["draws_per_epoch"]["sequence"]
            and (epoch != 5 or info["sha256"] == summary["checkpoint_sha256"]),
            f"changed checkpoint {tag}",
        )
        if examples is None:
            examples = load_examples(frame, meta, raw, Path(summary["pod5_root"]), out)
        arrays = extract(model, examples, frame, cfg["length_batch_size"], device)
        arrays.update(
            read_id=frame.index.to_numpy(),
            offsets=np.r_[0, frame.valid_frames.to_numpy().cumsum()],
        )
        rows = measure(frame, tag, arrays, meta["head"], info["alpha"], 10, 0.01)
        rows["failure_reason"] = np.where(
            rows.status_failure, "shared_status_failure", ""
        )
        save_table(rows.reset_index(), out / f"{tag}.tsv")
        info["max_delta_nt"] = float(rows.prediction_delta_nt.abs().max())
        details[tag] = info
        tables.append(compare(rows, plan["thresholds"]))
    report = pd.concat(tables, ignore_index=True)
    total = report.nominal_length_nt.eq("all")
    save_table(report[total], out / "thresholds.tsv")
    save_table(report[~total], out / "by_length.tsv")
    print(report[total].to_string(index=False))
    return dict(
        models=details,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0),
    )


def main():
    """Print a read-only plan unless explicitly asked for single-GPU replay."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", type=Path, default=Path("configs/local.yaml"))
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--prefix", default="v5b-extend-20261219T150416Z")
    parser.add_argument("--name")
    parser.add_argument(
        "--thresholds",
        nargs="+",
        type=float,
        default=[0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999],
    )
    scale = parser.add_mutually_exclusive_group()
    scale.add_argument("--smoke", action="store_true")
    scale.add_argument("--full", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()
    check(all(0 <= t <= 1 for t in args.thresholds), "expected probabilities")
    start = datetime.now(UTC)
    if not args.name:
        args.name = ("full" if args.full else "smoke") + start.strftime(
            "-%Y%m%dT%H%M%SZ"
        )
    out, frame, jobs, meta, raw, plan = prepare(args)
    for key in ("mode", "models", "selected", "signal_mib", "model_mib", "output"):
        print(key, plan[key])
    if not args.run:
        print("Dry run complete. No signals, weights, GPU or output opened.")
        return
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    check(re.fullmatch("[0-9]+", gpu), "set GPU_ID to one physical GPU")
    out.mkdir(parents=True, exist_ok=False)
    for key in (
        "TMPDIR",
        "XDG_CACHE_HOME",
        "TORCH_HOME",
        "CUDA_CACHE_PATH",
        "TRITON_CACHE_DIR",
        "TORCH_EXTENSIONS_DIR",
        "TORCHINDUCTOR_CACHE_DIR",
        "NUMBA_CACHE_DIR",
    ):
        folder = out / "cache" / key
        folder.mkdir(parents=True)
        os.environ[key] = str(folder)
    try:
        plan.update(
            command=sys.argv,
            started=start.isoformat(),
            physical_gpu=gpu,
            python=sys.version,
            manifest_schema=meta["manifest_schema"],
            source_sha256=meta["sha256"],
            config=str(args.config),
            model_config=meta["head"],
            model_source=meta["files"]["model_config"],
            coordinates="raw samples, 0-based half-open",
            manifest=meta["files"]["length_manifest"],
            validation_only=True,
            git=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            bonito=subprocess.check_output(
                ["git", "-C", "src/bonito", "rev-parse", "HEAD"], text=True
            ).strip(),
            code_sha256={p.name: sha(p) for p in (Path(__file__), HERE / "run.sh")},
        )
        write_json(out / "plan.json", plan)
        info = replay(out, frame, jobs, meta, raw, plan)
        write_json(
            out / "complete.json",
            dict(
                status="complete",
                finished=datetime.now(UTC).isoformat(),
                **info,
                sha256={p.name: sha(p) for p in out.iterdir() if p.is_file()},
            ),
        )
        print("Completed", out / "thresholds.tsv")
    except Exception as exc:
        write_json(
            out / "failure.json", dict(status="failure", failure_reason=str(exc))
        )
        raise


if __name__ == "__main__":
    try:
        main()
    except ConfigError as exc:
        raise SystemExit(str(exc)) from None

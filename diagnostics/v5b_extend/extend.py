"""Continue paired C and D3 checkpoints through epochs four and five."""

import argparse
import json
import os
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

import torch

from diagnostics.v5b_d1 import train as driver
from holypoly.core.config import load_config
from holypoly.datasets.prepare_sequence import sha256
from holypoly.training.run_validation import git_commit

check = driver.check
read = driver.read
EPOCHS = (4, 5)


def check_pair(c, d3, gate):
    """Allow exactly the D3 rate change on the C2 cohort."""
    joint = c["joint_config"]
    plan = dict(joint["v5b"])
    plan.pop("study_budget", None)
    plan.update(ablation="D3", schedule_epoch=3, order_sha256=plan["order_sha256"][2:3])
    check(
        d3["status"] == "complete"
        and not d3["smoke"]
        and d3["frozen_verified"]
        and d3["encoder_tensors_updated"] > 0
        and not d3["test_evaluated"]
        and d3["branch_origin"]["parent_run_id"] == c["run_id"]
        and d3["branch_origin"]["sha256"] == gate["models"]["C2"]["sha256"]
        and d3["joint_config"] == dict(joint, encoder_learning_rate=1e-6, v5b=plan)
        and d3["loss_config"] == c["loss_config"]
        and d3["pod5_root"] == c["pod5_root"],
        "D3 is not the paired full C2 branch",
    )


def inspect_parent(parent, name, digest, work, data, raw):
    """Check the archived optimizer, run metadata and identity before either job."""
    checkpoint = work / "models" / name / "heads.epoch_0003.pt"
    check(
        checkpoint.resolve(strict=True) == checkpoint
        and not any(checkpoint.is_relative_to(p) for p in (data, raw, driver.PROJECT))
        and parent["run_id"] == name
        and parent["completed_epoch"] == 3
        and sha256(checkpoint) == digest,
        f"invalid parent checkpoint: {name}",
    )
    meta = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    cfg = parent["joint_config"]
    opt = meta["optimizer_state_dict"]
    groups = opt["param_groups"]
    step = 3 * cfg["v5b"]["draws_per_epoch"]["sequence"]
    check(
        meta["epoch"] == 3
        and meta["global_step"] == step
        and meta["joint_config"] == cfg
        and meta["loss_config"] == parent["loss_config"]
        and meta["bonito_commit"] == git_commit(driver.PROJECT / "src/bonito")
        and meta["random_seed"] == meta["data_order_seed"] == cfg["random_seed"]
        and [(g["group_name"], g["lr"]) for g in groups]
        == [
            ("poly_heads", cfg["head_learning_rate"]),
            ("encoder_tail", cfg["encoder_learning_rate"]),
        ]
        and all(g["params"] for g in groups)
        and all(
            int(opt["state"][p]["step"]) == step for g in groups for p in g["params"]
        ),
        f"unexpected epoch 3 state: {name}",
    )
    return dict(
        parent_run_id=name,
        checkpoint=str(checkpoint),
        sha256=digest,
        epoch=3,
        global_step=step,
        parent_git_commit=meta["git_commit"],
    )


def schedules(study):
    """Build both future orders from the original C pools, epoch numbers and seed."""
    study.epochs = EPOCHS[-1]
    result = {}
    for epoch in EPOCHS:
        study._generate("C", epoch)
        result[epoch] = study.audit()
    return result


def continuation(parent, arm, name, origin, audits, config, out, log):
    """Record the two new schedules without altering parent checkpoint metadata."""
    old = parent["joint_config"]
    plan = dict(old["v5b"])
    for k in ("schedule_epoch", "study_budget"):
        plan.pop(k, None)
    plan.update(
        ablation=arm,
        schedule_epochs=list(audits),
        order_sha256=[
            {k: v["index_sha256"] for k, v in a.items()} for a in audits.values()
        ],
    )
    return dict(
        started_utc=datetime.now(UTC).isoformat(),
        command=[sys.executable, *sys.argv],
        run_id=name,
        config=str(config),
        result_dir=str(out),
        log_dir=str(log),
        branch_origin=origin,
        joint_config=dict(old, v5b=plan),
        learning_rate_changes=parent.get("learning_rate_changes", []),
        input_pipeline=parent["input_pipeline"],
        loss_config=parent["loss_config"],
        smoke=False,
        test_evaluated=False,
        pod5_root=parent["pod5_root"],
        label_source="construct_nominal_weak_supervision",
        coordinates="raw sample [start,end)",
        limitations=parent["limitations"],
        git_commit=git_commit(driver.PROJECT),
        bonito_commit=git_commit(driver.PROJECT / "src/bonito"),
        python=sys.version,
        physical_gpu=os.environ["CUDA_VISIBLE_DEVICES"],
        code_sha256={
            p.name: sha256(p)
            for p in (
                Path(__file__),
                Path(__file__).with_name("run.sh"),
                Path(driver.__file__),
            )
        },
        logical_signal_gib=sum(
            v["raw_samples"] for a in audits.values() for v in a.values()
        )
        * 4
        / 2**30,
    )


def main():
    """Verify both starting points and run the selected continuations serially."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", type=Path, default=Path("configs/local.yaml"))
    parser.add_argument(
        "--dataset-dir", type=Path, default=Path("metadata/polyA2p5per-v5-a-70000")
    )
    parser.add_argument("--provenance", type=Path, default=driver.PROVENANCE)
    parser.add_argument("--parent", default="v5b-pilot-s20260923-C")
    parser.add_argument("--d3-parent", default="v5b-d3-20261219T123758Z")
    parser.add_argument("--gate-run", default="full-20260923-20261219T074142Z")
    parser.add_argument("--arm", choices=("both", "C", "D3"), default="both")
    parser.add_argument(
        "--prefix", default=datetime.now(UTC).strftime("v5b-extend-%Y%m%dT%H%M%SZ")
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    check(
        all(
            re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9._-]*", v)
            for v in (args.prefix, args.parent, args.d3_parent, args.gate_run)
        ),
        "invalid input or output name",
    )
    if args.run:
        check(
            re.fullmatch("[0-9]+", os.getenv("CUDA_VISIBLE_DEVICES", "")),
            "choose one GPU_ID",
        )
    paths = load_config(args.config).paths
    work = paths.work_root.resolve(strict=True)
    data = paths.data_root.resolve(strict=True)
    results = work / "results/training_evaluation"
    c = read(results / args.parent / "run_summary.json")
    raw = Path(c["pod5_root"]).resolve(strict=True)
    gate = read(work / "results/v5b_gate_diagnostic" / args.gate_run / "complete.json")
    cfg = c["joint_config"]
    check(
        gate["status"] == "complete"
        and cfg["v5b"]["arm"] == "C"
        and cfg["v5b"]["validation_only"]
        and not cfg["v5b"]["smoke_steps"]
        and cfg["unfreeze_last_layers"] == 1
        and cfg["encoder_learning_rate"] == 1e-5,
        "invalid C reference",
    )
    arms = ("C", "D3") if args.arm == "both" else (args.arm,)
    jobs = {}
    for arm in arms:
        if arm == "C":
            parent, source, digest = c, args.parent, gate["models"]["C3"]["sha256"]
        else:
            source = args.d3_parent
            parent = read(results / source / "run_summary.json")
            check_pair(c, parent, gate)
            digest = parent["checkpoint_sha256"]
        origin = inspect_parent(parent, source, digest, work, data, raw)
        name = f"{args.prefix}-{arm}"
        out, log = results / name, work / "logs" / name
        for path in (out, log, work / "models" / name, work / "cache" / name):
            check(
                path.resolve() == path
                and not path.exists()
                and not path.is_symlink()
                and path.is_relative_to(work)
                and not any(
                    path.is_relative_to(p) for p in (data, raw, driver.PROJECT)
                ),
                f"unsafe or existing destination: {path}",
            )
        jobs[arm] = (parent, name, origin, out, log)
        print(
            json.dumps(
                dict(
                    arm=arm,
                    from_run=source,
                    start=origin["global_step"],
                    end=EPOCHS[-1] * cfg["v5b"]["draws_per_epoch"]["sequence"],
                    encoder_lr=parent["joint_config"]["encoder_learning_rate"],
                    output=str(out),
                    progress=str(log / "progress.log"),
                )
            )
        )
    if not args.run:
        print("Checkpoints verified. No GPU, manifests, or signals loaded.")
        return
    args.smoke = False
    args.run_id = jobs[arms[0]][1]
    study, verified, _, _ = driver.prepare_c(args, work, data, results / args.run_id)
    check(verified == c, "C reference changed")
    audits = schedules(study)
    for arm, (parent, name, origin, out, log) in jobs.items():
        check(
            sha256(Path(origin["checkpoint"])) == origin["sha256"],
            "parent changed after preflight",
        )
        summary = continuation(parent, arm, name, origin, audits, args.config, out, log)
        summary["manifest_schema_version"] = driver.single_manifest_version(
            study.records
        )
        print(f"Starting {arm} epochs 4 and 5. Progress in {log / 'progress.log'}")
        driver.launch(study, parent, summary, out, work, data, log, audits)


if __name__ == "__main__":
    main()

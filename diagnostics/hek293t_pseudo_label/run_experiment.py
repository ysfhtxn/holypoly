"""Bounded paired pseudo-label experiment; all real outputs stay in work_root."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import statistics
import subprocess
import time
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import toml
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from holypoly.core.config import load_config
from holypoly.models.joint_model import JointHolypolyModel, create_joint_optimizer
from holypoly.models.model import head_config_from_checkpoint, load_bonito_v5_model
from holypoly.training.data import (
    ManifestLabelStatus,
    ManifestPolyType,
    ManifestSplit,
    ManifestSupervisionMode,
    Pod5SignalReader,
    PolyTrainingDataset,
    PolyTrainingRecord,
    collate_poly_training_examples,
    load_training_manifest,
)
from holypoly.training.engine import (
    CheckpointContext,
    _batch_to_device,
    require_single_cuda_device,
    save_checkpoint,
    set_random_seed,
)
from holypoly.training.evaluate import predict_reads
from holypoly.training.joint_engine import reference_crf_loss, sequence_scores
from holypoly.training.losses import PolyAuxiliaryLoss, PolyLossWeights
from holypoly.training.sequence_data import SequenceDataset, load_sequence_manifest

LIMITATIONS = (
    "Model-selected candidates, not independently verified <5 nt or true zero. "
    "Previous 100-read audit confirmed zero reliable negatives, 14 suspect and "
    "86 unresolved; substantial A-rich calls and stable signal may indicate "
    "existing underestimation. Experimental zero_nt/0 targets do not redefine "
    "official labels. No reliable 1-4 nt controls; cannot validate a 5 nt boundary."
)


def table(path: Path) -> list[dict]:
    """Read existing bounded metadata, never signal or BAM."""
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def digest(path: Path) -> str:
    """Hash metadata or the explicitly selected checkpoint."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path: Path, value: dict) -> None:
    """Create an immutable experiment record, refusing overwrites."""
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def write_table(path: Path, rows: list[dict]) -> None:
    """Create a small TSV while preserving all input columns."""
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def select_candidates(rows: list[dict], excluded: set[str], seed: int) -> list[dict]:
    """Uniform fixed-seed sampling of finite successful predictions below 5 nt."""
    if len({row["read_id"] for row in rows}) != len(rows):
        raise ValueError("duplicate prediction read IDs")
    eligible = []
    for row in rows:
        if row["status"] != "candidate_predicted" or not row["predicted_length_nt"]:
            continue
        value = float(row["predicted_length_nt"])
        if math.isfinite(value) and 0 <= value < 5 and row["read_id"] not in excluded:
            eligible.append(row)
    return random.Random(seed).sample(
        sorted(eligible, key=lambda row: row["read_id"]), min(200, len(eligible))
    )


def select_original(rows: list[dict], seed: int) -> list[dict]:
    """Sample 200 train reads per nominal group, retaining original split/labels."""
    groups = defaultdict(list)
    for row in rows:
        if row["split"] == "train":
            groups[float(row["nominal_length_nt"])].append(row)
    if len(groups) != 7 or any(len(group) < 200 for group in groups.values()):
        raise ValueError("expected seven original train groups with >=200 reads")
    rng = random.Random(seed)
    return [
        row
        for length in sorted(groups)
        for row in rng.sample(sorted(groups[length], key=lambda r: r["read_id"]), 200)
    ]


def pseudo_record(row: dict) -> PolyTrainingRecord:
    """Build an experiment-only record, keeping nominal/observed length unknown.

    Raw half-open candidate coordinates and 12000-sample padding reproduce the
    source inference input. This record is not passed off as a v4 construct row.
    """
    start, end, raw = (
        int(row[key]) for key in ("start_sample", "end_sample", "raw_signal_length")
    )
    if not 0 <= start < end <= raw or end - start > 12000:
        raise ValueError("invalid pseudo candidate raw-sample interval")
    return PolyTrainingRecord(
        read_id=row["read_id"],
        pod5_path=Path(row["pod5_path"]),
        pod5_file_id=Path(row["pod5_path"]).name,
        split=ManifestSplit.TRAIN,
        orientation="unknown",
        raw_signal_length=raw,
        chunk_start_sample=start,
        chunk_end_sample=end,
        poly_start_sample=None,
        poly_end_sample=None,
        poly_type=ManifestPolyType.NONE,
        true_length_nt=0.0,
        label_status=ManifestLabelStatus.ZERO_NT,
        poly_is_complete=None,
        failure_reason="",
        manifest_version="experiment-model-pseudo-label-v1",
        label_source="model_pseudo_label",
        model_input_samples=12000,
        supervision_mode=ManifestSupervisionMode.FULL,
        selection_reason="source_prediction_lt5_experimental_zero_target",
    )


def collate(examples):
    """Enable weak status but ignore location for both real and pseudo examples."""
    batch = collate_poly_training_examples(examples, supervise_status=True)
    return replace(
        batch, location_targets=torch.full_like(batch.location_targets, -100)
    )


def pseudo_scale(pseudo_count: int, original_count: int) -> float:
    """Give each pseudo read 0.1 times the gradient weight of an original read."""
    if original_count < 1 or pseudo_count < 0:
        raise ValueError("invalid batch counts")
    return 0.1 * pseudo_count / original_count


def metrics(rows: list[dict]) -> dict:
    """Report status and ungated regression agreement with nominal weak labels."""
    ok = [row for row in rows if row["prediction_status"] == "ok"]
    groups = defaultdict(list)
    for row in ok:
        groups[float(row["nominal_length_nt"])].append(row)
    result = {
        "input_reads": len(rows),
        "successful": len(ok),
        "failed": len(rows) - len(ok),
        "by_nominal_length_nt": {},
    }
    for length, group in sorted(groups.items()):
        errors = [float(row["regression_length_nt"]) - length for row in group]
        result["by_nominal_length_nt"][str(int(length))] = {
            "n": len(group),
            "shared_zero_nt_count": sum(r["shared_status"] == "zero_nt" for r in group),
            "shared_zero_nt_fraction": sum(
                r["shared_status"] == "zero_nt" for r in group
            )
            / len(group),
            "regression_lt5_fraction": sum(
                float(r["regression_length_nt"]) < 5 for r in group
            )
            / len(group),
            "mean_prediction_nt": length + statistics.mean(errors),
            "nominal_bias_nt": statistics.mean(errors),
            "nominal_mean_absolute_deviation_nt": statistics.mean(map(abs, errors)),
            "under_nominal_by_gt10_fraction": sum(e < -10 for e in errors) / len(group),
            "within_5_nt_nominal_fraction": sum(abs(e) <= 5 for e in errors)
            / len(group),
            "within_10_nt_nominal_fraction": sum(abs(e) <= 10 for e in errors)
            / len(group),
        }
    result["nominal_mean_absolute_deviation_nt"] = statistics.mean(
        abs(float(r["regression_length_nt"]) - float(r["nominal_length_nt"]))
        for r in ok
    )
    return result


def prepare(args, config, output: Path) -> dict:
    """Audit historical split metadata and make immutable paired input subsets."""
    source = args.source_results.resolve(strict=True)
    summary_path = source / "prediction/summary.json"
    source_summary = json.loads(summary_path.read_text())
    joint = source_summary["joint_config"]
    manifest, sequence = (
        Path(joint["length_manifest"]),
        Path(joint["sequence_manifest"]),
    )
    if (
        digest(manifest) != joint["length_manifest_sha256"]
        or digest(sequence) != joint["sequence_manifest_sha256"]
    ):
        raise ValueError("source training manifests changed")
    history = sorted(
        p
        for p in (config.paths.work_root / "metadata").rglob("*.tsv")
        if "manifest" in p.name or p.name.startswith("milestone")
    )
    excluded, audit = set(), []
    for path in history:
        count = 0
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                if row.get("split") in {"validation", "test", "val", "valid"}:
                    excluded.add(row["read_id"])
                    count += 1
        audit.append(
            {
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": digest(path),
                "heldout_rows": count,
            }
        )
    original = table(manifest)
    train = select_original(original, args.seed)
    validation = [r for r in original if r["split"] == "validation"]
    predictions_path = source / "prediction/predictions.tsv"
    predictions = table(predictions_path)
    pseudo = select_candidates(predictions, excluded, args.seed)
    if not pseudo or len(validation) != 3500:
        raise ValueError("no pseudo candidates or unexpected validation size")
    train_ids = {r["read_id"] for r in train}
    val_ids = {r["read_id"] for r in validation}
    pseudo_ids = {r["read_id"] for r in pseudo}
    if train_ids & val_ids or pseudo_ids & (train_ids | excluded):
        raise ValueError("read overlap in experiment")
    # Check metadata only; do not scan POD5 UUIDs or BAM.
    records = [pseudo_record(r) for r in pseudo]
    for record in records:
        if not record.pod5_path.is_file():
            raise FileNotFoundError(record.pod5_path)
    output.mkdir(parents=True, exist_ok=False)
    write_table(output / "original_manifest.tsv", train + validation)
    subset_ids = train_ids | val_ids
    subset_sha = digest(output / "original_manifest.tsv")
    seq_rows = [
        {**r, "source_manifest_sha256": subset_sha}
        for r in table(sequence)
        if r["read_id"] in subset_ids
    ]
    write_table(output / "sequence_manifest.tsv", seq_rows)
    write_table(
        output / "pseudo_candidates.tsv",
        [
            {
                **r,
                "label_source": "model_pseudo_label",
                "experimental_label_status": "zero_nt",
                "experimental_training_length_nt": 0,
                "pseudo_loss_weight": 0.1,
                "evidence_limitations": LIMITATIONS,
            }
            for r in pseudo
        ],
    )
    write_json(
        output / "historical_split_audit.json",
        {
            "files": audit,
            "excluded_unique_read_ids": len(excluded),
            "pseudo_overlap": 0,
        },
    )
    # Preserve the prior evidence conclusion, without altering the review.
    review = Path(__file__).resolve().parents[2] / args.review_report
    (output / "prior_review.md").write_text(review.read_text())
    plan = {
        "created_utc": datetime.now(UTC).isoformat(),
        "seed": args.seed,
        "source_results": str(source),
        "source_predictions_sha256": digest(predictions_path),
        "source_predictions_rows": len(predictions),
        "source_checkpoint": source_summary["checkpoint"],
        "source_checkpoint_sha256": source_summary["checkpoint_sha256"],
        "source_manifest": str(manifest),
        "source_manifest_sha256": digest(manifest),
        "source_sequence_manifest": str(sequence),
        "source_sequence_sha256": digest(sequence),
        "model_dir": source_summary["model_dir"],
        "source_joint_config": joint,
        "original_train": len(train),
        "validation": len(validation),
        "pseudo_train": len(pseudo),
        "original_train_by_nominal": dict(
            Counter(r["nominal_length_nt"] for r in train)
        ),
        "pseudo_status_counts": dict(Counter(r["model_status"] for r in pseudo)),
        "pseudo_source_raw_samples": sum(r.raw_signal_length for r in records),
        "test_signal_reads": 0,
        "pseudo_validation_reads": 0,
        "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "epochs": 1,
        "optimizer_reset_both_arms": True,
        "loss": "length Huber(delta=10) + shared status CE + 0.1 native CTC-CRF",
        "pseudo_weight_formula": (
            "0.1 * pseudo_batch_n / original_batch_n * mean(pseudo_length+status)"
        ),
        "basecalling": (
            "same original reference-head stream; no HEK293T sequence truth invented"
        ),
        "limitations": LIMITATIONS,
        "prior_review_sha256": digest(review),
        "input_fingerprints": {
            str(p): digest(p)
            for p in (
                output / "original_manifest.tsv",
                output / "sequence_manifest.tsv",
                output / "pseudo_candidates.tsv",
            )
        },
    }
    write_json(output / "plan.json", plan)
    return plan


def run_arm(name: str, args, config, output: Path, plan: dict) -> dict:
    """Train one paired arm for one pass, keeping original updates identical."""
    arm = output / name
    arm.mkdir(exist_ok=False)
    device = torch.device("cuda:0")
    set_random_seed(plan["seed"])
    payload = torch.load(
        plan["source_checkpoint"], map_location="cpu", weights_only=False
    )
    if (
        payload["joint_config"]["length_manifest_sha256"]
        != plan["source_manifest_sha256"]
    ):
        raise ValueError("checkpoint training split provenance mismatch")
    model_config = toml.load(Path(plan["model_dir"]) / "config.toml")
    if model_config != payload["model_config"]:
        raise ValueError("Bonito model configuration differs from checkpoint")
    model = JointHolypolyModel(
        load_bonito_v5_model(Path(plan["model_dir"]), device=str(device)),
        unfreeze_last_layers=1,
        **head_config_from_checkpoint(payload),
    ).to(device)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    del payload
    optimizer = create_joint_optimizer(
        model, head_learning_rate=0.001, encoder_learning_rate=1e-5, weight_decay=0
    )
    weights = PolyLossWeights(lambda_location=0, length_loss="huber", huber_delta_nt=10)
    criterion = PolyAuxiliaryLoss(weights)
    records = load_training_manifest(output / "original_manifest.tsv")
    sequence_records = load_sequence_manifest(
        output / "sequence_manifest.tsv",
        records,
        source_manifest_sha256=digest(output / "original_manifest.tsv"),
        data_root=config.paths.data_root.resolve(),
    )
    pseudo_records = [pseudo_record(r) for r in table(output / "pseudo_candidates.tsv")]
    standard = model_config["standardisation"]
    started = time.monotonic()
    train_order, sequence_order, pseudo_order = [], [], []
    totals = Counter()
    with Pod5SignalReader(
        signal_shift=float(standard["mean"]),
        signal_scale=float(standard["stdev"]),
        max_open_files=8,
    ) as reader:
        train = PolyTrainingDataset(records, reader, split=ManifestSplit.TRAIN)
        val = PolyTrainingDataset(records, reader, split=ManifestSplit.VALIDATION)
        pseudo = PolyTrainingDataset(pseudo_records, reader)
        sequence = SequenceDataset(sequence_records, reader, split=ManifestSplit.TRAIN)
        loader = DataLoader(
            train,
            batch_size=plan["batch_size"],
            shuffle=True,
            generator=torch.Generator().manual_seed(plan["seed"]),
            collate_fn=collate,
        )
        seq_order = torch.randperm(
            len(sequence), generator=torch.Generator().manual_seed(plan["seed"])
        ).tolist()
        pseudo_indices = torch.randperm(
            len(pseudo), generator=torch.Generator().manual_seed(plan["seed"])
        ).tolist()
        # Every pseudo read exactly once, spread across the same original updates.
        scheduled = defaultdict(list)
        for index, pseudo_index in enumerate(pseudo_indices):
            scheduled[index * len(loader) // len(pseudo_indices)].append(pseudo_index)
        if name == "baseline":
            rows = predict_reads(
                model,
                val,
                device=device,
                batch_size=plan["eval_batch_size"],
                show_progress=True,
            )
            write_table(output / "initial_validation_predictions.tsv", rows)
            write_json(output / "initial_validation_metrics.json", metrics(rows))
        model.train()
        torch.cuda.reset_peak_memory_stats()
        with (arm / "updates.jsonl").open("x") as log:
            for step, cpu_batch in enumerate(tqdm(loader, desc=name, unit="update")):
                optimizer.zero_grad(set_to_none=True)
                batch = _batch_to_device(cpu_batch, device)
                output_model = model(batch.signal, batch.raw_padding_mask)
                loss = criterion(
                    output_model,
                    batch.location_targets,
                    batch.true_length_nt,
                    batch.status_targets,
                )
                if not torch.isfinite(loss["total_loss"]):
                    raise ValueError("nonfinite original loss")
                loss["total_loss"].backward()
                values = {
                    k: float(loss[k].detach()) for k in ("length_loss", "status_loss")
                }
                del output_model, loss
                example = sequence[seq_order[step % len(seq_order)]]
                crf = reference_crf_loss(
                    model, sequence_scores(model, example, device), example, device
                )
                (0.1 * crf).backward()
                values["basecalling_loss"] = float(crf.detach())
                del crf
                sequence_order.append(example.record.read_id)
                train_order.extend(batch.read_ids)
                if name == "pseudo" and step in scheduled:
                    pseudo_batch = _batch_to_device(
                        collate([pseudo[i] for i in scheduled[step]]), device
                    )
                    out_pseudo = model(
                        pseudo_batch.signal, pseudo_batch.raw_padding_mask
                    )
                    loss_pseudo = criterion(
                        out_pseudo,
                        pseudo_batch.location_targets,
                        pseudo_batch.true_length_nt,
                        pseudo_batch.status_targets,
                    )
                    scale = pseudo_scale(
                        len(pseudo_batch.read_ids), len(batch.read_ids)
                    )
                    value = scale * loss_pseudo["total_loss"]
                    if not torch.isfinite(value):
                        raise ValueError("nonfinite pseudo loss")
                    value.backward()
                    values["weighted_pseudo_loss"] = float(value.detach())
                    pseudo_order.extend(pseudo_batch.read_ids)
                    del out_pseudo, loss_pseudo, value, pseudo_batch
                torch.nn.utils.clip_grad_norm_(
                    list(model.trainable_parameters()), 2, error_if_nonfinite=True
                )
                optimizer.step()
                log.write(json.dumps({"step": step + 1, **values}) + "\n")
                log.flush()
                totals.update(values)
        train_summary = {
            "updates": len(loader),
            "original_examples": len(train_order),
            "pseudo_examples": len(pseudo_order),
            "pseudo_unique": len(set(pseudo_order)),
            "train_order_sha256": hashlib.sha256(
                "\n".join(train_order).encode()
            ).hexdigest(),
            "sequence_order_sha256": hashlib.sha256(
                "\n".join(sequence_order).encode()
            ).hexdigest(),
            "pseudo_order_sha256": hashlib.sha256(
                "\n".join(pseudo_order).encode()
            ).hexdigest(),
            "mean_loss_per_update": {k: v / len(loader) for k, v in totals.items()},
            "peak_allocated_gpu_bytes": torch.cuda.max_memory_allocated(),
            "elapsed_before_validation_seconds": time.monotonic() - started,
        }
        context = CheckpointContext(
            random_seed=plan["seed"],
            bonito_commit=git_commit(Path("src/bonito")),
            git_commit=git_commit(Path(".")),
            model_config=model_config,
            manifest_schema_version="paired-experiment-v1",
            loss_weights=weights,
            data_order_seed=plan["seed"],
            joint_config={**plan, "arm": name, "train_summary": train_summary},
        )
        save_checkpoint(
            arm / "heads.epoch_0001.pt",
            model=model,
            optimizer=optimizer,
            epoch=1,
            global_step=len(loader),
            context=context,
            data_root=config.paths.data_root,
            work_root=config.paths.work_root,
        )
        rows = predict_reads(
            model,
            val,
            device=device,
            batch_size=plan["eval_batch_size"],
            show_progress=True,
        )
        write_table(arm / "validation_predictions.tsv", rows)
        result = {
            **train_summary,
            "validation": metrics(rows),
            "elapsed_seconds": time.monotonic() - started,
        }
        write_json(arm / "summary.json", result)
    del model, optimizer
    torch.cuda.empty_cache()
    return result


def git_commit(path: Path) -> str:
    """Record the current parent/submodule commit without altering Git state."""
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()


def main() -> None:
    """Prepare once, then execute once on one explicitly selected physical GPU."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/local.yaml"))
    parser.add_argument("--source-results", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--review-report", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260923)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    work, data = config.paths.work_root.resolve(), config.paths.data_root.resolve()
    output = args.output_dir.resolve()
    source_raw = Path(
        json.loads((args.source_results / "prediction/summary.json").read_text())[
            "arguments"
        ]["pod5_dir"]
    ).resolve()
    if (
        not output.is_relative_to(work)
        or output == work
        or output.is_relative_to(data)
        or output.is_relative_to(source_raw)
    ):
        raise ValueError(
            "output must be a new external work-root directory outside raw data"
        )
    if min(args.batch_size, args.eval_batch_size) < 1 or args.seed < 0:
        raise ValueError("invalid seed or batch size")
    if not args.run:
        print(json.dumps(prepare(args, config, output), indent=2))
        return
    plan = json.loads((output / "plan.json").read_text())
    for path, expected in plan["input_fingerprints"].items():
        if digest(Path(path)) != expected:
            raise ValueError("prepared inputs changed")
    if digest(Path(plan["source_checkpoint"])) != plan["source_checkpoint_sha256"]:
        raise ValueError("source checkpoint changed")
    if not os.environ.get("CUDA_VISIBLE_DEVICES") or torch.cuda.device_count() != 1:
        raise ValueError("select exactly one GPU")
    require_single_cuda_device(torch.device("cuda:0"))
    for key in (
        "TORCHINDUCTOR_CACHE_DIR",
        "TRITON_CACHE_DIR",
        "TORCH_EXTENSIONS_DIR",
        "CUDA_CACHE_PATH",
    ):
        os.environ[key] = str(output / "cache" / key.lower())
    torch.set_num_threads(2)
    # Respect other active jobs by bounding this process's allocator to 2.4 GiB.
    torch.cuda.set_per_process_memory_fraction(0.24)
    write_json(
        output / "execution.json",
        {
            "started_utc": datetime.now(UTC).isoformat(),
            "gpu": torch.cuda.get_device_name(0),
            "physical_gpu": os.environ["CUDA_VISIBLE_DEVICES"],
            "pytorch": torch.__version__,
            "cuda": torch.version.cuda,
            "git_commit": git_commit(Path(".")),
            "bonito_commit": git_commit(Path("src/bonito")),
            "script_sha256": digest(Path(__file__)),
            "command": __import__("sys").argv,
        },
    )
    baseline = run_arm("baseline", args, config, output, plan)
    pseudo = run_arm("pseudo", args, config, output, plan)
    for key in (
        "train_order_sha256",
        "sequence_order_sha256",
        "updates",
        "original_examples",
    ):
        if baseline[key] != pseudo[key]:
            raise ValueError(f"paired original training differs: {key}")
    write_json(
        output / "comparison.json",
        {
            "baseline": baseline,
            "pseudo": pseudo,
            "paired_orders_identical": True,
            "test_used": False,
            "limitations": LIMITATIONS,
            "finished_utc": datetime.now(UTC).isoformat(),
        },
    )


if __name__ == "__main__":
    main()

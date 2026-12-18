"""Bounded real-read experiment with explicit execution and a preflight default."""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import toml
import torch
from experiment import (
    BIN_SAMPLES,
    RegionHead,
    collate,
    digest,
    extract_features,
    longest_interval,
    masking_windows,
    output_path,
    save_json,
    save_table,
    select_cohort,
    weak_loss,
)


def metrics(rows: list[dict]) -> dict:
    """Describe deviations from construction-level weak labels, never true accuracy."""
    errors = np.array(
        [row["predicted_length_nt"] - row["training_length_nt"] for row in rows]
    )
    zero = [row for row in rows if row["training_length_nt"] == 0]
    twenty = [row for row in rows if row["training_length_nt"] == 20]
    return {
        "reads": len(rows),
        "mean_absolute_nominal_deviation_nt": float(np.abs(errors).mean()),
        "bias_vs_nominal_nt": float(errors.mean()),
        "within_10_nominal_fraction": float((np.abs(errors) <= 10).mean()),
        "zero_nt_recall_vs_weak_labels": sum(
            row["model_status"] == "zero_nt" for row in zero
        )
        / len(zero)
        if zero
        else None,
        "20nt_called_zero_fraction": sum(
            row["model_status"] == "zero_nt" for row in twenty
        )
        / len(twenty)
        if twenty
        else None,
    }


def infer(head: RegionHead, item: dict, device: torch.device) -> dict:
    """Predict from complete-read cached features; labels only go to reporting."""
    head.eval()
    features, widths, mask, _ = collate([item], device)
    with torch.no_grad():
        result = head(features, widths, mask)
    return {key: value[0].detach().cpu() for key, value in result.items()}


def train_head(
    items: list[dict],
    channels: int,
    device: torch.device,
    seed: int,
    epochs: int,
    gated: bool,
    output: Path,
) -> RegionHead:
    """Fit only the tiny head for fixed epochs; validation never selects a model."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    head = RegionHead(channels, gated=gated).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.0)
    n_positive = sum(item["training_length_nt"] > 0 for item in items)
    pos_weight = (len(items) - n_positive) / n_positive
    if not 0 < pos_weight < float("inf"):
        raise ValueError("need both zero and positive training labels")
    history = []
    generator = torch.Generator().manual_seed(seed)
    for epoch in range(1, epochs + 1):
        head.train()
        order = torch.randperm(len(items), generator=generator).tolist()
        totals = Counter()
        for start in range(0, len(items), 16):
            batch = [items[index] for index in order[start : start + 16]]
            features, widths, mask, targets = collate(batch, device)
            optimizer.zero_grad(set_to_none=True)
            losses = weak_loss(
                head(features, widths, mask),
                targets,
                widths,
                mask,
                gated=gated,
                pos_weight=pos_weight,
            )
            if not torch.isfinite(losses["total"]):
                raise ValueError("nonfinite head training loss")
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
            optimizer.step()
            for key, value in losses.items():
                totals[key] += float(value.detach()) * len(batch)
        history.append(
            {
                "epoch": epoch,
                **{key: value / len(items) for key, value in totals.items()},
            }
        )
        if epoch == 1 or epoch % 20 == 0 or epoch == epochs:
            print(f"{output.name} epoch {epoch}/{epochs}: {history[-1]}", flush=True)
    output.mkdir()
    save_table(output / "history.tsv", history)
    torch.save(
        {
            "schema": "signal-weak-localization-v1",
            "model_state_dict": head.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epochs,
            "global_step": epochs * ((len(items) + 15) // 16),
            "random_seed": seed,
            "gated": gated,
            "channels": channels,
            "bin_samples": BIN_SAMPLES,
            "loss": {
                "length": "huber",
                "delta_nt": 10,
                "status": "balanced_binary_ce",
                "pos_weight": pos_weight,
                "sparsity": 0.02 if gated else 0,
                "tv": 0.1 if gated else 0,
            },
            "label_source": "unchanged_manifest_weak_labels",
            "localization_targets_used": False,
            "plan_sha256": digest(output.parent / "plan.json"),
        },
        output / "head.last.pt",
    )
    return head


def evaluate(
    head: RegionHead, validation: list[dict], device: torch.device, name: str, seed: int
) -> tuple[list[dict], list[dict]]:
    """Retain every validation read; status never rewrites the raw regression."""
    rows, gates = [], []
    for item in validation:
        result = infer(head, item, device)
        start, end = longest_interval(result["gate"], item["widths"])
        probability = float(result["status"].sigmoid())
        rows.append(
            {
                "model": name,
                "seed": seed,
                "read_id": item["read_id"],
                "training_length_nt": item["training_length_nt"],
                "label_source": item["label_source"],
                "predicted_length_nt": float(result["length"]),
                "model_status": "poly_present" if probability >= 0.5 else "zero_nt",
                "poly_present_probability": probability,
                "start_sample": "" if start is None else start,
                "end_sample": "" if end is None else end,
                "gate_mean": float(
                    (result["gate"] * item["widths"]).sum() / item["widths"].sum()
                ),
                "gate_ge_half_fraction": float(
                    ((result["gate"] >= 0.5) * item["widths"]).sum()
                    / item["widths"].sum()
                ),
                "status": "predicted",
                "failure_reason": "",
                "poly_is_complete": "unknown",
            }
        )
        if name == "weak_region":
            gates.extend(
                {
                    "seed": seed,
                    "read_id": item["read_id"],
                    "training_length_nt": item["training_length_nt"],
                    "start_sample": index * BIN_SAMPLES,
                    "end_sample": index * BIN_SAMPLES + int(width),
                    "gate": float(value),
                }
                for index, (width, value) in enumerate(
                    zip(item["widths"], result["gate"], strict=True)
                )
            )
    return rows, gates


def perturbation_tests(
    head: RegionHead,
    validation: list[dict],
    encoder: torch.nn.Module,
    reader: object,
    device: torch.device,
    seed: int,
) -> tuple[list[dict], list[dict]]:
    """Re-encode equal-width raw occlusions and shifted tiles on 2 reads/group."""
    occlusions, stability = [], []
    counts = Counter()
    for item in validation:
        nominal = item["training_length_nt"]
        if counts[nominal] >= 2:
            continue
        counts[nominal] += 1
        result = infer(head, item, device)
        signal = reader(Path(item["pod5_path"]), item["read_id"])
        shifted, widths = extract_features(encoder, signal, device, offset=3000)
        shifted_item = {**item, "features": shifted, "widths": widths}
        alternate = infer(head, shifted_item, device)
        stability.append(
            {
                "read_id": item["read_id"],
                "training_length_nt": nominal,
                "length_nt": float(result["length"]),
                "shifted_length_nt": float(alternate["length"]),
                "absolute_length_change_nt": abs(
                    float(result["length"] - alternate["length"])
                ),
                "gate_mean_absolute_change": float(
                    (result["gate"] - alternate["gate"]).abs().mean()
                ),
            }
        )
        strongest, controls = masking_windows(result["gate"], widths, seed)
        for method, spans in (
            ("strongest_gate", [strongest]),
            ("random_equal_width", controls),
        ):
            for repeat, (start, end) in enumerate(spans):
                masked = signal.clone()
                masked[start:end] = 0
                features, masked_widths = extract_features(encoder, masked, device)
                masked_result = infer(
                    head,
                    {**item, "features": features, "widths": masked_widths},
                    device,
                )
                occlusions.append(
                    {
                        "read_id": item["read_id"],
                        "training_length_nt": nominal,
                        "method": method,
                        "repeat": repeat,
                        "start_sample": start,
                        "end_sample": end,
                        "original_length_nt": float(result["length"]),
                        "occluded_length_nt": float(masked_result["length"]),
                        "length_drop_nt": float(
                            result["length"] - masked_result["length"]
                        ),
                    }
                )
        print(f"Raw occlusion/stability {sum(counts.values())}/14", flush=True)
    return occlusions, stability


def run(args: argparse.Namespace) -> None:
    """Validate all input/output paths before loading real signal or a model."""
    output = output_path(args.output_dir)
    if output.exists():
        raise ValueError("output exists; choose a new run ID")
    manifest = args.manifest.resolve(strict=True)
    model_dir = args.model_dir.resolve(strict=True)
    data_root = args.data_root.resolve(strict=True)
    if output.is_relative_to(data_root) or data_root.is_relative_to(output):
        raise ValueError("outputs must be disjoint from raw data root")
    config = toml.load(model_dir / "config.toml")
    if args.epochs < 1 or args.epochs > 200 or len(args.seeds) > 3 or not args.seeds:
        raise ValueError("bounded diagnostic: 1..200 epochs, 1..3 seeds")
    cohort = select_cohort(
        manifest, args.train_per_group, args.validation_per_group, 20260923
    )
    for row in cohort:
        path = Path(row["pod5_path"])
        if not path.is_absolute():
            path = data_root / path
        path = path.resolve(strict=True)
        if not path.is_relative_to(data_root) or not path.is_file():
            raise ValueError("POD5 must exist under explicit data root")
        row["pod5_path"] = str(path)
    weights = sorted(model_dir.glob("weights_*.tar"))
    if not weights:
        raise ValueError("no pretrained Bonito weights")
    plan = {
        "schema": "signal-weak-localization-v1",
        "started_utc": datetime.now(UTC).isoformat(),
        "command": sys.argv,
        "manifest": str(manifest),
        "manifest_sha256": digest(manifest),
        "model_dir": str(model_dir),
        "model_config_sha256": digest(model_dir / "config.toml"),
        "data_root": str(data_root),
        "read_count": len(cohort),
        "split_counts": dict(Counter(row["split"] for row in cohort)),
        "raw_samples": sum(row["raw_signal_length"] for row in cohort),
        "pod5_files": len({row["pod5_path"] for row in cohort}),
        "pretrained_weight_bytes": sum(path.stat().st_size for path in weights),
        "test_used": False,
        "boundary_labels_used": False,
        "bam_used": False,
        "old_joint_checkpoint_used": False,
        "encoder_frozen": True,
        "label_definition_changed": False,
        "seed_selection": 20260923,
        "seeds": args.seeds,
        "epochs": args.epochs,
        "loss": {
            "length": "huber_delta_10nt",
            "status": "balanced_binary_ce",
            "gate_occupancy": 0.02,
            "gate_total_variation": 0.1,
        },
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "git_status": subprocess.check_output(
            ["git", "status", "--short"], text=True
        ).splitlines(),
        "bonito_commit": subprocess.check_output(
            ["git", "-C", "src/bonito", "rev-parse", "HEAD"], text=True
        ).strip(),
        "source_script_sha256": {
            path.name: digest(path) for path in Path(__file__).parent.glob("*.py")
        },
        "python": sys.version,
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "expected_runtime_minutes": "5-15 (GPU/disk dependent)",
        "expected_output_mib": "100-300",
        "execute": args.execute,
    }
    output.mkdir(parents=True)
    save_json(output / "plan.json", plan)
    save_table(output / "cohort.tsv", cohort)
    print(json.dumps(plan, indent=2), flush=True)
    if not args.execute:
        print("Preflight only: no POD5 signals, model weights or GPU loaded.")
        return
    if not os.environ.get("CUDA_VISIBLE_DEVICES") or torch.cuda.device_count() != 1:
        raise ValueError(
            "explicitly select one physical GPU using CUDA_VISIBLE_DEVICES"
        )
    device = torch.device("cuda:0")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    from holypoly.models.model import load_bonito_v5_model
    from holypoly.training.data import Pod5SignalReader

    started = time.monotonic()
    basecaller = load_bonito_v5_model(model_dir, device=str(device)).eval()
    basecaller.requires_grad_(False)
    encoder = basecaller.encoder
    standard = config["standardisation"]
    before = {
        path: (path.stat().st_size, path.stat().st_mtime_ns)
        for path in {Path(row["pod5_path"]) for row in cohort}
    }
    cache = output / "features"
    cache.mkdir()
    items = []
    with Pod5SignalReader(
        signal_shift=float(standard["mean"]),
        signal_scale=float(standard["stdev"]),
        max_open_files=2,
    ) as reader:
        for index, row in enumerate(cohort):
            try:
                signal = reader(Path(row["pod5_path"]), row["read_id"])
                if len(signal) != row["raw_signal_length"]:
                    raise ValueError("raw signal length mismatch")
                features, widths = extract_features(encoder, signal, device)
            except (OSError, KeyError, ValueError) as error:
                save_json(
                    output / "input_failure.json",
                    {
                        "read_id": row["read_id"],
                        "failure_reason": str(error),
                        "policy": "abort_without_silent_drop",
                    },
                )
                raise
            item = {**row, "features": features.half(), "widths": widths}
            torch.save(item, cache / f"read_{index:04d}.pt")
            items.append(item)
            if (index + 1) % 20 == 0 or index + 1 == len(cohort):
                print(f"Full-read encoder cache {index + 1}/{len(cohort)}", flush=True)
        train = [item for item in items if item["split"] == "train"]
        validation = [item for item in items if item["split"] == "validation"]
        predictions, gates, summaries, occlusion, stability = [], [], [], [], []
        for seed in args.seeds:
            for name, gated in (("ungated_sum", False), ("weak_region", True)):
                directory = output / f"{name}-seed-{seed}"
                head = train_head(
                    train,
                    items[0]["features"].shape[-1],
                    device,
                    seed,
                    args.epochs,
                    gated,
                    directory,
                )
                rows, traces = evaluate(head, validation, device, name, seed)
                predictions.extend(rows)
                gates.extend(traces)
                summaries.append({"model": name, "seed": seed, **metrics(rows)})
                save_json(directory / "metrics.json", metrics(rows))
                if gated and seed == args.seeds[0]:
                    occlusion, stability = perturbation_tests(
                        head, validation, encoder, reader, device, seed
                    )
                del head
    for path, stat in before.items():
        if stat != (path.stat().st_size, path.stat().st_mtime_ns):
            raise ValueError("source POD5 changed during experiment")
    save_table(output / "predictions.tsv", predictions)
    save_table(output / "gate_traces.tsv", gates)
    save_table(output / "occlusion.tsv", occlusion)
    save_table(output / "stability.tsv", stability)
    summary = {
        "models": summaries,
        "elapsed_seconds": time.monotonic() - started,
        "finished_utc": datetime.now(UTC).isoformat(),
        "gpu": torch.cuda.get_device_name(0),
        "source_pod5_size_mtime_unchanged": True,
        "independent_test_used": False,
        "limitations": (
            "Construction-level weak labels; no boundary truth; historical "
            "manifest selection; no real-cDNA validation. Occlusions are OOD. "
            "Soft gates can exploit duration and non-Poly context."
        ),
    }
    save_json(output / "summary.json", summary)
    report = [
        "# 完整信号弱监督定位：开发诊断",
        "",
        "无 basecall 候选筛选，无定位标签；不改变原标签定义。",
        "",
        "|模型|seed|平均绝对标称偏差 nt|±10 nt 比例|0 nt 召回|20 nt 判为 0|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        report.append(
            f"|{row['model']}|{row['seed']}|{row['mean_absolute_nominal_deviation_nt']:.2f}|{row['within_10_nominal_fraction']:.1%}|{row['zero_nt_recall_vs_weak_labels']:.1%}|{row['20nt_called_zero_fraction']:.1%}|"
        )
    report.extend(
        [
            "",
            "定位可辨识性仍待独立证据；更小的标称偏差不等于找对区域。",
            "检查 gate_traces、窗口平移稳定性和等宽随机遮挡对照；"
            "关注全局弥散 gate、0 nt 与 150 nt。",
            "原始遮挡产生分布外输入，不提供正式定位准确率。",
            "本实验不使用原候选边界作真值，不证明 polyT、跨批次或实际 cDNA 泛化。",
            "",
            f"运行耗时 {summary['elapsed_seconds']:.1f} 秒；所有输出留在本目录。",
        ]
    )
    (output / "REPORT.md").write_text("\n".join(report) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    """Expose explicit paths and bounded defaults, with no automatic execution."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--train-per-group", type=int, default=20)
    parser.add_argument("--validation-per-group", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=[20260923, 20260924, 20260925]
    )
    parser.add_argument("--execute", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()

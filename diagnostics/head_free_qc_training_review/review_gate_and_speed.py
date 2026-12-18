"""Compare validation speed references and gate coverage in one diagnostic report."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import numpy as np
import torch

from holypoly.core.config import load_config
from holypoly.datasets.prepare_sequence import sha256
from holypoly.models.model import (
    HolypolyModel,
    head_config_from_checkpoint,
    load_bonito_v5_model,
)
from holypoly.training.data import (
    ManifestSplit,
    Pod5SignalReader,
    PolyTrainingDataset,
    PolyTrainingRecord,
    collate_poly_training_examples,
    load_training_manifest,
)
from holypoly.training.engine import require_single_cuda_device
from holypoly.training.timing_reference import load_local_speeds

LENGTHS_NT = (60, 150)
TOLERANCE_NT = 10


@dataclass(frozen=True)
class Observation:
    """One validation read's length estimates and gate measurements."""

    nominal_nt: int
    base_nt: float
    near_nt: float
    platform_samples: int
    duration_proxy_nt: float
    left_gate: float
    center_gate: float
    right_gate: float
    outside_fraction: float


def tsv(path: Path):
    """Stream rows of a saved manifest or audit table."""
    with path.open(newline="") as stream:
        yield from csv.DictReader(stream, delimiter="\t")


def choose_reads(records, speeds, per_quartile: int, seed: int):
    """Draw a reproducible validation sample from each speed quartile by length."""
    rng = np.random.default_rng(seed)
    selected = []
    for length in LENGTHS_NT:
        group = sorted(
            (
                record
                for record in records
                if record.split == ManifestSplit.VALIDATION
                and record.nominal_length_nt == length
            ),
            key=lambda record: (speeds[record.read_id], record.read_id),
        )
        for quartile in np.array_split(np.arange(len(group)), 4):
            indices = rng.choice(quartile, size=per_quartile, replace=False)
            selected.extend(group[index] for index in sorted(indices))
    return selected


def nearby_speeds(path: Path, selected, speeds):
    """Use four closest nonoverlapping QC-passed windows on the head side."""
    records = {record.read_id: record for record in selected}
    candidates = defaultdict(list)
    original = defaultdict(list)
    for row in tsv(path):
        read_id = row["read_id"]
        record = records.get(read_id)
        if record is None or row["status"] != "ok":
            continue
        rate = float(row["samples_per_base"])
        if row["selected"] == "1":
            original[read_id].append(rate)
        start, end = int(row["start_sample"]), int(row["end_sample"])
        boundary = record.head_boundary_sample
        if record.orientation == "forward" and end <= boundary:
            candidates[read_id].append((boundary - end, start, end, rate))
        if record.orientation == "reverse" and start >= boundary:
            candidates[read_id].append((start - boundary, start, end, rate))

    nearby = {}
    for read_id in records:
        if len(original[read_id]) != 4 or not np.isclose(
            median(original[read_id]), speeds[read_id]
        ):
            raise ValueError("window audit does not reproduce the original speed")
        chosen = []
        for _, start, end, rate in sorted(candidates[read_id]):
            if all(end <= left or start >= right for left, right, _ in chosen):
                chosen.append((start, end, rate))
            if len(chosen) == 4:
                break
        if len(chosen) != 4:
            raise ValueError("selected read has fewer than four nearby windows")
        nearby[read_id] = median([rate for _, _, rate in chosen])
    return nearby


def measure_read(
    record: PolyTrainingRecord,
    bounds: tuple[int, int],
    output,
    index: int,
    stride: int,
    base_speed: float,
    near_speed: float,
) -> Observation:
    """Measure gate and integral overlap in raw-sample bins on valid frames."""
    left, right = bounds
    if not record.chunk_start_sample <= left < right <= record.chunk_end_sample:
        raise ValueError("QC platform is outside the evaluated chunk")
    indices = np.flatnonzero(output["valid_mask"][index].cpu().numpy())
    gate = output["frame_poly_prob"][index].cpu().numpy()[indices]
    rate = output["frame_rate"][index].cpu().numpy()[indices]
    mass = gate * rate
    starts = record.chunk_start_sample + indices * stride
    ends = np.minimum(starts + stride, record.chunk_end_sample)
    widths = ends - starts

    def overlap(lo: float, hi: float):
        """Return the number of raw samples shared with the interval per frame."""
        return np.maximum(np.minimum(ends, hi) - np.maximum(starts, lo), 0)

    duration = right - left
    edges = (left, left + 0.2 * duration, right - 0.2 * duration, right)
    region_gate = [
        float(np.average(gate, weights=overlap(lo, hi)))
        for lo, hi in zip(edges[:-1], edges[1:], strict=True)
    ]
    base_nt = float(output.length_nt[index])
    if not np.isclose(base_nt, stride * mass.sum() / base_speed):
        raise ValueError("gate integral does not reproduce the saved head formula")
    outside = float(1 - np.average(overlap(left, right) / widths, weights=mass))
    return Observation(
        int(record.nominal_length_nt),
        base_nt,
        base_nt * base_speed / near_speed,
        duration,
        duration / base_speed,
        *region_gate,
        outside,
    )


def make_report(observations: list[Observation], provenance: str) -> str:
    """Summarize paired lengths and gate bands without exporting read IDs."""
    lines = [
        "# 第 9 轮 validation 速度与门控复核",
        "",
        provenance,
        "",
        "原速度为四个分散窗口的中位数。近端速度为 head 侧最近四个合格、互不重叠"
        "窗口的中位数。重算长度使用同一次 forward 的门控和速率，退出偏置为零。",
        "",
        "| 标称 nt | 速度来源 | n | MAE (nt) | Bias (nt) | IQR (nt) | ±10 nt |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for length in LENGTHS_NT:
        group = [row for row in observations if row.nominal_nt == length]
        for label, field in (("原速度", "base_nt"), ("近端速度", "near_nt")):
            values = np.array([getattr(row, field) for row in group])
            error = values - length
            q1, q3 = np.percentile(values, [25, 75])
            lines.append(
                f"| {length} | {label} | {len(group)} | {np.abs(error).mean():.2f} | "
                f"{error.mean():+.2f} | {q3 - q1:.2f} | "
                f"{100 * np.mean(np.abs(error) <= TOLERANCE_NT):.1f}% |"
            )
    lines += [
        "",
        "下表按原回归误差分层。边缘为 QC 平台两端各 20%，门控按有效帧与区间的"
        "样本重叠加权。各列为组内中位数，平台时长除以原速度为审计代理。",
        "",
        "| 标称 nt | 原误差分层 | n | 平台 samples | 时长代理 nt | "
        "左缘 gate | 中部 gate | 右缘 gate | 平台外积分 |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for length in LENGTHS_NT:
        layers = defaultdict(list)
        for row in observations:
            if row.nominal_nt == length:
                error = row.base_nt - length
                layer = max(-1, min(1, int(np.sign(error))))
                layers[layer if abs(error) > TOLERANCE_NT else 0].append(row)
        for layer, label in (
            (-1, "低估 >10 nt"),
            (0, "误差 ≤10 nt"),
            (1, "高估 >10 nt"),
        ):
            group = layers[layer]
            if not group:
                continue
            duration, proxy, left, center, right, outside = (
                median([getattr(row, field) for row in group])
                for field in (
                    "platform_samples",
                    "duration_proxy_nt",
                    "left_gate",
                    "center_gate",
                    "right_gate",
                    "outside_fraction",
                )
            )
            lines.append(
                f"| {length} | {label} | {len(group)} | {duration:.0f} | {proxy:.1f} | "
                f"{left:.3f} | {center:.3f} | {right:.3f} | {outside:.1%} |"
            )
    lines += [
        "",
        "长度以构建标称值为弱参照。平台坐标来自 QC 审计，分层评估限于本次抽样。",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    """Check provenance, run one small CUDA inference pass and write one file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/local.yaml"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-quartile", type=int, default=12)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.per_quartile < 1:
        parser.error("--per-quartile must be positive")
    config = load_config(args.config)
    data, work = config.paths.data_root.resolve(), config.paths.work_root.resolve()
    run = (work / args.run_dir).resolve(strict=True)
    if not run.is_relative_to(work) or run.is_relative_to(data):
        raise ValueError("training run must be inside the external work root")
    output = args.output.resolve()
    if not output.is_relative_to(Path(__file__).resolve().parent / "outputs"):
        raise ValueError("report must be under this diagnostic's outputs directory")
    if output.exists() or args.output.is_symlink():
        raise FileExistsError(output)

    best = json.loads((run / "best_checkpoint.json").read_text())
    summary = json.loads((run / "run_summary.json").read_text())
    joint = best["joint_config"]
    manifest = Path(joint["length_manifest"])
    timing = (work / summary["arguments"]["s_local_manifest"]).resolve()
    checkpoint = Path(best["checkpoint"])
    model_dir = Path(joint["model_dir"])
    for key, path in (
        ("length_manifest_sha256", manifest),
        ("s_local_manifest_sha256", timing),
        ("s_local_summary_sha256", timing.parent / "summary.json"),
        ("model_config_sha256", model_dir / "config.toml"),
    ):
        if sha256(path) != joint[key]:
            raise ValueError(f"recorded input fingerprint changed for {key}")
    records = load_training_manifest(manifest)
    speeds = load_local_speeds(timing, records, source_manifest=manifest)
    seed = joint["random_seed"]
    selected = choose_reads(records, speeds, args.per_quartile, seed)
    if any(
        not record.pod5_path.resolve().is_relative_to(data)
        or not record.pod5_path.is_file()
        for record in selected
    ):
        raise ValueError("selected POD5 is missing or outside the configured data root")
    nearby = nearby_speeds(timing.parent / "window_audit.tsv", selected, speeds)
    read_ids = {record.read_id for record in selected}
    bounds = {
        row["read_id"]: (
            int(row["platform_qc_candidate_start_sample"]),
            int(row["platform_qc_candidate_end_sample"]),
        )
        for row in tsv(manifest)
        if row["read_id"] in read_ids
    }
    samples = sum(record.raw_signal_length for record in selected)
    pod5_count = len({record.pod5_path for record in selected})
    print(f"validation reads={len(selected)}, POD5={pod5_count}, samples={samples:,}")
    if args.dry_run:
        return

    device = torch.device("cuda:0")
    require_single_cuda_device(device)
    payload = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    head = head_config_from_checkpoint(payload)
    if (
        payload["epoch"] != 9
        or payload["joint_config"] != joint
        or head.get("length_head_type") != "gated_rate_integral"
        or head["use_exit_bias"]
    ):
        raise ValueError("expected the validation-selected epoch 9 integral checkpoint")
    model = HolypolyModel(load_bonito_v5_model(model_dir, device=str(device)), **head)
    model.to(device).eval()
    model.load_state_dict(payload["model_state_dict"], strict=True)
    standard = payload["model_config"]["standardisation"]
    observations = []
    with (
        Pod5SignalReader(
            signal_shift=standard["mean"],
            signal_scale=standard["stdev"],
            max_open_files=8,
        ) as reader,
        torch.inference_mode(),
    ):
        dataset = PolyTrainingDataset(selected, reader)
        for start in range(0, len(dataset), 8):
            rows = [dataset[i] for i in range(start, min(start + 8, len(dataset)))]
            batch = collate_poly_training_examples(
                rows, local_speeds=speeds, require_s_local=True
            )
            length = model.forward_poly(
                batch.signal.to(device),
                batch.raw_padding_mask.to(device),
                s_local=batch.s_local.to(device),
            ).length
            for index, example in enumerate(rows):
                record = example.record
                read_id = record.read_id
                clamp = head["s_local_clamp"]
                observations.append(
                    measure_read(
                        record,
                        bounds[read_id],
                        length,
                        index,
                        head["poly_stride"],
                        float(np.clip(speeds[read_id], *clamp)),
                        float(np.clip(nearby[read_id], *clamp)),
                    )
                )
    provenance = (
        f"训练分支 `{run.name}`。源 checkpoint 第 {payload['epoch']} 轮。"
        f"按标称组和原速度四分位各抽 {args.per_quartile} 条，随机种子 {seed}。"
        f"共 {len(observations)} 条 read，来自 {pod5_count} 个 POD5，"
        f"原始信号共 {samples:,} samples。GPU 为 {torch.cuda.get_device_name(device)}。"
    )
    with output.open("x") as stream:
        stream.write(make_report(observations, provenance))
    print(f"Report: {output}")


if __name__ == "__main__":
    main()

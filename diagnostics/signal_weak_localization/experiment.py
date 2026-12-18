"""Isolated signal-only weak localization; no sequence or interval labels."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parent
STRIDE = 6
BIN_STEPS = 8
BIN_SAMPLES = STRIDE * BIN_STEPS


def output_path(path: Path) -> Path:
    """Confine resolved outputs to this diagnostic's outputs directory."""
    resolved = path.resolve()
    if not resolved.is_relative_to(ROOT / "outputs"):
        raise ValueError("all outputs must stay under this experiment/outputs")
    return resolved


def save_json(path: Path, data: object) -> None:
    """Write JSON inside the experiment, rejecting NaNs."""
    path = output_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def save_table(path: Path, rows: list[dict]) -> None:
    """Write a bounded TSV, retaining input failures explicitly."""
    path = output_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    with path.open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def digest(path: Path) -> str:
    """Hash an input in bounded memory."""
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def select_cohort(path: Path, train: int, validation: int, seed: int) -> list[dict]:
    """Select by split/length, never reading candidate coordinates or sequences."""
    if train < 1 or validation < 1:
        raise ValueError("positive per-group counts required")
    groups = defaultdict(list)
    seen = set()
    with path.open() as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for source in reader:
            if source["split"] not in ("train", "validation"):
                continue
            read_id = source["read_id"]
            if read_id in seen:
                raise ValueError("duplicate read_id across train/validation")
            seen.add(read_id)
            length = float(source["true_length_nt"])
            status = source["label_status"]
            if status not in ("poly_present", "zero_nt"):
                raise ValueError("failure/unlabelled inputs need an explicit protocol")
            if not math.isfinite(length) or length < 0:
                raise ValueError("invalid weak target")
            if (length == 0) != (status == "zero_nt"):
                raise ValueError("inconsistent length/status weak labels")
            if source["poly_type"] not in ("polyA", "none"):
                raise ValueError("initial diagnostic only supports polyA/zero")
            label_source = source.get("label_source", "")
            if not label_source:
                raise ValueError("label_source required")
            row = {
                "read_id": read_id,
                "pod5_path": source["pod5_path"],
                "raw_signal_length": int(source["raw_signal_length"]),
                "split": source["split"],
                "training_length_nt": length,
                "label_status": status,
                "label_source": label_source,
            }
            groups[(row["split"], length)].append(row)
    if not groups:
        raise ValueError("empty train/validation cohort")
    lengths = {key[1] for key in groups}
    if any(
        (split, length) not in groups
        for split in ("train", "validation")
        for length in lengths
    ):
        raise ValueError("both splits must contain the same length groups")
    selected = []
    for (split, _), rows in sorted(groups.items()):
        count = train if split == "train" else validation
        if len(rows) < count:
            raise ValueError("insufficient group; refusing silent downsampling")
        rows.sort(
            key=lambda row: hashlib.sha256(
                f"{seed}:{row['read_id']}".encode()
            ).hexdigest()
        )
        selected.extend(rows[:count])
    if (
        len(selected) > 210
        or sum(row["raw_signal_length"] for row in selected) > 8_000_000
    ):
        raise ValueError("diagnostic cap: 210 reads and 8 million samples")
    return selected


def tile_starts(
    length: int, chunk: int = 12000, hop: int = 6000, offset: int = 0
) -> list[int]:
    """Cover full raw signal; starts align with encoder stride, never crop reads."""
    if length < 1 or chunk % 12 or hop < 1 or hop > chunk or hop % 6 or offset % 6:
        raise ValueError("invalid tile geometry")
    starts = [0]
    start = hop if offset == 0 else offset
    if start <= 0 or start > hop:
        raise ValueError("offset must be 0 or in (0, hop]")
    while starts[-1] + chunk < length:
        starts.append(start)
        start += hop
    return starts


def bin_features(features: Tensor, raw_length: int) -> tuple[Tensor, Tensor]:
    """Average [ceil(S/6),C] float32 features into bins; widths are raw samples."""
    if features.shape[0] != math.ceil(raw_length / STRIDE):
        raise ValueError("feature length does not match measured stride")
    chunks, widths = [], []
    for start in range(0, len(features), BIN_STEPS):
        chunks.append(features[start : start + BIN_STEPS].mean(0))
        widths.append(min(raw_length, (start + BIN_STEPS) * STRIDE) - start * STRIDE)
    return torch.stack(chunks), torch.tensor(widths, dtype=torch.float32)


def extract_features(
    encoder: nn.Module, signal: Tensor, device: torch.device, offset: int = 0
) -> tuple[Tensor, Tensor]:
    """Scan full normalized [S] signal; merge overlapping [T,C] encoder features."""
    if signal.ndim != 1 or not len(signal) or not torch.isfinite(signal).all():
        raise ValueError("invalid full signal")
    length = len(signal)
    total = counts = None
    with torch.inference_mode():
        for start in tile_starts(length, offset=offset):
            part = signal[start : start + 12000]
            batch = F.pad(part.float(), (0, 12000 - len(part)))[None, None].to(device)
            values = encoder.upsample(encoder.transformer_encoder(encoder.conv(batch)))
            if (
                values.ndim != 3
                or values.shape[0] != 1
                or values.shape[1] != 12000 // STRIDE
            ):
                raise ValueError("this model does not have verified B,T,C stride=6")
            valid = math.ceil(len(part) / STRIDE)
            values = values[0, :valid].float().cpu()
            if total is None:
                total = torch.zeros(math.ceil(length / STRIDE), values.shape[-1])
                counts = torch.zeros(len(total), 1)
            first = start // STRIDE
            total[first : first + valid] += values
            counts[first : first + valid] += 1
    if total is None or (counts == 0).any():
        raise ValueError("uncovered raw signal")
    return bin_features(total / counts, length)


class RegionHead(nn.Module):
    """Small isolated soft region gate, or an ungated intensity-sum control."""

    def __init__(self, channels: int, *, gated: bool, hidden: int = 32) -> None:
        super().__init__()
        self.gated = gated
        self.projection = nn.Sequential(
            nn.LayerNorm(channels),
            nn.Linear(channels, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        self.log_rate = nn.Parameter(torch.tensor(-1.0))

    def forward(
        self, features: Tensor, widths: Tensor, mask: Tensor
    ) -> dict[str, Tensor]:
        """Consume [B,T,C], [B,T] widths in samples and bool padding mask."""
        logits = self.projection(features).squeeze(-1)
        gate = logits.sigmoid().masked_fill(mask, 0)
        scaled_widths = widths.masked_fill(mask, 0) / BIN_SAMPLES
        activity = gate if self.gated else F.softplus(logits).masked_fill(mask, 0)
        length = F.softplus(self.log_rate) * (activity * scaled_widths).sum(1)
        # Smooth maximum avoids directly providing full-read duration to status.
        valid_logits = logits.masked_fill(mask, -torch.inf)
        status = torch.logsumexp(valid_logits * 5, dim=1) / 5 - (~mask).sum(1).log() / 5
        return {"length": length, "status": status, "gate": gate}


def weak_loss(
    output: dict[str, Tensor],
    targets: Tensor,
    widths: Tensor,
    mask: Tensor,
    *,
    gated: bool,
    pos_weight: float,
) -> dict[str, Tensor]:
    """Read-level weak targets only; sparse/TV are explicit, unverified priors."""
    length = F.huber_loss(output["length"], targets, delta=10)
    status = F.binary_cross_entropy_with_logits(
        output["status"],
        (targets > 0).float(),
        pos_weight=targets.new_tensor(pos_weight),
    )
    gate = output["gate"]
    occupancy = (gate * widths).sum() / widths.sum().clamp_min(1)
    pairs = ~(mask[:, 1:] | mask[:, :-1])
    tv = ((gate[:, 1:] - gate[:, :-1]).abs() * pairs).sum() / pairs.sum().clamp_min(1)
    total = length + status + (0.02 * occupancy + 0.1 * tv if gated else 0)
    return {
        "total": total,
        "length": length,
        "status": status,
        "occupancy": occupancy,
        "tv": tv,
    }


def collate(
    items: list[dict], device: torch.device
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Pad cached feature bins; real widths exclude padding from every sum."""
    features = nn.utils.rnn.pad_sequence(
        [x["features"].float() for x in items], batch_first=True
    ).to(device)
    widths = nn.utils.rnn.pad_sequence(
        [x["widths"] for x in items], batch_first=True
    ).to(device)
    targets = torch.tensor([x["training_length_nt"] for x in items], device=device)
    return features, widths, widths == 0, targets


def longest_interval(gate: Tensor, widths: Tensor) -> tuple[int | None, int | None]:
    """Decode longest gate>=0.5 run in half-open raw samples, with no truth claim."""
    active = (gate >= 0.5).tolist()
    edges = torch.cat([widths.new_zeros(1), widths.cumsum(0)]).long().tolist()
    runs = []
    start = None
    for index, value in enumerate([*active, False]):
        if value and start is None:
            start = index
        elif not value and start is not None:
            runs.append((edges[start], edges[index]))
            start = None
    return max(runs, key=lambda span: span[1] - span[0]) if runs else (None, None)


def masking_windows(
    gate: Tensor, widths: Tensor, seed: int
) -> tuple[tuple[int, int], list[tuple[int, int]]]:
    """Choose strongest fixed-width gate window and disjoint equal-width controls."""
    size = max(1, min(50, len(gate) // 4))
    scores = gate.unfold(0, size, 1).mean(1)
    start = int(scores.argmax())
    edges = torch.cat([widths.new_zeros(1), widths.cumsum(0)]).long().tolist()
    first, last = edges[start], edges[start + size]
    width, length = last - first, int(widths.sum())
    candidates = [
        value
        for value in range(0, length - width + 1, BIN_SAMPLES)
        if value + width <= first or value >= last
    ]
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(candidates), generator=generator).tolist()[:3]
    return (first, last), [(candidates[i], candidates[i] + width) for i in order]

"""Opt-in V5-B sampling and validation hooks for fresh joint runs only."""

from __future__ import annotations

import hashlib
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from holypoly.datasets.prepare_sequence import sha256
from holypoly.models.poly_heads import ReadStatus
from holypoly.training.data import PolyTrainingBatch, PolyTrainingRecord
from holypoly.training.sequence_data import SequenceRecord
from holypoly.training.v5b_inputs import Inputs, join_audit
from holypoly.training.v5b_metrics import Prediction, save_epoch, write_json
from holypoly.training.v5b_sampling import Member, fingerprint, schedule


class Experiment:
    """Keep the two samplers paired across arms and out of ordinary joint runs."""

    def __init__(
        self,
        source: Inputs,
        arms: tuple[str, ...],
        seed: int,
        epochs: int,
        batch_size: int,
        variable_weight: float,
        smoke_steps: int,
    ):
        """Store the proposed comparison without loading weights or signals."""
        self.source = source
        self.arms = arms
        self.arm = arms[0]
        self.seed = seed
        self.epochs = epochs
        self.batch = batch_size
        self.weight = variable_weight
        self.smoke = smoke_steps
        self.initial_hash = ""
        self.members: dict[str, Member] = {}
        self.raw_samples: dict[str, int] = {}
        self.training: dict[str, list[Member]] = {}
        self.validation: dict[str, list[Member]] = {}
        self.valid_indices: dict[str, list[int]] = {}
        self.draws: dict[str, int] = {}
        self.excluded: dict[str, int] = {}
        self.plans: dict[str, list[dict[str, Any]]] = {}
        self.indices: dict[str, list[int]] = {"length": [], "sequence": []}
        self.predictions: list[Prediction] = []
        self.final: dict[str, list[Prediction]] = {}

    def _generate(self, arm: str, epoch: int) -> dict[str, Any]:
        """Update the two lists held by PyTorch and return reproducibility metadata."""
        audit: dict[str, Any] = {}
        for stream in ("length", "sequence"):
            order, audit[stream] = schedule(
                self.training[stream],
                stream=stream,
                arm=arm,
                draws=self.draws[stream],
                batch_size=self.batch if stream == "length" else 1,
                seed=self.seed,
                epoch=epoch,
                variable_weight=self.weight,
            )
            self.indices[stream][:] = order
            audit[stream]["raw_samples"] = sum(
                self.raw_samples[self.training[stream][i].read_id] for i in order
            )
        return audit

    def budget(self) -> dict[str, Any]:
        """Include both streams and the initial head validation in logical I/O."""
        val_samples = {
            k: sum(self.raw_samples[m.read_id] for m in rows)
            for k, rows in self.validation.items()
        }
        per_arm = self.epochs * sum(val_samples.values()) + val_samples["sequence"]
        samples = sum(
            per_arm + sum(stream["raw_samples"] for e in plan for stream in e.values())
            for plan in self.plans.values()
        )
        return {
            "total_steps": len(self.arms) * self.epochs * self.draws["sequence"],
            "logical_raw_samples": samples,
            "logical_float32_gib": samples * 4 / 1024**3,
            "approx_checkpoint_gib": len(self.arms) * (self.epochs + 1) * 0.4,
        }

    def prepare(
        self,
        records: Sequence[PolyTrainingRecord],
        sequences: Sequence[SequenceRecord],
        joint: dict[str, Any],
    ) -> None:
        """Preflight every requested arm and epoch before the first GPU allocation."""
        for key in ("length_manifest", "sequence_manifest", "model_config"):
            if joint[key + "_sha256"] != self.source.hashes[key]:
                raise ValueError(f"archive hash mismatch for {key}")
        if joint.get("s_local_source") != "manifest_s_local":
            raise ValueError("V5-B requires original embedded s_local")
        if not self.plans:
            self.members, self.excluded = join_audit(self.source, records)
            self.raw_samples = {r.read_id: r.raw_signal_length for r in records}
            for stream, rows in (("length", records), ("sequence", sequences)):
                self.training[stream] = [
                    self.members[r.read_id] for r in rows if r.split == "train"
                ]
                valid = [
                    self.members[r.read_id] for r in rows if r.split == "validation"
                ]
                # Only short smoke checks use a bounded validation prefix per nt.
                indices = list(range(len(valid)))
                if self.smoke:
                    seen: set[int] = set()
                    indices = []
                    for i, member in enumerate(valid):
                        if member.nt not in seen:
                            seen.add(member.nt)
                            indices.append(i)
                self.validation[stream] = [valid[i] for i in indices]
                self.valid_indices[stream] = indices
                if not valid or not self.training[stream]:
                    raise ValueError(f"missing {stream} training or validation rows")
            lengths = {m.nt for m in self.training["length"]}
            if (
                not any(lengths)
                or {m.nt for m in self.training["sequence"]} != lengths
                or {m.nt for m in self.validation["length"]} != lengths
            ):
                raise ValueError("missing nominal stratum in length or sequence split")
            n = len(self.training["length"])
            if self.smoke:
                n = min(n, self.smoke * self.batch)
            self.draws = {"length": n, "sequence": math.ceil(n / self.batch)}
            for arm in self.arms:
                self.plans[arm] = [
                    self._generate(arm, i) for i in range(1, self.epochs + 1)
                ]
            for epoch in range(self.epochs):
                for stream in self.draws:
                    keys = {
                        p[epoch][stream]["nominal_sha256"] for p in self.plans.values()
                    }
                    if len(keys) != 1:
                        raise ValueError("unpaired nominal schedules")
            self._print_plan()
        joint["v5b"] = {
            "version": 1,
            "arm": self.arm,
            "variable_weight": self.weight,
            "smoke_steps": self.smoke,
            "validation_only": True,
            "inputs": self.source.hashes,
            "excluded_timing": self.excluded,
            "draws_per_epoch": self.draws,
            "study_budget": self.budget(),
            "validation_counts": {k: len(v) for k, v in self.validation.items()},
            "validation_sha256": {
                k: fingerprint([m.read_id for m in v])
                for k, v in self.validation.items()
            },
            "order_sha256": [
                {k: stream["index_sha256"] for k, stream in audit.items()}
                for audit in self.plans[self.arm]
            ],
        }

    def _print_plan(self) -> None:
        """Display denominators and costs before any training or model allocation."""
        cost = self.budget()
        print(
            f"V5-B | {self.epochs} epoch(s) | {self.draws['sequence']} steps/epoch "
            f"| {cost['total_steps']} total updates | validation only\n"
            f"Logical float32 signal {cost['logical_float32_gib']:.2f} GiB, "
            f"estimated snapshots {cost['approx_checkpoint_gib']:.1f} GiB\n"
            "Arm   Stream       Available    Eligible    Draws    Unique (epoch 1)",
            file=sys.stderr,
        )
        for arm, epochs in self.plans.items():
            for stream, stats in epochs[0].items():
                eligible = sum(s["eligible"] for s in stats["strata"].values())
                print(
                    f"{arm:5} {stream:10} {len(self.training[stream]):11,} "
                    f"{eligible:11,} {stats['draws']:8,} {stats['unique']:9,}",
                    file=sys.stderr,
                )

    def sampler(self, stream: str, train: bool) -> list[int]:
        """Use the split-local order preserved by the two dataset constructors."""
        return self.indices[stream] if train else self.valid_indices[stream]

    def verify_weights(self) -> None:
        """Check the exact original basecaller chosen by Bonito, only at execution."""
        from bonito.util import get_last_checkpoint

        actual = Path(get_last_checkpoint(str(self.source.model))).resolve()
        if (
            actual != self.source.weights
            or sha256(actual) != self.source.hashes["bonito_weights"]
        ):
            raise ValueError("basecaller weights differ from the recorded model")

    def initialize(self, model: Any) -> str:
        """Require identical initial parameters in paired runs before any updates."""
        digest = hashlib.sha256()
        for name, tensor in model.named_parameters():
            digest.update(name.encode())
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        value = digest.hexdigest()
        if self.initial_hash and self.initial_hash != value:
            raise ValueError("V5-B initial model parameters differ across arms")
        self.initial_hash = value
        return value

    def begin(self, epoch: int, directory: Path) -> None:
        """Reproduce the preflight schedule and archive its audit before each epoch."""
        audit = self._generate(self.arm, epoch)
        if audit != self.plans[self.arm][epoch - 1]:
            raise ValueError("V5-B schedule changed after preflight")
        write_json(directory / f"sampling_{epoch:04d}.json", audit)
        self.predictions = []

    def observe(self, batch: PolyTrainingBatch, output: Any) -> None:
        """Collect existing unrounded regression and shared status during validation."""
        lengths = output.length.length_nt.detach().cpu().tolist()
        logits = (output.location.status_logits + output.length.status_logits) / 2
        if not torch.isfinite(logits).all():
            raise ValueError("nonfinite V5-B validation status")
        statuses = logits.argmax(-1).cpu().tolist()
        for uid, pred, status in zip(batch.read_ids, lengths, statuses, strict=True):
            if not math.isfinite(pred):
                raise ValueError("nonfinite V5-B validation length")
            self.predictions.append(
                Prediction(self.members[uid], pred, ReadStatus(status).name.lower())
            )

    def finish(
        self,
        directory: Path,
        epoch: int,
        step: int,
        examples: int,
        train_sequence: dict[str, Any],
        validation_sequence: dict[str, Any],
    ) -> dict[str, Any]:
        """Check the training budget and exact validation membership."""
        if (
            examples != self.draws["length"]
            or step != epoch * self.draws["sequence"]
            or train_sequence["sequence_examples"] != self.draws["sequence"]
            or train_sequence["sequence_unique_reads"]
            != self.plans[self.arm][epoch - 1]["sequence"]["unique"]
            or validation_sequence["sequence_examples"]
            != len(self.validation["sequence"])
            or [r.member for r in self.predictions] != self.validation["length"]
        ):
            raise ValueError("V5-B training exposure or validation order changed")
        if epoch == self.epochs:
            self.final[self.arm] = self.predictions
        return save_epoch(directory, epoch, self.predictions, validation_sequence)

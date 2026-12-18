"""Deterministic V5-B schedules over split-local dataset indices, without Torch."""

from __future__ import annotations

import hashlib
import math
import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

ARMS = ("A", "B", "C")


@dataclass(frozen=True, slots=True)
class Member:
    """One eligible training or validation ID and its existing V5-A annotations."""

    read_id: str
    nt: int
    tier: str
    speed: str
    file: str
    hard_negative: bool


def fingerprint(values: Sequence[str | int]) -> str:
    """Hash ordered newline-separated IDs or integer slots."""
    return hashlib.sha256(("\n".join(map(str, values)) + "\n").encode()).hexdigest()


def quotas(counts: dict[int, int], draws: int) -> dict[int, int]:
    """Allocate draws in A's proportions by largest remainder, breaking ties by nt."""
    total = sum(counts.values())
    if draws <= 0 or not counts or min(counts.values()) <= 0:
        raise ValueError("expected positive draws and nonempty nominal pools")
    result = {nt: n * draws // total for nt, n in counts.items()}
    order = sorted(counts, key=lambda nt: (-(counts[nt] * draws % total), nt))
    for nt in order[: draws - sum(result.values())]:
        result[nt] += 1
    return result


def _fill(
    order: list[int],
    slots: list[int],
    pool: list[int],
    batch_size: int,
    rng: random.Random,
) -> None:
    """Shuffle complete passes, moving IDs already in a boundary batch to the end."""
    if not slots:
        return
    if not pool:
        raise ValueError("empty V5-B sampling pool")
    last_batch = -1
    used: set[int] = set()
    deck = pool.copy()
    for i, slot in enumerate(slots):
        batch = slot // batch_size
        if batch != last_batch:
            used.clear()
            last_batch = batch
        offset = i % len(deck)
        if offset == 0:
            rng.shuffle(deck)
            if used:
                deck.sort(key=used.__contains__)
        index = deck[offset]
        if index in used:
            raise ValueError(
                "too few eligible IDs for this nominal batch; reduce --batch-size"
            )
        used.add(index)
        order[slot] = index


def schedule(
    members: Sequence[Member],
    *,
    stream: str,
    arm: str,
    draws: int,
    batch_size: int,
    seed: int,
    epoch: int,
    variable_weight: float,
) -> tuple[list[int], dict[str, Any]]:
    """Draw length or head batches using the same nominal slot order across arms."""
    if arm not in ARMS or stream not in ("length", "sequence"):
        raise ValueError("unknown V5-B arm or stream")
    if not 0 < variable_weight <= 1 or batch_size <= 0 or epoch < 1 or seed < 0:
        raise ValueError("invalid V5-B sampling settings")
    if len({m.read_id for m in members}) != len(members):
        raise ValueError("duplicate training ID")
    pools: dict[int, list[int]] = defaultdict(list)
    for index, member in enumerate(members):
        pools[member.nt].append(index)
    allocation = quotas({nt: len(pool) for nt, pool in pools.items()}, draws)
    key = f"v5b-1/{seed}/{epoch}/{stream}"
    labels = [nt for nt in sorted(allocation) for _ in range(allocation[nt])]
    random.Random(key).shuffle(labels)
    slots: dict[int, list[int]] = defaultdict(list)
    for position, nt in enumerate(labels):
        slots[nt].append(position)
    order = [-1] * draws
    strata = {}
    for nt, pool in sorted(pools.items()):
        targets = slots[nt]
        eligible = pool
        if arm == "B":
            eligible = [i for i in pool if members[i].tier in ("tier_1", "tier_2")]
            if not eligible:
                raise ValueError(f"empty B {stream} training pool at {nt} nt")
        rng = random.Random(f"{key}/{nt}")
        if arm == "C" and nt > 0:
            stable = [i for i in pool if members[i].speed == "stable"]
            variable = [i for i in pool if members[i].speed == "variable"]
            if len(stable) + len(variable) != len(pool):
                raise ValueError("unclassified speed in V5-B")
            weighted = len(variable) * variable_weight
            count = round(len(targets) * weighted / (len(stable) + weighted))
            positions = targets.copy()
            rng.shuffle(positions)
            _fill(order, sorted(positions[:count]), variable, batch_size, rng)
            _fill(order, sorted(positions[count:]), stable, batch_size, rng)
        else:
            _fill(order, targets, eligible, batch_size, rng)
        selected = [order[i] for i in targets]
        freq = Counter(selected)
        strata[str(nt)] = {
            "available": len(pool),
            "eligible": len(eligible),
            "draws": len(selected),
            "unique": len(freq),
            "multiplicity": dict(sorted(Counter(freq.values()).items())),
            "speed": dict(Counter(members[i].speed for i in selected)),
            "tier": dict(Counter(members[i].tier for i in selected)),
            "hard_negative": sum(members[i].hard_negative for i in selected),
        }
    if any(
        idx < 0 or members[idx].nt != nt for idx, nt in zip(order, labels, strict=True)
    ):
        raise ValueError("invalid V5-B nominal order")
    return order, {
        "draws": draws,
        "unique": len(set(order)),
        "batches": math.ceil(draws / batch_size),
        "files": dict(Counter(members[i].file for i in order)),
        "index_sha256": fingerprint(order),
        "read_id_sha256": fingerprint([members[i].read_id for i in order]),
        "nominal_sha256": fingerprint(labels),
        "strata": strata,
    }

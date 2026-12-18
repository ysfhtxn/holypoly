"""Benchmark and verify the zero-offset diagnostic path before training."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from collect import check_output, now
from intervention import (
    Cache,
    check_step,
    collate,
    fresh,
    run_epoch,
    samples_for_epoch,
    start,
)
from locked import digest
from paired_data import CFG, HERE, data


def main():
    """Discard warmup weights, recording timings and numerical discrepancies."""
    began = now()
    root = check_output(Path(sys.argv[1]))
    model, ck, _, loss = start()
    train, seqs, _, _ = data(root, not root.exists())
    assert not (root / "pilot.json").exists()
    cache = Cache(model)
    seed = CFG["seeds"][0]
    items = [train[i * 256] for i in range(7)] + [train[42]]
    a = collate(items, False)
    b = collate(items, True)
    x, g = check_step(model, a, seqs[0], loss, cache, seed)
    y, h = check_step(model, a, seqs[0], loss, cache, seed, [0] * 8)
    delta = [
        float((p.float() - q.float()).abs().max()) for p, q in zip(x, y, strict=True)
    ]
    relative = float((g - h).norm() / g.norm())
    print("zero differences", delta, "relative gradient", relative, flush=True)
    assert max(delta) < 1e-5 and relative < 1e-5
    for move in [[0] * 8, [1] * 8]:
        original, _ = check_step(model, a, seqs[0], loss, cache, seed, move)
        half, _ = check_step(model, b, seqs[0], loss, cache, seed, move)
        assert torch.equal(original[1], half[1]) and torch.equal(original[2], half[2])
        assert torch.equal(original[0], half[0]) and torch.equal(original[4], half[4])
        for z, batch in [(original, a), (half, b)]:
            actual = 6 / batch.s_local * ((~z[0]) * z[1] * z[2]).sum(1)
            torch.testing.assert_close(actual, z[3])
    times = []
    for arm in ("B", "D"):
        opt = fresh(model, ck)
        batches, layouts, seq, kind = samples_for_epoch(
            train, seqs, np.random.default_rng(seed), seed, arm, 1
        )
        torch.cuda.synchronize()
        t = perf_counter()
        tr, crf = run_epoch(
            model, batches[:10], layouts[:10], seq[:10], loss, opt, 0, cache
        )
        torch.cuda.synchronize()
        times.append((perf_counter() - t) / 10)
        assert tr.global_step == 10 and crf["sequence_examples"] == 10
        print(arm, "seconds/step", times[-1], tr.losses, crf, flush=True)
    peak = torch.cuda.max_memory_allocated()
    print(
        "peak",
        peak,
        "estimated training minutes",
        (times[0] * 1450 + times[1] * 7510) / 60,
        flush=True,
    )
    with (root / "pilot.json").open("x") as file:
        json.dump(
            dict(
                start=began,
                end=now(),
                command=sys.argv,
                times=times,
                peak=peak,
                differences=delta,
                gradient_relative=relative,
                probe=digest(__file__),
                intervention=digest(HERE / "intervention.py"),
                selection=digest(root / "lock.json"),
            ),
            file,
            indent=2,
        )


if __name__ == "__main__":
    main()

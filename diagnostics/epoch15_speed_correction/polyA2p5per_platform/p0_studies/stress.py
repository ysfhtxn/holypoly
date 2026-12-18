"""Vary interruption width and amplitude in a synthetic plateau, without read IDs."""

import json
import sys
from pathlib import Path

import numpy as np
from collect import RULES, now, write
from locked import digest, read
from morphology import Evidence, points

HERE = Path(__file__).resolve().parent
CFG = read(HERE / "design.json")
RULE = read(RULES)


def main(dest):
    """Check stochastic noise and stable false bridges beyond the fixed challenge."""
    start = now()
    assert dest.is_relative_to(HERE) and dest != HERE
    cfg = dict(
        seed=CFG["seed"],
        fs=5000,
        repeats=100,
        plateau_ms=80,
        base_sd=0.07,
        duration_ms=[2, 4, 8, 12],
        amplitudes=[0.3, 0.6, 1.0],
    )
    rng = np.random.default_rng(cfg["seed"])
    n = points(cfg["plateau_ms"], cfg["fs"])
    hole = points(CFG["hide_ms"], cfg["fs"])
    seeds = [[0, (n - hole) // 2], [(n + hole) // 2, n]]
    records = []
    for width in cfg["duration_ms"]:
        count = points(width, cfg["fs"])
        sl = slice((n - count) // 2, (n + count) // 2)
        for mode in ["noise", "step"]:
            for level in cfg["amplitudes"]:
                connected = np.zeros(2, dtype=int)
                for _ in range(cfg["repeats"]):
                    x = rng.normal(0, cfg["base_sd"], n)
                    x[sl] += level if mode == "step" else rng.normal(0, level, count)
                    review = Evidence(x, 0, n, cfg["fs"], 1, CFG, RULE)
                    for index in range(2):
                        spans = review.grow(seeds, CFG["main_bridge_ms"], bool(index))
                        connected[index] += len(spans) == 1
                records.append(
                    dict(
                        mode=mode,
                        ms=width,
                        amplitude=level,
                        n=cfg["repeats"],
                        plain=connected[0],
                        veto=connected[1],
                    )
                )
    write(dest / "stress.tsv", records)
    with (dest / "stress.json").open("x") as stream:
        json.dump(
            dict(
                start=start,
                end=now(),
                config=cfg,
                script=digest(__file__),
                design=digest(HERE / "design.json"),
                detector=digest(RULES),
                morphology=digest(HERE / "morphology.py"),
                table=digest(dest / "stress.tsv"),
            ),
            stream,
            indent=2,
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())

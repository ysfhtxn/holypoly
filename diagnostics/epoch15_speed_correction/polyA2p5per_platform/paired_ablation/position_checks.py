"""Exploratory paired comparisons of status flips and aligned gate/rate changes."""

import json
import sys
from pathlib import Path

import numpy as np
from collect import check_output, now, write
from evaluate import FIELDS, POSITIONS
from locked import digest, read
from paired_data import CFG, HERE
from paired_stats import (
    NBOOT,
    NT,
    VARIANTS,
    comparisons,
    groups,
    predictions,
    read_weights,
    variant_map,
)


def responses(values, target, layout):
    """Calculate per-model, per-read responses against the same left alignment."""
    left = values[:, :, POSITIONS.index("left")]
    shifted = values[:, :, POSITIONS.index(layout)]

    def field(block, name):
        """Retrieve float matrix [endpoint, read] by field name."""
        return block[:, :, FIELDS.index(name)]

    state = field(shifted, "status")
    raw = dict(
        flip=state != field(left, "status"),
        wrong_shifted=state != (target == 0).astype(int),
        mae_gate=field(shifted, "ma_g"),
        mae_rate=field(shifted, "ma_r"),
        gate_first=field(shifted, "g0") - field(left, "g0"),
        gate_last=field(shifted, "g2") - field(left, "g2"),
    )
    return {
        name: np.stack([x[idx] for idx in variant_map().values()])
        for name, x in raw.items()
    }


def intervals(ok, values):
    """Resample paired seeds and reads; repeated layouts never increase read count."""
    rng = np.random.default_rng(CFG["bootstrap_seed"])
    seed_weights = rng.multinomial(5, [0.2] * 5, size=NBOOT) / 5
    rows = []
    for group, mask in groups(ok):
        if group not in ("0", "positive", "long"):
            continue
        part = ok.loc[mask].reset_index(drop=True)
        weights = read_weights(part, rng, False)
        for layout in ["one", "forty", "center", "right"]:
            obs = responses(values[:, mask.to_numpy()], part[NT].to_numpy(), layout)
            estimate = {key: x.mean(-1) for key, x in obs.items()}
            draws = {}
            for key, x in obs.items():
                # [variant, seed, draw] after the matched read resampling.
                agg = (x.reshape(-1, len(part)) @ weights.T).reshape(
                    len(VARIANTS), 5, NBOOT
                )
                draws[key] = np.einsum("vsd,ds->vd", agg, seed_weights)
            for row in comparisons(estimate, draws, group):
                if row["contrast"] in (
                    "position_original",
                    "position_half",
                    "B_vs_zero",
                    "D_vs_zero",
                ):
                    rows.append(dict(layout=layout, n=len(part), **row))
    return rows


def run():
    """Preserve separate exploratory outputs and the original predeclared checks."""
    root, prior = [check_output(Path(a)) for a in sys.argv[1:3]]
    out = check_output(root / "position_checks")
    out.mkdir(exist_ok=True)
    for label, src in [("final", root / "reserve"), ("review", prior)]:
        start = now()
        folder = root / label
        if not (folder / "tables/stats.json").is_file():
            continue
        meta = read(folder / "tables/stats.json")
        assert digest(folder / "complete.json") == meta["source"]
        assert digest(HERE / "paired_stats.py") == meta["code"]
        path = out / (label + ".tsv")
        log = out / (label + ".json")
        if log.is_file():
            stored = read(log)
            assert digest(path) == stored["results"]
            assert stored["source"] == meta["source"]
            assert digest(__file__) == stored["script"]
            continue
        _, ok, values = predictions(folder, src)
        write(path, intervals(ok, values))
        with log.open("x") as f:
            json.dump(
                dict(
                    start=start,
                    end=now(),
                    command=sys.argv,
                    script=digest(__file__),
                    source=meta["source"],
                    stats=meta["code"],
                    results=digest(path),
                    exploratory=True,
                    seed=CFG["bootstrap_seed"],
                    draws=NBOOT,
                ),
                f,
                indent=2,
            )


if __name__ == "__main__":
    run()

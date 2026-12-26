"""Standalone canvas for the paired frame differences; no external requests."""

import json
from pathlib import Path

from cohort import NT, check


def heatmap(frame, path):
    """Write a self-contained view with raw frame indices, retaining exact TSVs."""
    data = {}
    for (model, copies), part in frame.groupby(["model", "copies"]):
        reads = []
        for uid, g in part.groupby("read_id", sort=False):
            check(g.frame.tolist() == list(range(len(g))), "noncontiguous heatmap")
            reads.append(
                dict(
                    id=uid,
                    n=int(g[NT].iloc[0]),
                    cut=int(g.cut_frame.iloc[0]),
                    drop=g.gate_drop.round(5).tolist(),
                    delta=g.delta_nt.round(5).tolist(),
                )
            )
        data[f"{model.upper()} · +{copies}"] = sorted(
            reads, key=lambda r: (r["n"], len(r["drop"]))
        )
    document = Path(__file__).with_name("heatmap.html").read_text()
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    with path.open("x") as f:
        f.write(document.replace("__DATA__", payload))

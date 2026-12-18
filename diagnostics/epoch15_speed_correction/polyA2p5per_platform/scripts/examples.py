"""Stream three selected examples directly to the renderer, never save raw arrays."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pod5
from collect import ARCHIVE, SETTINGS, check_output, source_dirs
from locked import read
from stats import NT, PRED, levels


def main():
    """Select cases by predeclared descriptive roles within the assessment set."""
    out = check_output(Path(sys.argv[1]))
    d = pd.read_csv(out / "integrals.tsv", sep="\t")
    d = d[d.file.ne(SETTINGS["calibration"]) & d[PRED].notna() & d[NT].gt(0)].copy()
    near = levels(d)["cross5"]
    only = d.support_count.eq(1) & d.crossing_count.eq(0)
    long = d[only & d[NT].eq(60)]
    example1 = long.loc[long.inside_nt.idxmax()]
    cross = d[near & d[NT].eq(60)]
    example2 = cross.loc[
        (cross.cross_depth_ms - cross.cross_depth_ms.median()).abs().idxmin()
    ]
    isolated = d[only]
    example3 = isolated.loc[isolated.far_10ms.idxmax()]
    head = read(ARCHIVE / "provenance.json")["head"]
    stride = head["poly_stride"]
    _, _, pod, _ = source_dirs()
    with np.load(out / "frames.npz", allow_pickle=False) as f:
        cuts = np.r_[0, np.cumsum(f["counts"])]
        keys = {key: slice(cuts[i], cuts[i + 1]) for i, key in enumerate(f["ids"])}
        g, r = f["gate"].astype(float), f["rate"].astype(float)
    examples = []
    for row in (example1, example2, example3):
        path = (pod / row.pod5_file).resolve(strict=True)
        assert path.parent == pod
        with pod5.Reader(path) as reader:
            (rec,) = reader.reads(selection=[row.read_id])
            signal = rec.signal_pa
            assert len(signal) == row.end
        begin = max(0, row.start - round(0.015 * row.fs))
        section = keys[row.read_id]
        values = (
            g[section]
            * r[section]
            * stride
            / np.clip(row.s_local, *head["s_local_clamp"])
        )
        assert abs(values.sum() - row[PRED]) < 0.001
        examples.append(
            dict(
                signal=signal[begin:].tolist(),
                offset=int(begin - row.start),
                fs=float(row.fs),
                intervals=[
                    [int(a - row.start), int(b - row.start)]
                    for a, b in json.loads(row.intervals) + json.loads(row.crossings)
                ],
                stride=stride,
                contribution=values.tolist(),
                nt=int(row[NT]),
                estimate=float(row[PRED]),
            )
        )
    print(json.dumps(examples))


if __name__ == "__main__":
    main()

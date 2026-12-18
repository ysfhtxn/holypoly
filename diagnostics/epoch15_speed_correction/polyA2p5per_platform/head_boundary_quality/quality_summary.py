"""Verify the reusable audit against the original archived blind decisions."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from collect import check_output, now, write
from locked import digest, read
from position_stats import model_frame
from stats import metrics
from summaries import split


def main():
    """Join outcomes only after the label-free quality file is locked."""
    started = now()
    src, dest = [check_output(Path(x)) for x in sys.argv[1:3]]
    folder = Path(__file__).resolve().parent / "tables"
    file = dest / "quality/quality.tsv"
    assert digest(file) == read(dest / "quality/run.json")["hashes"][file.name]
    q = pd.read_csv(file, sep="\t").set_index("read_id")
    d = model_frame(src).set_index("read_id")
    assert d.index.equals(q.index) and q.index.is_unique
    assert q.status.eq("ok").all() and q.level_calibrated.all()
    checks = {}
    for name, old in [
        ("grade", "grade"),
        ("accepted", "accepted"),
        ("reason", "reason"),
        ("start_sample", "start"),
        ("end_sample", "end"),
        ("duration_supported", "veto_duration"),
        ("level_supported", "veto_pa"),
        ("rediscovered", "rescued"),
        ("recovered_spans", "veto_spans"),
        ("original_spans", "original_spans"),
    ]:
        checks[name] = int((q[name].fillna("") != d[old].fillna("")).sum())
    print("mismatch counts", checks, flush=True)
    assert not any(checks.values())
    d = d.join(
        q[["evidence_reason", "added_samples", "level_supported", "duration_supported"]]
    )
    results = []
    for label, g in split(d):
        groups = dict(
            all=g.file.notna(),
            strict=g.accepted,
            supported=g.level_supported,
            unresolved=~g.level_supported,
            both=g.level_supported & g.accepted,
            strict_only=~g.level_supported & g.accepted,
            additional=g.level_supported & ~g.accepted,
            extended_gt5ms=g.added_samples.gt(0.005 * g.fs),
            rescued=g.rescued,
        )
        for key, part in [
            *[(k, g[mask]) for k, mask in groups.items()],
            *[(f"reason_{key}", v) for key, v in g.groupby("evidence_reason")],
            *[(f"v1_{key}", v) for key, v in g.groupby("grade")],
            *[(f"file{i}", v) for i, v in g.groupby("file")],
        ]:
            results.append(
                dict(
                    group=label,
                    subset=key,
                    strict=part.accepted.sum(),
                    duration=part.duration_supported.sum(),
                    level=part.level_supported.sum(),
                    **metrics(part),
                )
            )
    write(folder / "quality.tsv", results)
    repeat = []
    for gpu, path in [("primary", dest / "same_device"), ("first", dest)]:
        meta = read(path / "head.json")
        assert (
            digest(path / "mass.tsv") == meta["mass"]
            and digest(path / "zones.tsv") == meta["zones"]
        )
        mass = pd.read_csv(path / "mass.tsv", sep="\t").join(d, on="read_id")
        z = pd.read_csv(path / "zones.tsv", sep="\t")
        outside = z[z.zone.eq("outside")]
        assert outside.head_gate_max.eq(0).all() and outside.head_rate_max.eq(0).all()
        part = mass[mass.is_long.eq(True) & mass.side.eq("end") & mass["shift"].eq(80)]
        repeat.append(
            dict(
                run=gpu,
                gpu=meta["device"],
                n=len(part),
                baseline_abs_max=np.abs(mass.original - mass.predicted_length_nt).max(),
                archive_window_abs_max=meta["errors"]["nt"],
                head=part.head_change.mean(),
                encoder=part.reencode_change.mean(),
                net=part.net.mean(),
            )
        )
    write(folder / "device.tsv", repeat)
    with (folder / "quality_summary.json").open("x") as f:
        json.dump(
            dict(
                start=started,
                end=now(),
                script=digest(__file__),
                mismatches=checks,
                n=len(q),
                source=digest(dest / "quality/run.json"),
                quality=digest(folder / "quality.tsv"),
                device=digest(folder / "device.tsv"),
            ),
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()

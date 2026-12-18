"""Exploratory current-level check. No per-read raw signal or IDs exported."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pod5
from collect import RULES, SETTINGS, check_output, now, source_dirs, write
from locked import digest, read
from morphology import points
from stats import NT, PRED

from holypoly.datasets.build_strict_poly_dataset import _fingerprint

HERE = Path(__file__).resolve().parent
CFG = read(HERE / "design.json")
MIN_MS = read(RULES)["min_duration_ms"]
WIDTHS = (2.5, 3.0, 3.5)


def calibrate(frame):
    """Fit robust centers only on the separate calibration file without targets."""
    cal = frame[frame.file.eq(SETTINGS["calibration"])]
    raw = cal.pa
    relative = (cal.head_pa - raw) / cal.level_scale_pa
    bands = {}
    for name, vals in [("pa", raw), ("relative", relative)]:
        center = vals.median()
        scale = (vals - center).abs().median() * 1.4826
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("invalid scale")
        bands[name] = dict(
            center=float(center), scale=float(scale), n=int(vals.count())
        )
    return bands


def band_distance(level, band):
    """Return distance from the robust center, in units of scaled MAD."""
    return abs(level - band["center"]) / band["scale"]


def assess(signal, row, spans, bands):
    """Keep shortest standardized distance per type across supported components."""
    spans = [(a, b) for a, b in spans if b - a >= points(MIN_MS, row.fs)]
    if not spans:
        return dict(duration=0, pa=np.nan, relative=np.nan)
    scale = max(np.ptp(np.quantile(signal, [0.25, 0.75])) / 1.349, 1e-6)
    cut = row.start - points(CFG["control_guard_ms"], row.fs)
    current, contrast = [], []
    for a, b in spans:
        assert row.start <= a < b <= row.end
        level = np.median(signal[a:b])
        current.append(band_distance(level, bands["pa"]))
        if cut >= b - a:
            ref = np.median(signal[cut - (b - a) : cut])
            contrast.append(band_distance((ref - level) / scale, bands["relative"]))
    return dict(duration=1, pa=min(current), relative=min(contrast, default=np.nan))


def blind(src, path):
    """Only read the locked 2p5per IDs. Targets are excluded entirely at this step."""
    _, _, pod, _ = source_dirs()
    run = read(path / "run.json")
    assert digest(path / "features.tsv") == run["features"]
    assert digest(src / "evidence.tsv") == run["hashes"]["evidence.tsv"]
    features = pd.read_csv(path / "features.tsv", sep="\t")
    ev = pd.read_csv(
        src / "evidence.tsv",
        sep="\t",
        usecols=[
            "read_id",
            "file",
            "start",
            "end",
            "fs",
            "pod5_file",
            "support_count",
            "left",
            "right",
        ],
    )
    frame = ev.merge(features, on="read_id", validate="1:1")
    assert len(frame) == 2800
    bands = calibrate(frame)
    output = []
    for file, sub in frame.groupby("file"):
        meta = run["files"][str(file)]
        assert sub.pod5_file.nunique() == 1 and len(sub) == 700
        source = (pod / sub.pod5_file.iloc[0]).resolve(strict=True)
        assert source.parent == pod and _fingerprint(source) == meta["pod_fingerprint"]
        rows = {row.read_id: row for row in sub.itertuples()}
        with pod5.Reader(source) as reader:
            for rec in reader.reads(selection=list(rows), missing_ok=False):
                uid = str(rec.read_id)
                row = rows.pop(uid)
                assert rec.num_samples == row.end and rec.run_info.sample_rate == row.fs
                assert rec.run_info.acquisition_id == meta["acquisition"]
                raw = rec.signal_pa
                if row.support_count == 1:
                    assert np.isclose(
                        np.median(raw[int(row.left) : int(row.right)]), row.pa
                    )
                if file == SETTINGS["calibration"]:
                    continue
                items = {
                    "original": json.loads(row.original_spans),
                    "veto": json.loads(row.veto_spans),
                }
                if row.support_count == 1:
                    items["unique"] = [[int(row.left), int(row.right)]]
                for method, spans in items.items():
                    output.append(
                        dict(
                            read_id=uid,
                            method=method,
                            file=file,
                            seed=row.n_seed > 0,
                            **assess(raw, row, spans, bands),
                        )
                    )
        assert not rows and _fingerprint(source) == meta["pod_fingerprint"]
        print(file, "checked", flush=True)
    return pd.DataFrame(output), bands


def summarize(scored, targets):
    """Report support, unreadable contrast and existing regression errors separately."""
    d = scored.merge(targets, on="read_id", validate="m:1")
    assert len(d) == len(scored)
    entries = []
    for method, sub in d.groupby("method"):
        for label, group in [("positive", sub[sub[NT].gt(0)]), *sub.groupby(NT)]:
            for scope, part in [
                ("all", group),
                ("unseeded", group[~group.seed]),
                ("long", group[group.long_platform.eq(True)]),
                *[(str(k), g) for k, g in group.groupby("file")],
            ]:
                if not len(part):
                    continue
                for mode, width in [
                    ("duration", 0),
                    *((k, t) for k in ["pa", "relative"] for t in WIDTHS),
                ]:
                    mask = (
                        part.duration.gt(0)
                        if mode == "duration"
                        else part[mode].le(width)
                    )
                    eligible = part[mask]
                    error = eligible[PRED] - eligible[NT]
                    entries.append(
                        dict(
                            method=method,
                            group=label,
                            scope=scope,
                            mode=mode,
                            width=width,
                            n=len(part),
                            match=mask.sum(),
                            missing=(part.duration.gt(0) & part[mode].isna()).sum(),
                            eligible_valid=error.count(),
                            eligible_mae=error.abs().mean(),
                            eligible_over=error.gt(10).sum(),
                            eligible_within=error.abs().le(10).sum(),
                        )
                    )
    return entries


def main():
    """Create the supplemental tables and a provenance record, never update QC."""
    start = now()
    src, path = [check_output(Path(p)) for p in sys.argv[1:3]]
    dest = Path(sys.argv[3]).resolve()
    assert (
        dest.is_relative_to(HERE)
        and dest != HERE
        and not (dest / "levels.tsv").exists()
    )
    scores, bands = blind(src, path)
    assert digest(src / "integrals.tsv") == read(src / "integrals.json")["integrals"]
    labels = pd.read_csv(
        src / "integrals.tsv", sep="\t", usecols=["read_id", NT, PRED, "long_platform"]
    )
    records = summarize(scores, labels)
    write(dest / "levels.tsv", records)
    with (dest / "levels.json").open("x") as f:
        json.dump(
            dict(
                start=start,
                end=now(),
                script=digest(__file__),
                config=digest(HERE / "LEVELS.md"),
                inputs=digest(path / "run.json"),
                table=digest(dest / "levels.tsv"),
                bands=bands,
                widths=WIDTHS,
                min_ms=MIN_MS,
                command=[Path(sys.argv[0]).name, "../outputs", "outputs", dest.name],
            ),
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()

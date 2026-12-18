"""Read only the 2p5per sample and frozen epoch-15 predictions, never labels."""

import json
import subprocess
import sys
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd
import pod5
import pysam
from collect import ARCHIVE, RULES, SETTINGS, check_output, now, source_dirs, write
from locked import digest, read
from morphology import Evidence, gap_spans, merge, move_stats, points, waveform

from holypoly.datasets.build_strict_poly_dataset import _fingerprint
from holypoly.datasets.prepare import MoveTable
from holypoly.datasets.signal_metadata import signal_lengths_agree

HERE = Path(__file__).resolve().parent
CFG = read(HERE / "design.json")
RULE = read(RULES)


def matched_moves(bam, rows, meta):
    """Match primary alignments with bounded prefix and metadata checks."""
    assert meta["prefix"] == SETTINGS["prefix"] == 60000
    assert _fingerprint(bam) == meta["bam_fingerprint"]
    result = {}
    with pysam.AlignmentFile(bam, "rb", check_sq=False) as stream:
        for rec in islice(stream, meta["prefix"]):
            uid = rec.query_name
            if uid not in rows or rec.is_secondary or rec.is_supplementary:
                continue
            assert uid not in result and not rec.is_reverse and not rec.is_unmapped
            row = rows[uid]
            assert rec.get_tag("fn") == row.pod5_file
            table = MoveTable.from_record(rec)
            assert signal_lengths_agree(row.end, table.samples, table.stride)
            result[uid] = table.positions
        assert stream.tell() >> 16 == meta["bytes"] < bam.stat().st_size
    assert _fingerprint(bam) == meta["bam_fingerprint"] and rows.keys() == result.keys()
    return result


def frame_values(row, gate, rate, head):
    """Expand frame contributions uniformly to actual samples, including partial end."""
    stride = head["poly_stride"]
    speed = np.clip(row.s_local, *head["s_local_clamp"])
    widths = np.minimum(stride, row.raw_samples - np.arange(len(gate)) * stride)
    assert widths.min() > 0 and widths.sum() == row.raw_samples
    mass = np.repeat(stride * gate * rate / speed / widths, widths)
    assert abs(mass.sum() - row.predicted_length_nt) < 1e-3
    return mass, np.repeat(gate, widths), np.repeat(rate, widths)


def indicator(spans, start, end, pad=0):
    """Translate absolute spans into a boolean union on the selected [start,end)."""
    mask = np.zeros(end - start, dtype=bool)
    for left, right in spans:
        a, b = max(left - pad, start), min(end, right + pad)
        if b > a:
            mask[a - start : b - start] = True
    return mask


def challenge(signal, a, b, fs, scale):
    """Hide evidence, then perturb a copy with noise or a persistent level shift."""
    width = points(CFG["hide_ms"], fs)
    offset = (b - a - width) // 2
    seeds = [[0, offset], [offset + width, b - a]]
    raw = signal[a:b].copy()
    out = {}
    for mode in ["clean", "noise", "step", "short_step"]:
        data = raw.copy()
        if mode == "step":
            data[offset : offset + width] = np.median(raw) + CFG["step_scale"] * scale
        if mode in {"noise", "short_step"}:
            k = points(CFG["noise_ms"], fs)
            mid = offset + (width - k) // 2
            data[mid : mid + k] = np.median(raw) + np.resize([-scale, scale], k)
            if mode == "short_step":
                data[mid : mid + k] = np.median(raw) + CFG["step_scale"] * scale
        trial = Evidence(data, 0, len(raw), fs, scale, CFG, RULE)
        for ms in [*CFG["bridges_ms"], "veto"]:
            recovered = (
                trial.grow(seeds, CFG["main_bridge_ms"], True)
                if ms == "veto"
                else trial.grow(seeds, ms)
            )
            out[f"{mode}_{ms}"] = len(recovered) == 1
            out[f"{mode}_frac_{ms}"] = indicator(
                recovered, offset, offset + width
            ).mean()
    return out


def activation(mass, g, r, mask, fs):
    """Summarize integral, gate and gate-weighted rate in a sample mask."""
    if not mask.any():
        return dict(nt=0.0, flux=np.nan, gate=np.nan, rate=np.nan)
    nt = mass[mask].sum()
    gate = g[mask]
    return dict(
        nt=nt,
        flux=nt * fs / 1000 / mask.sum(),
        gate=gate.mean(),
        rate=np.average(r[mask], weights=gate) if gate.sum() > 0 else np.nan,
    )


def prefix(fields, name):
    """Keep the region name with each per-read measurement."""
    return {name + "_" + k: v for k, v in fields.items()}


def continuity(ev, seeds, mass):
    """Recover evidence before evaluating any frame contribution."""
    fs = ev.fs
    old = merge(seeds)
    found = [] if old else ev.search()
    variants = {"original": old}
    for ms in CFG["bridges_ms"]:
        variants[f"grow{ms}"] = ev.grow(seeds or found, ms)
    variants["veto"] = ev.grow(seeds or found, CFG["main_bridge_ms"], True)
    out = dict(n_seed=len(old), researched=bool(found))
    pad = points(CFG["guard_ms"], fs)
    for label, spans in variants.items():
        out[label + "_count"] = len(spans)
        out[label + "_spans"] = json.dumps(spans)
        if not spans:
            continue
        keep = indicator(spans, ev.start, ev.end)
        out[label + "_ms"] = keep.sum() * 1000 / fs
        if mass is not None:
            near = indicator(spans, ev.start, ev.end, pad)
            out[label + "_nt"] = mass[keep].sum()
            out[label + "_far"] = mass[~near].sum()
    return out


def measure(row, signal, positions, frames, head):
    """Compute signal evidence for every read and detailed kinetics on unique spans."""
    fs = row.fs
    start, end = row.start, row.end
    scale = max(
        np.ptp(np.quantile(signal, [0.25, 0.75])) / 1.349, RULE["normalization_floor"]
    )
    ev = Evidence(signal, start, end, fs, scale, CFG, RULE)
    seeds = json.loads(row.intervals) + json.loads(row.crossings)
    seeds = [
        [max(start, a), min(end, b)] for a, b in seeds if min(end, b) > max(start, a)
    ]
    mass = None
    if frames is not None:
        mass, g, r = frame_values(row, *frames, head)
    out = dict(read_id=row.read_id, **continuity(ev, seeds, mass))
    if row.support_count != 1 or mass is None:
        return out, []
    a, b = int(row.left), int(row.right)
    assert b - a == row.platform_samples
    anchors, moves = move_stats(positions, a, b, fs, row.s_local, CFG)
    out.update(moves, **waveform(signal[a:b], scale))
    out.update(ms=(b - a) * 1000 / fs, level_scale_pa=scale)
    outside = end - start
    platform = indicator([(a, b)], start, end)
    out.update(activation(mass, g, r, platform, fs))
    anchor_mask = (
        indicator([(anchors[0], anchors[-1])], start, end)
        if len(anchors) > 1
        else np.zeros(outside, bool)
    )
    out["unanchored_nt"] = mass[platform & ~anchor_mask].sum()
    gaps = gap_spans(signal, anchors, scale, fs, row.s_local, CFG, RULE)
    for key, regions in gaps.items():
        mask = indicator(regions, start, end)
        out[key + "_gaps"] = len(regions)
        out[key + "_spans"] = json.dumps(regions)
        out[key + "_fraction"] = mask.sum() / (b - a)
        out.update(prefix(activation(mass, g, r, mask, fs), key))
        if key == "main":
            out.update(prefix(activation(mass, g, r, anchor_mask & ~mask, fs), "other"))
            out["anchored_nt"] = mass[anchor_mask].sum()
    control_end = start - points(CFG["control_guard_ms"], fs)
    control_start = control_end - (b - a)
    if control_start >= 0:
        upstream, control = move_stats(
            positions, control_start, control_end, fs, row.s_local, CFG
        )
        out.update(prefix(control, "head"))
        out.update(prefix(waveform(signal[control_start:control_end], scale), "head"))
        old = gap_spans(signal, upstream, scale, fs, row.s_local, CFG, RULE)
        out["head_risk"] = len(old["main"])
    if b - a >= points(CFG["challenge_min_ms"], fs):
        out.update(challenge(signal, a, b, fs, scale))
    slices = []
    cuts = np.linspace(a, b, 4, dtype=int)
    for idx, (left, right) in enumerate(zip(cuts[:-1], cuts[1:], strict=True)):
        keep = indicator([(left, right)], start, end)
        sub = waveform(signal[left:right], scale)
        sub.update(activation(mass, g, r, keep, fs))
        sub.update(
            read_id=row.read_id,
            part=idx + 1,
            rel_density=((anchors >= left) & (anchors < right)).sum()
            * row.s_local
            / (right - left),
            anchored_fraction=anchor_mask[keep].mean(),
            risk_fraction=indicator(gaps["main"], left, right).mean(),
        )
        slices.append(sub)
    return out, slices


def main():
    """Verify the archived cohort, then write one fresh external set of tables."""
    src, dest = [check_output(Path(path)) for path in sys.argv[1:]]
    assert not dest.exists() and src != dest
    _, _, pod, prov = source_dirs()
    collection = read(src / "collection.json")
    fwd = read(src / "forward.json")
    assert fwd["epoch"] == 15 and prov["epoch"] == 15
    hashes = {
        "evidence.tsv": collection["evidence"],
        "predictions.tsv": fwd["predictions"],
        "frames.npz": fwd["frames"],
    }
    for name, sha in hashes.items():
        assert digest(src / name) == sha
    data, pred = [
        pd.read_csv(src / (key + ".tsv"), sep="\t", float_precision="round_trip")
        for key in ("evidence", "predictions")
    ]
    assert data.read_id.equals(pred.read_id)
    data = data.merge(pred, on="read_id", validate="1:1")
    assert sorted(data.file.unique()) == [6, 8, 10, 12] and len(data) == 2800
    ok = data.prediction_status.eq("ok")
    assert ok.sum() == 2799 and data.loc[~ok, "failure_reason"].notna().all()
    with np.load(src / "frames.npz", allow_pickle=False) as arc:
        assert np.array_equal(arc["ids"], data.loc[ok, "read_id"])
        cuts = np.r_[0, np.cumsum(arc["counts"])]
        indices = {uid: slice(cuts[i], cuts[i + 1]) for i, uid in enumerate(arc["ids"])}
        gate, rate = arc["gate"].astype(float), arc["rate"].astype(float)
        assert cuts[-1] == len(gate) == len(rate)
    paths = [
        HERE / "design.json",
        HERE / "PROTOCOL.md",
        HERE / "morphology.py",
        Path(__file__),
        RULES,
        src / "collection.json",
        src / "forward.json",
        ARCHIVE / "provenance.json",
    ]
    info = dict(
        start=now(),
        command=sys.argv,
        settings=CFG,
        head=prov["head"],
        epoch=15,
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        bonito=subprocess.check_output(
            ["git", "-C", "src/bonito", "rev-parse", "HEAD"], text=True
        ).strip(),
        versions=dict(
            python=sys.version,
            pod5=pod5.__version__,
            pysam=pysam.__version__,
            numpy=np.__version__,
            pandas=pd.__version__,
        ),
        hashes=hashes | {str(p.name): digest(p) for p in paths},
        n=len(data),
        gpu=False,
        files=collection["files"],
        forward=fwd,
    )
    results = []
    thirds = []
    raw = 0
    for file, part in data.groupby("file"):
        meta = collection["files"][str(file)]
        bam = Path(meta["bam"]).resolve(strict=True)
        assert "polya2p5per" in str(bam).lower()
        filename = (pod / bam.with_suffix(".pod5").name).resolve(strict=True)
        assert (
            filename.parent == pod and _fingerprint(filename) == meta["pod_fingerprint"]
        )
        rows = {r.read_id: r for r in part.itertuples()}
        assert len(rows) == 700
        moves = matched_moves(bam, rows, meta)
        with pod5.Reader(filename) as reader:
            for rec in reader.reads(selection=list(rows), missing_ok=False):
                uid = str(rec.read_id)
                row = rows.pop(uid)
                assert row.end == rec.num_samples and row.fs == rec.run_info.sample_rate
                assert meta["acquisition"] == rec.run_info.acquisition_id
                raw += row.end
                region = indices.get(uid)
                frames = None if region is None else (gate[region], rate[region])
                summary, curves = measure(
                    row, rec.signal_pa, moves[uid], frames, prov["head"]
                )
                results.append(summary)
                thirds.extend(curves)
        assert not rows and _fingerprint(filename) == meta["pod_fingerprint"]
        print(now(), "file", file, "cumulative", len(results), flush=True)
    assert len(results) == len(data)
    dest.mkdir()
    for name, table in [("features", results), ("thirds", thirds)]:
        write(dest / (name + ".tsv"), table)
        info[name] = digest(dest / (name + ".tsv"))
    info.update(end=now(), raw_samples=int(raw))
    with (dest / "run.json").open("x") as stream:
        json.dump(info, stream, indent=2)
    print("features complete", now(), len(results), len(thirds))


if __name__ == "__main__":
    main()

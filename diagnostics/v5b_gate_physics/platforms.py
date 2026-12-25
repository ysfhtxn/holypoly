"""Signal-only selectors and frozen read-level comparisons on archived v5 frames."""

import csv
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from alignment import region_masks
from cohort import FILE, NT, check, sha
from interventions import INSERTIONS
from measures import save_table
from paired import MODELS

from holypoly.datasets.platform_quality_v2 import _stats
from holypoly.datasets.prepare_sequence import BOUNDARY_SOURCE, LABEL_SOURCE, VERSION

BACKGROUND = 96


def cut_for(row, stride, width):
    """Choose a central donor in the longest supported interval without using Gate."""
    spans = json.loads(row.matching_spans)
    start = row.chunk_start_sample
    if not spans:
        return 0, "no_matched_platform"
    if row.chunk_end_sample - start + max(INSERTIONS) * stride > width:
        return 0, "insufficient_padding"
    left, right = max(spans, key=lambda x: x[1] - x[0])
    lo = max(30, 2 * ((left - start + 2 * stride - 1) // (2 * stride)))
    hi = min(row.valid_frames - 30, (right - start) // stride)
    if hi - lo < INSERTIONS[0]:
        return 0, "short_interior"
    return lo + 2 * ((hi - lo - INSERTIONS[0]) // 4) + INSERTIONS[0], ""


def background(panel, path, digests, stride):
    """Use exact reference-head validation windows with provisional move boundaries."""
    check(sha(path) == digests["sequence_manifest"], "sequence manifest changed")
    selected = {}
    with path.open(newline="") as stream:
        for item in csv.DictReader(stream, delimiter="\t"):
            uid = item["read_id"]
            if uid not in panel.index:
                continue
            row = panel.loc[uid]
            start, end = int(item["chunk_start_sample"]), int(item["chunk_end_sample"])
            seq = item["sequence_target"]
            check(
                uid not in selected
                and item["split"] == "validation"
                and item["orientation"] == "forward"
                and item["manifest_version"] == VERSION
                and item["label_source"] == LABEL_SOURCE
                and item["boundary_source"] == BOUNDARY_SOURCE
                and item["source_manifest_sha256"] == digests["length_manifest"]
                and Path(item["pod5_path"]).name == row[FILE]
                and int(item["raw_signal_length"]) == row.chunk_end_sample
                and 0 <= start < end <= row.chunk_start_sample
                and seq
                and set(seq) <= set("ACGT"),
                "invalid or overlapping validation reference-head window",
            )
            reason = ""
            if re.search(r"A{5}|T{5}", seq):
                reason = "homopolymer_in_head"
            elif end - start < stride * BACKGROUND:
                reason = "short_head"
            selected[uid] = ((start + end - stride * BACKGROUND) // 2, reason)
    return [selected.get(uid, (0, "no_validation_head")) for uid in panel.index]


def select(panel, plan, seq=None):
    """Retain all read IDs including separate exclusion reasons for each probe."""
    cfg = plan["model_config"]
    stride = cfg["poly_stride"]
    width = plan["settings"]["chunk_size_samples"]
    rows = panel.assign(nt_per_unit=stride / panel.s_local.clip(*cfg["s_local_clamp"]))
    cuts = [cut_for(row, stride, width) for row in rows.itertuples()]
    rows["cut_frame"], rows["p2_reason"] = zip(*cuts, strict=True)
    if seq is not None:
        hits = background(rows, seq, plan["hashes"], stride)
        rows["head_start_sample"], rows["p3_reason"] = zip(*hits, strict=True)
        rows["p3_reason"] = rows.p2_reason.where(rows.p2_reason.ne(""), rows.p3_reason)
    return rows


def save_results(out, stage, df, metrics, strata=()):
    """Weight each read equally, recording skipped inputs in the denominator."""
    keys = ["model", NT, *strata]
    df = df.copy()
    df["supported"] = df.reason.eq("")
    for metric in metrics:
        if metric not in df:
            df[metric] = np.nan
    check(
        not df.duplicated(["read_id", *keys]).any()
        and not np.isinf(df[metrics].to_numpy(dtype=float)).any(),
        f"invalid or duplicate {stage} observations",
    )
    save_table(df, out / f"{stage}_reads.tsv")
    groups = df.groupby(keys, sort=False)
    summary = (
        groups[metrics]
        .mean()
        .join(groups.size().rename("n"))
        .join(groups.supported.sum().rename("supported"))
    )
    if stage == "p4":
        summary = summary.join(
            groups[["rho_mad", "rho_drift"]].count().add_suffix("_n")
        )
    summary = summary.reset_index()
    save_table(summary, out / f"{stage}_summary.tsv")
    print(stage, summary[summary[NT].eq(150)].round(4).to_string(index=False))


def windows(signal, inside, plan):
    """Split standardized samples into fully matched pA windows at the archived hop."""
    cfg = plan["settings"]["calibration"]
    norm = plan["standardisation"]
    width, hop = [
        round(cfg[key] * cfg["sample_rate_hz"] / 1000)
        for key in ("window_ms", "hop_ms")
    ]
    check(width >= 2 and hop >= 1, "invalid calibration windows")
    edges = np.flatnonzero(np.diff(np.r_[False, inside, False])).reshape(-1, 2)
    starts = [np.arange(a, b - width + 1, hop) for a, b in edges if b - a >= width]
    if not starts:
        return None
    ix = np.concatenate(starts)[:, None] + np.arange(width)
    _, mad, drift = _stats(signal[ix].astype(float) * norm["stdev"] + norm["mean"])
    return ix, mad, drift


def stability(row, gate, window):
    """Associate within-read Gate ranks and local current spread or drift."""
    result = dict(reason="", windows=0)
    if window is None:
        result["reason"] = (
            "short_platform" if row.platform_samples else "no_matched_platform"
        )
        return result
    ix, mad, drift = window
    values = gate[ix].mean(1)
    result.update(
        windows=len(ix),
        mean_mad_pa=mad.mean(),
        mean_drift_pa=drift.mean(),
        gate=values.mean(),
    )
    if len(ix) < 4:
        result["reason"] = "few_windows"
        return result
    for name, x in (("mad", mad), ("drift", drift)):
        if np.ptp(x) and np.ptp(values):
            rx, ry = pd.Series(x).rank(), pd.Series(values).rank()
            result["rho_" + name] = rx.corr(ry)
        else:
            result["rho_" + name] = np.nan
        low, high = np.quantile(x, [0.25, 0.75])
        if low < high:
            result[name + "_high_minus_low_gate"] = (
                values[x >= high].mean() - values[x <= low].mean()
            )
    if not np.ptp(values):
        result["reason"] = "constant_gate"
    elif not (np.ptp(mad) or np.ptp(drift)):
        result["reason"] = "constant_signal_metrics"
    return result


def physical(gate, rate, widths, inside, stride, unit):
    """Cross the native or provisional mask with learned or unit Rate, in nt."""
    # The model counts a final partial frame as a whole. The physical control uses
    # true sample counts and therefore divides every overlap by the full stride.
    overlap = (
        np.add.reduceat(inside.astype(float), np.r_[0, widths.cumsum()[:-1]]) / stride
    )
    for name, mask in (("native", gate), ("platform", overlap)):
        for kind, weights in (("learned", rate), ("unit", np.ones_like(rate))):
            supported = name == "native" or inside.any()
            yield dict(
                mask=name,
                rate=kind,
                reason="" if supported else "no_matched_platform",
                prediction_nt=unit * np.dot(mask, weights) if supported else np.nan,
            )


def analyze(rows, frames, refs, signals, plan, stages, out):
    """Use paired archived Gate and Rate without running either model again."""
    stride = plan["model_config"]["poly_stride"]
    groups = frames.groupby("read_id")
    stability_rows, frozen = [], []
    for k, row in enumerate(rows.itertuples()):
        part = groups.get_group(row.Index)
        widths, inside = region_masks(row, part, stride)
        window = windows(signals[k], inside, plan) if "p4" in stages else None
        for i, tag in enumerate(MODELS):
            gate, rate = (
                part[f"{key}_{i}"].to_numpy(float) for key in ("gate", "rate")
            )
            base = refs[tag].loc[row.Index]
            check(
                np.all((gate >= 0) & (gate <= 1) & (rate > 0))
                and np.isclose(
                    row.nt_per_unit * np.dot(gate, rate),
                    base.predicted_nt,
                    rtol=1e-5,
                    atol=0.001,
                ),
                "archived frame integral mismatch",
            )
            info = dict(
                read_id=row.Index, nominal_length_nt=row.nominal_length_nt, model=tag
            )
            if "p4" in stages:
                stability_rows.append(
                    dict(**info, **stability(row, np.repeat(gate, widths), window))
                )
            if "p5-frozen" in stages:
                for obs in physical(
                    gate, rate, widths, inside, stride, row.nt_per_unit
                ):
                    value = obs["prediction_nt"]
                    delta = value - row.nominal_length_nt
                    frozen.append(
                        dict(
                            **info,
                            **obs,
                            delta_nt=value - base.predicted_nt,
                            abs_diff_nt=abs(delta),
                            bias_nt=delta,
                            within10_pct=100.0 * (abs(delta) <= 10)
                            if np.isfinite(delta)
                            else np.nan,
                            shared_status=base.shared_status,
                        )
                    )
    if stability_rows:
        save_results(
            out,
            "p4",
            pd.DataFrame(stability_rows),
            [
                "windows",
                "mean_mad_pa",
                "mean_drift_pa",
                "gate",
                "rho_mad",
                "rho_drift",
                "mad_high_minus_low_gate",
                "drift_high_minus_low_gate",
            ],
        )
    if frozen:
        save_results(
            out,
            "p5_frozen",
            pd.DataFrame(frozen),
            ["prediction_nt", "delta_nt", "abs_diff_nt", "bias_nt", "within10_pct"],
            ["mask", "rate"],
        )

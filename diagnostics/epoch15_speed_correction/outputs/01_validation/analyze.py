"""Paired, frozen, validation-only denominator and frame diagnostics."""

import csv
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

RUN, OUT = sys.argv[1], Path(sys.argv[2]).resolve(strict=True)
WORK = Path(os.environ["HOLYPOLY_WORK_ROOT"]).resolve(strict=True)
assert OUT.parent == WORK / "results/training_evaluation"
SEED = 20261215
NBOOT = 2000
START = datetime.now(timezone.utc).isoformat()
P = json.loads((OUT / "provenance.json").read_text())
V = json.loads((OUT / "inference_check.json").read_text())
assert RUN == P["run"] and abs(V["target"] - V["batch_mae"]) < 1e-3
H = P["head"]
STRIDE = H["poly_stride"]
ALPHA = P["scalars"]["alpha"]
BETA = H["rate_beta"]
LO, HI = H["s_local_clamp"]
BASE = "original"
NAMES = [
    BASE,
    "selected_head",
    "nearest2",
    "all_head",
    "blend",
    "adaptive",
    "half",
    "stable",
    "constant",
]


def digest(path):
    """SHA-256 of an audit or derived file, for replay."""
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(name, df):
    """Export tabular evidence with explicit NA."""
    df.to_csv(OUT / (name + ".tsv"), sep="\t", index=False, na_rep="NA", mode="x")


def timing(df):
    """Check every validation window source and construct label-free speed variants."""
    summary = json.loads(
        (Path(P["files"]["length_manifest"]).parent / "summary.json").read_text()
    )
    folder = Path(summary["parent_dataset"]) / "timing"
    meta = json.loads((folder / "summary.json").read_text())
    ref = folder / "timing_reference.tsv"
    win = folder / "window_audit.tsv"
    assert meta["source_manifest_sha256"] == summary["source_length_sha256"]
    assert digest(ref) == meta["timing_table_sha256"] == summary["timing_table_sha256"]
    sample = []
    selected = {}
    ids = set(df.read_id)
    with ref.open() as f:
        for t in csv.DictReader(f, delimiter="\t"):
            if t["split"] == "test":
                break
            if t["reference_status"] != "ok":
                continue
            if t["split"] == "train":
                sample.append(float(t["reference_samples_per_base"]))
            elif t["read_id"] in ids:
                selected[t["read_id"]] = t
    assert (
        len(sample) == summary["length_split_counts"]["train"] and set(selected) == ids
    )
    s0 = float(np.median(sample))
    byid = {uid: [] for uid in ids}
    with win.open("rb") as f:
        header = f.readline().decode().strip().split("\t")
        for line in f:
            rid = line.split(b"\t", 1)[0].decode()
            if rid in ids:
                byid[rid].append(
                    dict(zip(header, line.decode().rstrip("\r\n").split("\t")))
                )
    output = []
    for row in df.itertuples():
        refrow = selected[row.read_id]
        windows = byid[row.read_id]
        good = [w for w in windows if w["status"] == "ok"]
        picked = [w for w in good if w["selected"] == "1"]
        assert len(windows) == int(refrow["window_attempt_count"])
        assert len(good) == int(refrow["window_qc_pass_count"])
        assert len(picked) == int(refrow["window_valid_count"])
        rates = np.array([float(w["samples_per_base"]) for w in picked])
        logsd = float(np.log(rates).std())
        s = row.s_local
        reference = float(refrow["reference_samples_per_base"])
        assert abs(s - reference) < 1e-12 and reference == np.median(rates)
        assert np.float32(s) == np.float32(reference)
        s = float(np.float32(s))
        assert np.isclose(logsd, float(refrow["reference_log_rate_sd"]))
        before = sorted(
            [w for w in good if int(w["end_sample"]) <= row.chunk_start_sample],
            key=lambda w: -int(w["end_sample"]),
        )
        head_rates = [float(w["samples_per_base"]) for w in before]
        ok = len(before) >= 2
        near = float(np.median(head_rates[:2])) if ok else s
        central = float(np.median(head_rates)) if ok else s
        sd_near = float(np.log(head_rates[:2]).std()) if ok else np.nan
        # Inverse log-variance weighting with a fixed 5% log-SD floor.
        weight = (
            (logsd**2 + 0.05**2) / (logsd**2 + sd_near**2 + 2 * 0.05**2) if ok else 0.0
        )
        # Reliability shrinks high-dispersion reads towards the train median.
        reliability = 1 / (1 + (logsd / 0.15) ** 2)
        kept = [
            float(w["samples_per_base"])
            for w in picked
            if int(w["end_sample"]) <= row.chunk_start_sample
        ]
        preselected = float(np.median(kept)) if len(kept) >= 2 else s
        denoms = [
            s,
            preselected,
            near,
            central,
            np.sqrt(s * near),
            s ** (1 - weight) * near**weight,
            np.sqrt(s0 * s),
            s0 ** (1 - reliability) * s**reliability,
            s0,
        ]
        output.append(
            dict(
                preselected_fallback=int(len(kept) < 2),
                log_sd=logsd,
                near_log_sd=sd_near,
                near_weight=weight,
                head_windows=len(before),
                selected_cross=sum(
                    int(w["end_sample"]) > row.chunk_start_sample for w in picked
                ),
                near_gap_samples=(row.chunk_start_sample - int(before[0]["end_sample"]))
                if ok
                else np.nan,
                fallback=int(not ok),
                **{"s_" + k: v for k, v in zip(NAMES, np.clip(denoms, LO, HI))},
            )
        )
    return pd.DataFrame(output), dict(
        train_n=len(sample),
        s0=s0,
        timing_sha=digest(ref),
        audit_sha=digest(win),
        timing_dir=str(folder),
        validated_windows=sum(map(len, byid.values())),
    )


def segment(left, right, lo, hi, gate, rate, nt):
    """Fractionally apportion a crossing frame by raw overlap, including a short last frame."""
    overlap = np.maximum(0, np.minimum(hi, right) - np.maximum(lo, left))
    n = overlap.sum()
    return [
        n,
        np.dot(nt, overlap / (right - left)),
        np.dot(gate, overlap) / n if n else np.nan,
        np.dot(rate, overlap) / n if n else np.nan,
    ]


def integrate(df):
    """Separate duration, gate and rate deltas with a fixed order; split QC regions."""
    with np.load(OUT / "frames.npz", allow_pickle=False) as arch:
        g, r, idx = (
            arch["gate"].astype(float),
            arch["rate"].astype(float),
            arch["offsets"],
        )
    assert idx[-1] == len(g) == len(r) and np.array_equal(np.diff(idx), df.valid_frames)
    assert np.all((g >= 0) & (g <= 1)) and np.all(np.abs(r / ALPHA - 1) < BETA + 1e-6)
    items = []
    for i, row in enumerate(df.itertuples()):
        left = row.chunk_start_sample + np.arange(row.valid_frames) * STRIDE
        right = np.minimum(left + STRIDE, row.chunk_end_sample)
        assert 0 < right[-1] - left[-1] <= STRIDE
        gate, rate = g[idx[i] : idx[i + 1]], r[idx[i] : idx[i + 1]]
        rate_unit = STRIDE / row.s_original
        contrib = rate_unit * gate * rate
        duration = ALPHA * rate_unit * len(gate)
        dgate = ALPHA * rate_unit * (gate - 1).sum()
        drate = rate_unit * (gate * (rate - ALPHA)).sum()
        max_nt = duration * (1 + BETA)
        assert abs(duration + dgate + drate - contrib.sum()) < 1e-8
        result = dict(
            duration_nt=duration,
            gate_delta_nt=dgate,
            rate_delta_nt=drate,
            upper_nt=max_nt,
            gate_mean=gate.mean(),
            rate_mean=rate.mean(),
            gate_hi=(gate >= 0.99).mean(),
            gate_lo=(gate <= 0.01).mean(),
            rate_hi=((rate / ALPHA - 1) / BETA >= 0.99).mean(),
            rate_lo=((rate / ALPHA - 1) / BETA <= -0.99).mean(),
            weighted_rate=np.dot(gate, rate) / gate.sum() if gate.sum() > 0 else np.nan,
            cap_ratio=row.regression_length_nt / max_nt,
            frame_diff_nt=contrib.sum() - row.regression_length_nt,
        )
        if row.nominal_length_nt > 0:
            a, b = (
                row.platform_qc_candidate_start_sample,
                row.platform_qc_candidate_end_sample,
            )
            assert left[0] <= a < b <= right[-1]
            edges = [left[0], *np.linspace(a, b, 4), right[-1]]
            for region, lo, hi in zip(
                ("before", "early", "mid", "late", "after"), edges, edges[1:]
            ):
                values = segment(left, right, lo, hi, gate, rate, contrib)
                for col, v in zip(("samples", "nt", "gate", "rate"), values):
                    result[region + "_" + col] = v
            result["outside_nt"] = result["before_nt"] + result["after_nt"]
            result["inside_nt"] = sum(
                result[k + "_nt"] for k in ("early", "mid", "late")
            )
            assert (
                abs(result["inside_nt"] + result["outside_nt"] - contrib.sum()) < 1e-8
            )
            result["outside_fraction"] = (
                result["outside_nt"] / contrib.sum() if contrib.sum() > 0 else np.nan
            )
            result["platform_samples"] = b - a
            result["post_gate_change"] = result["late_gate"] - result["mid_gate"]
        items.append(result)
    return pd.DataFrame(items)


def sanity():
    """Synthetic split-frame and signal-end conservation test."""
    x = np.array([0, 6, 12])
    z = np.array([6, 12, 14])
    ones = np.ones(3)
    parts = [
        segment(x, z, l, h, ones, ones, ones)
        for l, h in [(0, 3), (3, 13), (13, 14), (14, 14)]
    ]
    assert np.allclose([p[1] for p in parts], [0.5, 2.0, 0.5, 0])
    assert np.isnan(parts[-1][2]) and parts[1][2] == 1
    assert sum(p[0] for p in parts) == 14


def rho(x, y):
    """Spearman with tie-averaged ranks, no SciPy dependency."""
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return np.corrcoef(pd.Series(x).rank(), pd.Series(y).rank())[0, 1]


def stats(target, y, s):
    """Weak agreement of raw predictions, including extremes."""
    e = y - target
    ae = abs(e)
    q = np.percentile(y, [5, 25, 50, 75, 95])
    return dict(
        n=len(e),
        mae=ae.mean(),
        median_ae=np.median(ae),
        bias=e.mean(),
        rmse=np.sqrt(np.mean(e**2)),
        sd=e.std(),
        p05=q[0],
        q25=q[1],
        median=q[2],
        q75=q[3],
        p95=q[4],
        iqr=q[3] - q[1],
        under10=(e < -10).sum(),
        over10=(e > 10).sum(),
        within1=(ae <= 1).mean(),
        within5=(ae <= 5).mean(),
        within10=(ae <= 10).mean(),
        rho_s=rho(s, e),
    )


def summarize(df):
    """Length-wise, speed-wise, and file-wise summaries. Bootstrap the same read pairs."""
    rng = np.random.default_rng(SEED)
    metrics, ci, strata, files = [], [], [], []
    groups = [("all", df), ("positive", df[df.target > 0]), *df.groupby("target")]
    for label, f in groups:
        t = f.target.to_numpy()
        y = f[["y_" + v for v in NAMES]].to_numpy()
        s = f.s_local.to_numpy()
        for j, name in enumerate(NAMES):
            metrics.append(dict(group=label, method=name, **stats(t, y[:, j], s)))
            if isinstance(label, str):
                continue
            for band, idx in f.groupby("speed_group").indices.items():
                strata.append(
                    dict(
                        group=label,
                        speed_group=band,
                        method=name,
                        median_s=np.median(s[idx]),
                        **stats(t[idx], y[idx, j], s[idx]),
                    )
                )
            for file_id, idx in f.groupby("pod5_file_id").indices.items():
                files.append(
                    dict(
                        group=label,
                        pod5=file_id,
                        method=name,
                        **stats(t[idx], y[idx, j], s[idx]),
                    )
                )
        # Identical draws by method. Read-level bootstrap is conditional on these files.
        err = y - t[:, None]
        ae = np.abs(err)
        indices = rng.integers(len(t), size=(NBOOT, len(t)), dtype=np.int32)
        for field, values in [
            ("mae", ae),
            ("within10", (ae <= 10).astype(float)),
            ("bias", err),
        ]:
            delta = values[:, 1:] - values[:, 0, None]
            for j, name in enumerate(NAMES[1:]):
                dist = delta[:, j][indices].mean(1)
                lo, hi = np.quantile(dist, [0.025, 0.975])
                ci.append(
                    dict(
                        group=label,
                        method=name,
                        metric=field,
                        delta=delta[:, j].mean(),
                        lo=lo,
                        hi=hi,
                    )
                )
        if not isinstance(label, str):

            def iqr(col):
                """Paired IQR bootstrap, using the same indices as the other metrics."""
                quart = np.quantile(col[indices], [0.25, 0.75], axis=1)
                return quart[1] - quart[0]

            base_iqr = iqr(y[:, 0])
            for j, name in enumerate(NAMES[1:], 1):
                interval = iqr(y[:, j]) - base_iqr
                change = np.ptp(np.quantile(y[:, j], [0.25, 0.75])) - np.ptp(
                    np.quantile(y[:, 0], [0.25, 0.75])
                )
                ci.append(
                    dict(
                        group=label,
                        method=name,
                        metric="iqr",
                        delta=change,
                        lo=np.quantile(interval, 0.025),
                        hi=np.quantile(interval, 0.975),
                    )
                )
    for name, table in zip(
        ("metrics", "paired_ci", "speed_quartiles", "by_file"),
        (metrics, ci, strata, files),
    ):
        save(name, pd.DataFrame(table))


def profiles(df):
    """Additive contributions, support, and saturation by residual and speed strata."""
    tab = []
    cols = "gate_mean rate_mean gate_hi gate_lo rate_hi rate_lo weighted_rate cap_ratio duration_nt gate_delta_nt rate_delta_nt upper_nt inside_nt outside_nt outside_fraction platform_samples before_nt after_nt early_gate mid_gate late_gate post_gate_change early_rate mid_rate late_rate".split()
    for nominal, g in df.groupby("target"):
        slices = [("all", g), *g.groupby("band"), *g.groupby("speed_group")]
        if nominal > 0:
            slices.extend(g.groupby("platform_qc_boundary_status"))
        for name, f in slices:
            out = dict(
                group=nominal,
                stratum=name,
                n=len(f),
                mean_s=f.s_local.mean(),
                median_s=f.s_local.median(),
                mean_prediction=f.y_original.mean(),
                median_prediction=f.y_original.median(),
                bias=f.e.mean(),
                mae=f.e.abs().mean(),
                within10=(f.e.abs() <= 10).mean(),
                count_under10=(f.e < -10).sum(),
                cap_under10=(f.upper_nt < nominal - 10).sum(),
                cap_under_target=(f.upper_nt < nominal).sum(),
                outside_over10=(f.outside_nt > 10).sum() if nominal else np.nan,
            )
            for k in cols:
                out[k + "_n"] = f[k].count()
                out[k + "_mean"] = f[k].mean()
                out[k + "_median"] = f[k].median() if out[k + "_n"] else np.nan
            tab.append(out)
    save("integral_summary", pd.DataFrame(tab))


def match(df):
    """Greedy nearest control per file, nominal group, direction; no reuse within contrast."""
    cols = [
        "s_local",
        "y_original",
        "duration_nt",
        "gate_delta_nt",
        "rate_delta_nt",
        "gate_mean",
        "weighted_rate",
        "platform_samples",
        "inside_nt",
        "outside_nt",
        "after_nt",
        "post_gate_change",
    ]
    pairs = []
    for (length, pod), f in df[df.target > 0].groupby(["target", "pod5_file_id"]):
        controls = f[f.band == "within"]
        for side in ["under", "over"]:
            cases = f[f.band == side]
            distances = np.abs(
                np.log(cases.s_local.to_numpy()[:, None] / controls.s_local.to_numpy())
            )
            pool = np.argwhere(distances <= np.log(1.02))
            used, seen = set(), set()
            for i, j in sorted(pool, key=lambda ij: distances[tuple(ij)]):
                if i in used or j in seen:
                    continue
                used.add(i)
                seen.add(j)
                a, b = cases.iloc[i], controls.iloc[j]
                pairs.append(
                    dict(
                        group=length,
                        side=side,
                        case=a.read_id,
                        control=b.read_id,
                        pod5=pod,
                        speed_log_gap=distances[i, j],
                        **{"d_" + c: a[c] - b[c] for c in cols},
                    )
                )
    data = pd.DataFrame(pairs)
    save("pairs", data)
    summary = data.groupby(["group", "side"]).mean(numeric_only=True)
    summary["n"] = data.groupby(["group", "side"]).size()
    save("matched_contrasts", summary.reset_index())


def run():
    """Read only previously cached validation values. Do not fit any model."""
    sanity()
    df = pd.read_csv(OUT / "validation.tsv", sep="\t")
    assert (
        df.read_id.is_unique and len(df) == V["n"] and set(df.split) == {"validation"}
    )
    assert (
        hashlib.sha256(("\n".join(df.read_id) + "\n").encode()).hexdigest()
        == P["order_sha256"]
    )
    assert (df.prediction_status == "ok").all() and (
        df.training_length_nt == df.nominal_length_nt
    ).all()
    df["target"] = df.nominal_length_nt.astype(int)
    speeds, audit = timing(df)
    df = pd.concat([df, speeds], axis=1)
    print("timing validated", audit, flush=True)
    df = pd.concat([df, integrate(df)], axis=1)
    for name in NAMES:
        df["y_" + name] = df.regression_length_nt * (df.s_original / df["s_" + name])
        assert np.isfinite(df["y_" + name]).all()
    df["e"] = df.y_original - df.target
    df["band"] = np.select([df.e < -10, df.e > 10], ["under", "over"], default="within")
    df["speed_group"] = ""
    df["s_local"] = df["s_local"].astype("float32").astype(float)
    for t, f in df.groupby("target"):
        parts = np.searchsorted(np.percentile(f.s_local, [25, 50, 75]), f.s_local)
        df.loc[f.index, "speed_group"] = ["Q" + str(i + 1) for i in parts]
    check = dict(
        validation_mae=df.e.abs().mean(),
        max_frame_diff_nt=df.frame_diff_nt.abs().max(),
        max_cap_excess_nt=(df.y_original - df.upper_nt).max(),
        fallback=int(df.fallback.sum()),
        selected_head_fallback=int(df.preselected_fallback.sum()),
        crossing_or_later=int((df.selected_cross > 0).sum()),
        seed=SEED,
        draws=NBOOT,
        speed_methods=NAMES,
        pandas=pd.__version__,
        numpy=np.__version__,
        input_hashes={
            k: digest(OUT / k) for k in ["frames.npz", "validation.tsv", "analyze.py"]
        },
        analysis_start=START,
        **audit,
    )
    assert check["max_frame_diff_nt"] < 1e-3 and check["max_cap_excess_nt"] < 1e-3
    assert abs(check["validation_mae"] - P["selection_mae"]) < 1e-3
    print("integrals checked", check, flush=True)
    save("reads", df)
    profiles(df)
    match(df)
    summarize(df)
    confusion = df.groupby(["label_status", "shared_status"], as_index=False).size()
    save("status", confusion)
    check["analysis_end"] = datetime.now(timezone.utc).isoformat()
    with (OUT / "analysis_check.json").open("x") as f:
        json.dump(check, f, indent=2)
    print("analysis complete", check["analysis_end"])


if __name__ == "__main__":
    run()

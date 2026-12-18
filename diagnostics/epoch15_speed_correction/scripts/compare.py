"""Paired post-processing for the selected checkpoint. No fitting or exclusions."""

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from locked import denominators, digest, fixed_config, load_rows, read

METHODS = ("original", "half", "stable")
SEED = 20261215
NBOOT = 2000


def summarize(group, method, frame):
    """Compare raw regression with the nominal target, without status gating."""
    valid = frame.loc[frame.prediction_status == "ok"]
    y = valid[method].to_numpy()
    t = valid.nominal_length_nt.to_numpy()
    e = y - t
    a = np.abs(e)
    q25, med, q75 = np.percentile(y, [25, 50, 75])
    return dict(
        group=group,
        method=method,
        selected=len(frame),
        n=len(y),
        failures=len(frame) - len(y),
        mae=a.mean(),
        median_ae=np.median(a),
        rmse=np.sqrt(np.mean(e**2)),
        bias=e.mean(),
        within1=np.mean(a <= 1),
        within5=np.mean(a <= 5),
        within10=np.mean(a <= 10),
        sd=e.std(),
        median=med,
        q25=q25,
        q75=q75,
        iqr=q75 - q25,
        below=int(np.sum(e < -10)),
        above=int(np.sum(e > 10)),
        median_s=valid.s_local.median(),
        median_log_sd=valid.log_sd.median(),
        rho_s=valid.s_local.rank().corr(
            (valid[method] - valid.nominal_length_nt).rank()
        )
        if np.ptp(e) > 0 and valid.s_local.nunique() > 1
        else np.nan,
    )


def paired(group, frame, rng):
    """Resample identical read IDs for each contrast. Positive values are increases."""
    v = frame.loc[frame.prediction_status == "ok"]
    y = v[list(METHODS)].to_numpy()
    e = y - v.nominal_length_nt.to_numpy()[:, None]
    indices = rng.integers(len(e), size=(NBOOT, len(e)), dtype=np.int32)
    for field, values in [
        ("mae", abs(e)),
        ("within10", (abs(e) <= 10).astype(float)),
        ("bias", e),
        ("iqr", y),
    ]:
        if field == "iqr" and group in ("all", "positive"):
            continue
        if field == "iqr":
            dist = np.array(
                [
                    np.ptp(np.quantile(col[indices], [0.25, 0.75], axis=1), axis=0)
                    for col in values.T
                ]
            )
            obs = np.ptp(np.quantile(values, [0.25, 0.75], axis=0), axis=0)
        else:
            dist = np.array([col[indices].mean(axis=1) for col in values.T])
            obs = values.mean(axis=0)
        for j, i in [(1, 0), (2, 0), (2, 1)]:
            lo, hi = np.percentile(dist[j] - dist[i], [2.5, 97.5])
            yield dict(
                group=group,
                method=METHODS[j],
                reference=METHODS[i],
                field=field,
                delta=obs[j] - obs[i],
                lo=lo,
                hi=hi,
            )


def apply_locked(df, s0, clamp):
    """Apply the same coordinate-free denominator transforms to both cohorts."""
    ok = df.prediction_status == "ok"
    assert df.read_id.is_unique and df.split.eq("test").all()
    assert df.label_source.eq("construct_nominal_weak_supervision").all()
    assert df.loc[~ok, "failure_reason"].notna().all()
    den = np.array(
        [denominators(r.s_local, r.log_sd, s0, clamp) for r in df.loc[ok].itertuples()]
    )
    raw = df.loc[ok, "regression_length_nt"].to_numpy()
    for j, method in enumerate(METHODS):
        df.loc[ok, "speed_" + method] = den[:, j]
        df.loc[ok, method] = raw * (den[:, 0] / den[:, j])
    assert np.isfinite(df.loc[ok, list(METHODS)]).all().all()
    df["quartile"] = ""
    for _, sub in df.loc[ok].groupby("nominal_length_nt"):
        cuts = np.percentile(sub.s_local, [25, 50, 75])
        df.loc[sub.index, "quartile"] = [
            "Q" + str(k + 1) for k in np.searchsorted(cuts, sub.s_local)
        ]
    return df


def same_run(path, archive, prov):
    """Verify the test export, ID disjointness, coordinates, and timing inputs."""
    cfg = prov["joint_config"]
    summary = read(path / "summary.json")
    assert summary["split"] == "test" and not summary["partial_evaluation"]
    assert summary["epoch"] == 15 and summary["global_step"] == prov["global_step"]
    assert (
        summary["joint_config"] == cfg
        and summary["checkpoint"] == prov["files"]["checkpoint"]
    )
    df = pd.read_csv(path / "predictions.tsv", sep="\t", float_precision="round_trip")
    assert len(df) == summary["selected_reads"] == 6999
    ids = set(df.read_id)
    rows = {}
    assert digest(cfg["length_manifest"]) == cfg["length_manifest_sha256"]
    assert digest(cfg["sequence_manifest"]) == cfg["sequence_manifest_sha256"]
    for r in load_rows(cfg["length_manifest"]):
        if r["read_id"] in ids:
            assert r["split"] == "test" and r["read_id"] not in rows
            rows[r["read_id"]] = r
    assert set(rows) == ids
    assert not any(
        r["read_id"] in ids and r["split"] != "test"
        for r in load_rows(cfg["sequence_manifest"])
    )
    hist = read(archive / "analysis_check.json")
    tpath = Path(hist["timing_dir"]) / "timing_reference.tsv"
    assert digest(tpath) == hist["timing_sha"]
    clocks = {
        t["read_id"]: t
        for t in load_rows(tpath)
        if t["split"] == "test" and t["read_id"] in ids
    }
    assert set(clocks) == ids
    for v in df.itertuples():
        r, t = rows[v.read_id], clocks[v.read_id]
        assert (
            v.nominal_length_nt == v.training_length_nt == float(r["nominal_length_nt"])
        )
        assert (
            v.chunk_start_sample
            == int(r["chunk_start_sample"])
            == int(r["head_boundary_sample"])
        )
        assert (
            v.chunk_end_sample
            == int(r["chunk_end_sample"])
            == int(t["raw_signal_length"])
        )
        assert t["reference_status"] == "ok"
        assert np.float32(t["reference_samples_per_base"]) == np.float32(r["s_local"])
    df["pod5_file_id"] = [rows[x]["pod5_file_id"] for x in df.read_id]
    df["s_local"] = [float(np.float32(rows[x]["s_local"])) for x in df.read_id]
    df["log_sd"] = [float(clocks[x]["reference_log_rate_sd"]) for x in df.read_id]
    return df, summary["metrics"]


def replay(archive, s0, clamp):
    """Check against both previously generated validation columns."""
    data = pd.read_csv(archive / "reads.tsv", sep="\t", float_precision="round_trip")
    assert len(data) == 6996 and data.split.eq("validation").all()
    den = np.array(
        [denominators(x.s_local, x.log_sd, s0, clamp) for x in data.itertuples()]
    )
    estimates = data.y_original.to_numpy()[:, None] * (den[:, 0, None] / den)
    error = np.abs(estimates - data[["y_" + k for k in METHODS]].to_numpy()).max()
    assert error < 1e-8
    return float(error)


def main():
    """Write a new paired run with separate results per cohort."""
    parser = argparse.ArgumentParser()
    parser.add_argument("outputs", type=Path)
    parser.add_argument("testdir", type=Path)
    args = parser.parse_args()
    outputs = args.outputs
    archive = outputs / "01_validation"
    prov, s0, clamp = fixed_config(archive)
    start = datetime.now(UTC).isoformat()
    max_diff = replay(archive, s0, clamp)
    print("Archived validation difference", max_diff, flush=True)
    df, expected = same_run(args.testdir, archive, prov)
    ext = outputs / "03_other_run"
    others = pd.read_csv(ext / "forward.tsv", sep="\t", float_precision="round_trip")
    assert len(others) == 700 and not set(others.read_id).intersection(df.read_id)
    for folder, cohort in [(outputs / "02_same_run_test", df), (ext, others)]:
        data = apply_locked(cohort, s0, clamp)
        groups = [("all", data), ("positive", data[data.nominal_length_nt > 0])] + [
            (str(int(label)), f) for label, f in data.groupby("nominal_length_nt")
        ]
        rng = np.random.default_rng(SEED)
        m = pd.DataFrame([summarize(g, k, f) for g, f in groups for k in METHODS])
        if folder == ext:
            assert (
                max((data[k] - data["direct_" + k]).abs().max() for k in METHODS[1:])
                < 1e-3
            )
        else:
            for k in (
                "mae",
                "median_ae",
                "rmse",
                "bias",
                "within1",
                "within5",
                "within10",
            ):
                key = (
                    k + "_nt"
                    if k[:6] != "within"
                    else k.replace("within", "within_") + "nt_fraction"
                )
                assert abs(m.iloc[0][k] - expected[key]) < 1e-8
        ci = pd.DataFrame([row for g, f in groups for row in paired(g, f, rng)])
        byfile = pd.DataFrame(
            [
                dict(pod5_file_id=pid, **summarize(g, k, sub))
                for g, f in groups
                for pid, sub in f.groupby("pod5_file_id")
                for k in METHODS
            ]
        )
        quart = pd.DataFrame(
            [
                dict(speed_quartile=q, **summarize(g, k, sub))
                for g, f in groups[2:]
                for q, sub in f.groupby("quartile")
                if q
                for k in METHODS
            ]
        )
        cols = [
            "read_id",
            "split",
            "pod5_file_id",
            "nominal_length_nt",
            "label_status",
            "label_source",
            "prediction_status",
            "failure_reason",
            "s_local",
            "log_sd",
            "quartile",
            *("speed_" + k for k in METHODS),
            *METHODS,
        ]
        for name, rows in [
            ("predictions", data[cols]),
            ("metrics", m),
            ("paired_ci", ci),
            ("metrics_by_file", byfile),
            ("speed_quartiles", quart),
        ]:
            rows.to_csv(
                folder / (name + ".tsv"), sep="\t", index=False, mode="x", na_rep="NA"
            )
        print(
            folder,
            m[m.group.isin(["positive", "150"])][
                ["group", "method", "mae", "within10", "bias", "iqr"]
            ]
            .round(4)
            .to_string(index=False),
        )
    outcome = dict(
        started=start,
        finished=datetime.now(UTC).isoformat(),
        command=sys.argv,
        seed=SEED,
        draws=NBOOT,
        numpy=np.__version__,
        pandas=pd.__version__,
        s0=s0,
        clamp=clamp,
        replay_max_difference=max_diff,
        checkpoint_sha=prov["sha256"]["checkpoint"],
        source={
            p.name: digest(p)
            for p in [
                Path(__file__),
                Path(__file__).with_name("locked.py"),
                outputs.parent / "PROTOCOL.md",
                args.testdir / "predictions.tsv",
                args.testdir / "summary.json",
                ext / "forward.tsv",
            ]
        },
    )
    with (outputs / "04_comparison" / "audit.json").open("x") as f:
        json.dump(outcome, f, indent=2)


if __name__ == "__main__":
    main()

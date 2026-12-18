"""Read-paired diagnostics, length standardization and platform integrals."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from compare import METHODS, NBOOT, summarize
from locked import denominators, digest, fixed_config, read
from transfer import LENGTHS, SEED, now

ALL = (*METHODS, "half_run", "stable_run", "half_matched", "stable_matched")
POS = LENGTHS[1:]


def table(path):
    """Load exported values without rounding across tolerance cutoffs."""
    return pd.read_csv(path, sep="\t", float_precision="round_trip")


def save(folder, filename, rows):
    """Save tabular results, with explicit missing entries."""
    pd.DataFrame(rows).to_csv(
        folder / (filename + ".tsv"), sep="\t", index=False, na_rep="NA", mode="x"
    )


def groups(df):
    """Keep valid zero labels separate from missing predictions."""
    yield "all", df
    yield "positive", df.loc[df.nominal_length_nt.gt(0)]
    for n, g in df.groupby("nominal_length_nt"):
        yield str(int(n)), g


def correct(df, fixed, run, matched, clamp):
    """Apply global centres (or training-file centre) without using read labels."""
    df = df.copy()
    valid = df.prediction_status.eq("ok")
    x = df.loc[valid]
    assert df.read_id.is_unique and df.loc[~valid, "failure_reason"].notna().all()
    for suffix, ref in [("", fixed), ("_run", run), ("_matched", matched)]:
        centres = np.broadcast_to(ref, (len(df),))[valid.to_numpy()]
        den = np.stack(
            [
                denominators(s, sd, c, clamp)
                for s, sd, c in zip(x.s_local, x.log_sd, centres, strict=True)
            ]
        )
        for j, m in enumerate(("half", "stable"), 1):
            y = x.original.to_numpy() * den[:, 0] / den[:, j]
            if m + suffix in df:
                np.testing.assert_allclose(y, x[m + suffix], atol=1e-4, rtol=1e-6)
            df.loc[valid, m + suffix] = y
            df.loc[valid, "speed_" + m + suffix] = den[:, j]
    return df


def contrasts(cohort, stage, df, rng):
    """Reuse each bootstrap draw across centres, conditioning on calibration."""
    for group, g in groups(df):
        if group not in ("positive", "60", "150"):
            continue
        g = g[g.prediction_status.eq("ok")]
        ids = rng.integers(len(g), size=(NBOOT, len(g)), dtype=np.int32)
        for m in ("half", "stable"):
            for other in (m + "_run", m + "_matched"):
                e1 = (g[other] - g.nominal_length_nt).to_numpy()
                e0 = (g[m] - g.nominal_length_nt).to_numpy()
                for field, v in [
                    ("mae", abs(e1) - abs(e0)),
                    ("within10", (abs(e1) <= 10) * 1.0 - (abs(e0) <= 10)),
                    ("bias", e1 - e0),
                ]:
                    lo, hi = np.percentile(v[ids].mean(axis=1), [2.5, 97.5])
                    yield dict(
                        cohort=cohort,
                        stage=stage,
                        group=group,
                        method=other,
                        reference=m,
                        field=field,
                        n=len(v),
                        delta=v.mean(),
                        lo=lo,
                        hi=hi,
                    )


def read_data(folder, rng):
    """Verify historic B timing and separate calibration IDs."""
    _, fixed, clamp = fixed_config(folder.parent / "01_validation")
    audit = read(folder / "collection.json")
    fwd = table(folder / "forward.tsv")
    file_centres = table(folder / "A_train_centres.tsv").set_index("pod5_file_id")[
        "median"
    ]
    bcentre = read(folder / "centres.json")["b_train_centre"]
    btime = table(folder / "B_time.tsv")
    timing = btime[btime.nominal_length_nt.eq(60)].copy()
    timing["from_second"] = (timing.start_sec // 100) * 100
    save(
        folder,
        "time_60",
        timing.groupby(["cohort", "from_second"])
        .s_local.agg(["size", "median", "mean"])
        .reset_index(),
    )
    samples = {}
    centres = []
    calibration_ids = set()
    for src, prior in [("A", "02_same_run_test"), ("B", "03_other_run")]:
        a = table(folder / f"{src}_audit.tsv")
        cal = a[a.cohort.eq("calibration")]
        calibration_ids.update(cal.read_id)
        v = cal[cal.timing.eq("ok")].s_local.to_numpy()
        run = np.median(v)
        assert len(cal) == 700 and run == audit[src]["median"]
        for name, values in [("prefix", v)] + (
            [
                (
                    "legacy_train",
                    btime.loc[
                        btime.cohort.eq("legacy_train") & btime.timing.eq("ok"),
                        "s_local",
                    ].to_numpy(),
                )
            ]
            if src == "B"
            else []
        ):
            boot = np.median(rng.choice(values, (NBOOT, len(values))), axis=1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            centres.append(
                dict(
                    source=src,
                    setting=name,
                    n=len(values),
                    median=np.median(values),
                    lo=lo,
                    hi=hi,
                )
            )
        old = table(folder.parent / prior / "predictions.tsv")
        if src == "B":
            review = a[a.cohort.eq("old")].set_index("read_id").loc[old.read_id]
            for field in ("s_local", "log_sd", "nominal_length_nt"):
                np.testing.assert_allclose(old[field], review[field])
            old = old.merge(
                review[review.columns.difference(old.columns)],
                left_on="read_id",
                right_index=True,
                validate="1:1",
            )
        fresh = a[a.cohort.eq("fresh")].merge(
            fwd, on="read_id", how="left", validate="1:1"
        )
        assert len(fresh) == 840 and fresh.prediction_status.notna().all()
        for tag, df in [("old", old), ("fresh", fresh)]:
            match = (
                df.pod5_file_id.map(file_centres).to_numpy() if src == "A" else bcentre
            )
            samples[src + "_" + tag] = correct(df, fixed, run, match, clamp)
    ids = pd.concat([v.read_id for v in samples.values()])
    assert (
        ids.is_unique
        and not set(ids).intersection(calibration_ids)
        and len(calibration_ids) == 1400
    )
    assert not set(btime.loc[btime.cohort.eq("legacy_train"), "read_id"]).intersection(
        ids
    )
    print("centres", centres, flush=True)
    return samples, centres


def metric_rows(samples, rng):
    """Report micro estimates by stage, nominal group and mean called quality."""
    metrics, ci, quality, counts = [], [], [], []
    for name, df in samples.items():
        stages = {"published" if name.endswith("old") else "raw": df}
        if "qc_pass" in df:
            stages.update(head=df[df.seq_pass.eq(True)], qc=df[df.qc_pass.eq(True)])
            for n, g in df.groupby("nominal_length_nt"):
                counts.append(
                    dict(
                        cohort=name,
                        nt=int(n),
                        raw=len(g),
                        valid=int(g.prediction_status.eq("ok").sum()),
                        head=int(g.seq_pass.sum()),
                        morphology=int(g.supported.eq(1).sum()),
                        preferred=int(g.platform.eq("preferred_suspected_poly").sum()),
                        qc=int(g.qc_pass.sum()),
                        qc_valid=int(
                            (g.qc_pass.eq(True) & g.prediction_status.eq("ok")).sum()
                        ),
                    )
                )
        for stage, sub in stages.items():
            for group, g in groups(sub):
                metrics.extend(
                    dict(cohort=name, stage=stage, **summarize(group, m, g))
                    for m in ALL
                )
            if "mean_q" in sub:
                pos = sub[sub.nominal_length_nt.gt(0)]
                for q, part in pos.groupby(
                    pd.cut(pos.mean_q, [0, 30, 40, 45, np.inf], right=False),
                    observed=True,
                ):
                    if part.prediction_status.eq("ok").any():
                        quality.extend(
                            dict(
                                cohort=name,
                                stage=stage,
                                q=str(q),
                                **summarize("positive", m, part),
                            )
                            for m in METHODS
                        )
            if stage != "head":
                ci.extend(contrasts(name, stage, sub, rng))
    return metrics, ci, quality, counts


def standardize(samples, rng):
    """Bootstrap within length. Recompute all nested stages from the same read draws."""
    fields = ("mae", "bias", "within10", "within5", "over10")
    stages = ("raw", "head", "qc")
    estimates = {}
    rows = []
    for name, df in samples.items():
        if name == "A_old":
            continue
        for n in POS:
            g = df.loc[df.nominal_length_nt.eq(n) & df.prediction_status.eq("ok")]
            draws = rng.integers(len(g), size=(NBOOT, len(g)), dtype=np.int32)
            weights = np.array(
                [np.bincount(x, minlength=len(g)) for x in draws], dtype=float
            )
            weights = np.vstack((np.ones((1, len(g))), weights))
            e = g[list(ALL)].to_numpy() - n
            values = np.stack((abs(e), e, abs(e) <= 10, abs(e) <= 5, e > 10), axis=-1)
            masks = (
                np.ones(len(g)),
                g.seq_pass.to_numpy(dtype=float),
                g.qc_pass.to_numpy(dtype=float),
            )
            for stage, mask in zip(stages, masks, strict=True):
                w = weights * mask
                assert np.all(w.sum(1) > 0)
                estimates[name, stage, n] = (
                    (w / w.sum(1, keepdims=True)) @ values.reshape(len(g), -1)
                ).reshape(NBOOT + 1, len(ALL), len(fields))
    for n in (*POS, "macro"):
        parts = {
            (name, stage): np.mean(
                [estimates[name, stage, k] for k in (POS if n == "macro" else [n])],
                axis=0,
            )
            for name in ("A_fresh", "B_fresh", "B_old")
            for stage in stages
        }
        for stage in stages:
            parts["B_minus_A", stage] = (
                parts["B_fresh", stage] - parts["A_fresh", stage]
            )
        for name in ("A_fresh", "B_fresh", "B_old", "B_minus_A"):
            for left, right in [("qc", "raw"), ("qc", "head"), ("head", "raw")]:
                parts[name, left + "_minus_" + right] = (
                    parts[name, left] - parts[name, right]
                )
        for (name, stage), matrix in parts.items():
            lo, hi = np.percentile(matrix[1:], [2.5, 97.5], axis=0)
            for j, m in enumerate(ALL):
                for k, field in enumerate(fields):
                    rows.append(
                        dict(
                            group=n,
                            cohort=name,
                            stage=stage,
                            method=m,
                            field=field,
                            estimate=matrix[0, j, k],
                            lo=lo[j, k],
                            hi=hi[j, k],
                        )
                    )
    return rows


def integral(g, r, start, end, a, b, d):
    """Distribute valid frame integrals across raw half-open intervals."""
    left = start + np.arange(len(g)) * 6
    right = np.minimum(left + 6, end)
    assert 0 < right[-1] - left[-1] <= 6 and start <= a < b <= end
    values = (g * r) * (6 / d)

    def amount(x, y):
        """Assign by raw overlap, including short last frame."""
        return np.dot(
            values,
            np.maximum(0, np.minimum(right, y) - np.maximum(left, x)) / (right - left),
        )

    before, inside, after = amount(start, a), amount(a, b), amount(b, end)
    assert abs(before + inside + after - values.sum()) < 1e-7
    return before, inside, after


def sixty(folder, samples):
    """Separate platform evidence from QC and replay on the historical 60 nt group."""
    with np.load(folder / "frames.npz", allow_pickle=False) as frames:
        index = np.r_[0, np.cumsum(frames["counts"])]
        gate, rate = frames["gate"].astype(float), frames["rate"].astype(float)
        idx = {
            uid: slice(index[i], index[i + 1]) for i, uid in enumerate(frames["ids"])
        }
    assert len(idx) == 340 and index[-1] == len(gate) == len(rate)
    details = []
    for name, df in samples.items():
        if name == "A_old":
            continue
        for row in df[df.nominal_length_nt.eq(60)].itertuples():
            section = idx[row.read_id]
            g, r = gate[section], rate[section]
            units = 6 * np.dot(g, r)
            for m in ALL:
                d = (
                    np.clip(row.s_local, 4, 60)
                    if m == "original"
                    else getattr(row, "speed_" + m)
                )
                pred = getattr(row, m)
                assert abs(units / d - pred) < 0.001
                state = "high" if pred > 70 else ("low" if pred < 50 else "within")
                result = dict(
                    cohort=name,
                    read_id=row.read_id,
                    method=m,
                    nt=pred,
                    state=state,
                    original=row.original,
                    added=pred > 70 and row.original <= 70,
                    resolved=pred <= 70 and row.original > 70,
                    s_local=row.s_local,
                    log_sd=row.log_sd,
                    external_speed=row.external_speed,
                    denominator=d,
                    raw_samples=row.raw_samples,
                    raw_over_speed=row.raw_samples / row.s_local,
                    effective_duration=row.raw_samples / d,
                    mean_q=row.mean_q,
                    gate=g.mean(),
                    weighted_rate=np.dot(g, r) / g.sum() if g.sum() > 0 else np.nan,
                    platform=row.platform,
                    qc=row.qc_pass,
                    supported=row.supported,
                    boundary=row.boundary,
                    left=row.left,
                    right=row.right,
                    start=row.start,
                    end=row.end,
                    replay_error=abs(pred - units / d),
                )
                if row.supported == 1:
                    before, inside, after = integral(
                        g, r, row.start, row.end, row.left, row.right, d
                    )
                    result.update(
                        before=before,
                        inside=inside,
                        after=after,
                        outside=before + after,
                        platform_samples=row.right - row.left,
                        platform_over_speed=(row.right - row.left) / row.s_local,
                        inside_high=inside > 70,
                        front_samples=row.left - row.start,
                        tail_samples=row.end - row.right,
                    )
                details.append(result)
    d = pd.DataFrame(details)
    summary = []
    for (name, m, state), g in d.groupby(["cohort", "method", "state"]):
        unique = g[g.supported.eq(1)]
        cols = [
            "nt",
            "original",
            "s_local",
            "log_sd",
            "raw_samples",
            "raw_over_speed",
            "gate",
            "weighted_rate",
            "external_speed",
            "before",
            "inside",
            "after",
            "outside",
            "platform_samples",
            "platform_over_speed",
            "tail_samples",
            "front_samples",
        ]
        summary.append(
            dict(
                cohort=name,
                method=m,
                state=state,
                n=len(g),
                added=g.added.sum(),
                resolved=g.resolved.sum(),
                qc=g.qc.sum(),
                unique=len(unique),
                multiple=(g.supported > 1).sum(),
                unsupported=g.supported.eq(0).sum(),
                two_sided=g.boundary.eq("two_sided_signal_support").sum(),
                inside_high=int(unique.inside.gt(70).sum()),
                outside_over10=int(unique.outside.gt(10).sum()),
                mean_outside=unique.outside.mean(),
                **g[cols].median().to_dict(),
            )
        )
    return d, summary


def refresh_summary(folder):
    """Rebuild only the 60-nt aggregate after checking the per-read output."""
    cohorts = dict(
        tuple(table(folder / "predictions.tsv").groupby("cohort", sort=False))
    )
    audit = folder.parent / "06_sixty_audit"
    details, summary = sixty(audit, cohorts)
    pd.testing.assert_frame_equal(
        table(audit / "integrals.tsv"), details, check_dtype=False
    )
    save(audit, "summary", summary)


def main():
    """Compute the transfer and 60-nt audit reports independently of fine-tuning."""
    folder = Path(sys.argv[1]).resolve(strict=True)
    audit = folder.parent / "06_sixty_audit"
    start = now()
    rng = np.random.default_rng(SEED)
    cohorts, centres = read_data(folder, rng)
    metrics, ci, quality, counts = metric_rows(cohorts, rng)
    macro = standardize(cohorts, rng)
    details, summary = sixty(audit, cohorts)
    print("max absolute frame error", details.replay_error.max(), flush=True)
    for name, data in [
        ("calibration", centres),
        ("metrics", metrics),
        ("paired", ci),
        ("by_quality", quality),
        ("counts", counts),
        ("standardized", macro),
    ]:
        save(folder, name, data)
    save(
        folder,
        "predictions",
        pd.concat(
            [x.assign(cohort=name) for name, x in cohorts.items()], ignore_index=True
        ),
    )
    save(audit, "integrals", details)
    save(audit, "summary", summary)
    save(
        audit,
        "extremes",
        details.sort_values("nt", ascending=False)
        .groupby(["cohort", "method"])
        .head(5),
    )
    with (folder / "analysis.json").open("x") as f:
        json.dump(
            dict(
                start=start,
                end=now(),
                script=digest(__file__),
                seed=SEED,
                draws=NBOOT,
                command=sys.argv,
                numpy=np.__version__,
                pandas=pd.__version__,
                max_frame_error=details.replay_error.max(),
                frames=digest(audit / "frames.npz"),
                inputs={
                    name: digest(folder / name)
                    for name in [
                        "A_audit.tsv",
                        "B_audit.tsv",
                        "forward.tsv",
                        "centres.json",
                        "collection.json",
                        "B_time.tsv",
                    ]
                },
            ),
            f,
            indent=2,
        )


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "--summary":
        refresh_summary(Path(sys.argv[1]))
    else:
        main()

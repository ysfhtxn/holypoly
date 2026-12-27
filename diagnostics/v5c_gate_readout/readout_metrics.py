"""Calibration-only choices and separate evaluation for the two frozen endpoints."""

from contextlib import ExitStack

import numpy as np
import pandas as pd
import torch
from cohort import CLASSES, NT, check
from gate_profiles import native_anchor
from insertions import observe
from measures import save_table
from window_metrics import ID

WEIGHTS = tuple(i / 10 for i in range(11))
ZERO = "zero_nt"
PRESENT = "poly_present"
FAIL = "failure"


def natural_replay(job, model, tag, batches):
    """Extract both three-class logits and early pooled features on natural inputs."""
    enc = model.basecaller.encoder
    layers = list(enc.transformer_encoder.children())
    modules = {"conv": enc.conv, "transformer_1": layers[0], "transformer_3": layers[2]}
    results = []
    for start, rows, raw, speed in batches:
        features = {}
        counts = torch.tensor(
            (rows.valid_frames.to_numpy() + 1) // 2, device=speed.device
        )
        with ExitStack() as stack:
            if "p3" in job.stages:
                for name, layer in modules.items():

                    def grab(
                        _module,
                        _inputs,
                        states,
                        key=name,
                        counts=counts,
                        features=features,
                    ):
                        """Average valid [B,T,C] tokens, excluding the zero suffix."""
                        valid = (
                            torch.arange(states.shape[1], device=states.device)[None, :]
                            < counts[:, None]
                        )
                        features[key] = (
                            states.masked_fill(~valid[..., None], 0).sum(1)
                            / counts[:, None]
                        )

                    stack.enter_context(layer.register_forward_hook(grab))
            obs = observe(model, raw, rows.samples.to_numpy(), speed)
        native_anchor(obs, rows, tag)
        features.update(
            location=obs.out.location.status_logits, length=obs.out.length.status_logits
        )
        results.append({k: t.cpu().numpy() for k, t in features.items()})
        if start % 512 == 0 or start + len(rows) == len(job.natural):
            print(tag, "validation", start + len(rows), "/", len(job.natural))
    matrices = {k: np.concatenate([r[k] for r in results]) for k in results[0]}
    check(
        all(
            len(v) == len(job.natural) and np.isfinite(v).all()
            for v in matrices.values()
        ),
        "missing or nonfinite readouts",
    )
    return tag, matrices


def balanced(zero, calls):
    """Score both weak classes equally. Failure counts as a miss in either group."""
    return (np.mean(calls[zero] == ZERO) + np.mean(calls[~zero] == PRESENT)) / 2


def threshold(scores, zero):
    """Pick a high-is-zero threshold using only the calibration half."""
    order = np.argsort(-scores, kind="stable")
    values = scores[order]
    labels = zero[order]
    check(
        labels.any() and (~labels).any() and np.isfinite(values).all(),
        "invalid calibration",
    )
    n_zero = labels.sum()
    n_pos = len(labels) - n_zero
    gain = labels.cumsum() * n_pos - (~labels).cumsum() * n_zero
    ends = np.flatnonzero(np.r_[values[1:] != values[:-1], True])
    best = ends[gain[ends].argmax()]
    return values[best] if gain[best] > 0 else np.nextafter(values[0], np.inf)


def scores_for_features(rows, matrices):
    """Compare two signal features to centroid projections fitted on calibration."""
    cal = rows.role.eq("calibration").to_numpy()
    zero = rows[NT].eq(0).to_numpy()
    yield "signal_mad_pa", rows.signal_mad_pa.to_numpy()
    yield "negative_platform_coverage", -rows.platform_coverage.to_numpy()
    for key in ("conv", "transformer_1", "transformer_3"):
        x = matrices[key].astype(float)
        direction = x[cal & zero].mean(0) - x[cal & ~zero].mean(0)
        norm = np.linalg.norm(direction)
        yield key, x @ (direction / norm if norm > 0 else direction)


def fusion(loc, length, weight):
    """Three-way argmax with both original branches, including failure."""
    check(
        0 <= weight <= 1 and loc.shape == length.shape and loc.shape[1] == len(CLASSES),
        "invalid status readouts",
    )
    return np.asarray(CLASSES)[(weight * loc + (1 - weight) * length).argmax(1)]


def variants(rows, tag, matrices):
    """Choose only on calibration, breaking ties toward equal branch weights."""
    cal = rows.role.eq("calibration").to_numpy()
    zero = rows[NT].eq(0).to_numpy()
    tests = []
    for w in WEIGHTS:
        calls = fusion(matrices["location"], matrices["length"], w)
        if w == 0.5:
            check(
                np.array_equal(calls, rows[tag + "_status"]),
                "equal-weight status drift",
            )
        tests.append((w, calls, balanced(zero[cal], calls[cal])))
    best = max(tests, key=lambda a: (a[2], -abs(a[0] - 0.5)))
    for w, calls, score in tests:
        name = {0: "length", 1: "location", 0.5: "equal"}.get(w, f"location_{w:.1f}")
        yield name, w, calls, score
    yield "calibrated", *best


def status_summary(df):
    """Count all evaluation rows and separately report V5-A hard negatives."""
    zero = df[NT].eq(0)
    hard = df.zero_control.eq("hard_negative")
    calls = df.status
    good = calls.eq(ZERO)
    return dict(
        n=len(df),
        zero_n=int(zero.sum()),
        positive_n=int((~zero).sum()),
        zero_called=int(good[zero].sum()),
        positive_called_zero=int(good[~zero].sum()),
        failures=int(calls.eq(FAIL).sum()),
        hard_n=int(hard.sum()),
        hard_called_zero=int(good[hard].sum()),
        balanced_agreement=balanced(zero.to_numpy(), calls.to_numpy()),
    )


def decode(prediction, calls):
    """Simulate a zero override. Failure produces no usable prediction."""
    check(np.isin(calls, CLASSES).all(), "unknown status")
    return np.where(calls == FAIL, np.nan, np.where(calls == ZERO, 0.0, prediction))


def length_summary(df):
    """Summarize construct-relative deviations and count gains and harm explicitly."""
    raw = (df.raw_nt - df[NT]).abs()
    error = df.output_nt - df[NT]
    ae = error.abs()
    return dict(
        n=len(df),
        valid_n=int(ae.notna().sum()),
        failures=int(ae.isna().sum()),
        nominal_mae=ae.mean(),
        nominal_bias=error.mean(),
        median_abs_nt=ae.median(),
        **{f"within_{tol}": ae.le(tol).mean() for tol in (1, 5, 10)},
        improves=int(ae.lt(raw).sum()),
        worsens=int(ae.gt(raw).sum()),
        positive_harmed=int((df[NT].gt(0) & ae.gt(raw)).sum()),
        positive_called_zero=int((df[NT].gt(0) & df.status.eq(ZERO)).sum()),
        zero_corrected=int((df[NT].eq(0) & df.status.eq(ZERO) & raw.gt(10)).sum()),
    )


def archive_baseline(job):
    """Use all archived weak-label validation scores without mixing in old logits."""
    if "p3" in job.stages:
        frame = job.full
        result = frame.groupby(
            [NT, frame.zero_control.fillna("positive")], dropna=False
        ).agg(
            n=(NT, "size"),
            median_mad_pa=("signal_mad_pa", "median"),
            median_coverage=("platform_coverage", "median"),
        )
        save_table(result.reset_index(), job.out / "p3_archive.tsv")
    if "p5" in job.stages:
        records = []
        for tag, _ in job.arms:
            frame = job.full.assign(
                raw_nt=job.full[tag + "_predicted_nt"], status=job.full[tag + "_status"]
            )
            for variant, values in (
                ("raw", frame.raw_nt),
                ("equal", decode(frame.raw_nt, frame.status)),
            ):
                for length, group in frame.assign(output_nt=values).groupby(NT):
                    records.append(
                        dict(
                            model=tag,
                            variant=variant,
                            nominal_length_nt=length,
                            **length_summary(group),
                        )
                    )
        save_table(pd.DataFrame(records), job.out / "p5_archive_by_length.tsv")


def evaluate(job, natural):
    """Keep choices and paired evaluation scores auditable by read, class and tier."""
    archive_baseline(job)
    rows = job.natural
    cal = rows.role.eq("calibration").to_numpy()
    zero = rows[NT].eq(0).to_numpy()
    base = rows.loc[~cal, [NT, "zero_control", "quality_tier"]].reset_index()
    blocks = {s: [] for s in job.stages if s in ("p3", "p4", "p5")}
    reports = {s: [] for s in blocks}
    logits = []
    for tag, matrices in natural:
        if "p3" in blocks:
            for feature, scores in scores_for_features(rows, matrices):
                cut = threshold(scores[cal], zero[cal])
                calls = np.where(scores >= cut, ZERO, PRESENT)
                group = base.assign(
                    model=tag,
                    feature=feature,
                    score=scores[~cal],
                    threshold=cut,
                    status=calls[~cal],
                )
                blocks["p3"].append(group)
                reports["p3"].append(
                    dict(
                        model=tag,
                        feature=feature,
                        threshold=cut,
                        calibration_agreement=balanced(zero[cal], calls[cal]),
                        **status_summary(group),
                    )
                )
        if not ({"p4", "p5"} & set(blocks)):
            continue
        logits.append(
            rows[[NT, "role"]]
            .reset_index()
            .assign(
                model=tag,
                **{
                    f"{k}_{c}": matrices[k][:, i]
                    for k in ("location", "length")
                    for i, c in enumerate(CLASSES)
                },
            )
        )
        raw = rows[tag + "_predicted_nt"].to_numpy()[~cal]
        for name, w, calls, score in variants(rows, tag, matrices):
            group = base.assign(
                model=tag, variant=name, location_weight=w, status=calls[~cal]
            )
            if "p4" in blocks:
                blocks["p4"].append(group)
                reports["p4"].append(
                    dict(
                        model=tag,
                        variant=name,
                        location_weight=w,
                        calibration_agreement=score,
                        **status_summary(group),
                    )
                )
            if "p5" in blocks:
                output = group.assign(raw_nt=raw, output_nt=decode(raw, calls[~cal]))
                blocks["p5"].append(output)
                reports["p5"].append(
                    dict(
                        model=tag,
                        variant=name,
                        location_weight=w,
                        **length_summary(output),
                    )
                )
        if "p5" in blocks:
            baseline = base.assign(
                model=tag,
                variant="raw",
                location_weight=np.nan,
                status="regression_only",
                raw_nt=raw,
                output_nt=raw,
            )
            blocks["p5"].append(baseline)
            reports["p5"].append(
                dict(
                    model=tag,
                    variant="raw",
                    location_weight=np.nan,
                    **length_summary(baseline),
                )
            )
    if logits:
        save_table(pd.concat(logits, ignore_index=True), job.out / "status_logits.tsv")
    for stage, tables in blocks.items():
        df = pd.concat(tables, ignore_index=True)
        keys = ["model", "feature" if stage == "p3" else "variant"]
        check(
            not df.duplicated([ID, *keys]).any()
            and not df[ID].isin(rows.index[cal]).any()
            and df.groupby(keys).size().eq(len(base)).all(),
            "bad evaluation coverage",
        )
        save_table(df, job.out / f"{stage}_reads.tsv")
        save_table(pd.DataFrame(reports[stage]), job.out / f"{stage}_summary.tsv")
        for field, label in ((NT, "length"), ("quality_tier", "tier")):
            columns = [*keys, field]
            records = []
            for key, g in df.groupby(columns, sort=False):
                stats = (
                    length_summary(g)
                    if stage == "p5"
                    else dict(
                        n=len(g),
                        called_zero=int(g.status.eq(ZERO).sum()),
                        failures=int(g.status.eq(FAIL).sum()),
                        positive_called_zero=int(
                            (g.status.eq(ZERO) & g[NT].gt(0)).sum()
                        ),
                    )
                )
                records.append(dict(zip(columns, key, strict=True), **stats))
            save_table(pd.DataFrame(records), job.out / f"{stage}_by_{label}.tsv")

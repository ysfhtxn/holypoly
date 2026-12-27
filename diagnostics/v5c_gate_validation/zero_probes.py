"""Archived combinations and out-of-fold zero probes using validation only."""

import numpy as np
import pandas as pd
from cohort import FILE, NT, check
from duration_tables import MODELS
from measures import save_table
from readout_metrics import FAIL, PRESENT, ZERO, decode, length_summary, threshold
from window_metrics import ID

EARLY = ("conv", "transformer_1")
SINGLE = ("signal_mad_pa", "negative_platform_coverage", *EARLY)
JOINT = {
    "signal_pair": (0, 1),
    "encoder_pair": (2, 3),
    "all_four": (0, 1, 2, 3),
    **{
        f"omit_{name}": tuple(j for j in range(4) if j != i)
        for i, name in enumerate(SINGLE)
    },
}
META = [
    NT,
    FILE,
    "quality_tier",
    "zero_control",
    "samples",
    "s_local",
    "signal_mad_pa",
    "platform_coverage",
]


def file_splits(rows):
    """Hold out every read from one file, excluding it from all fitted quantities."""
    check(rows[FILE].nunique() >= 2 and rows[FILE].notna().all(), "need distinct files")
    for name in sorted(rows[FILE].unique()):
        held = rows[FILE].eq(name).to_numpy()
        train = ~held
        check(rows.loc[train, NT].eq(0).nunique() == 2, "single-class file complement")
        yield name, train, held


def by_group(frame, keys, measure):
    """Summarize observed strata, retaining the group keys in each record."""
    return pd.DataFrame(
        [
            dict(zip(keys, key, strict=True), **measure(g))
            for key, g in frame.groupby(keys, sort=False, dropna=False)
        ]
    )


def binary(df):
    """Keep both error directions, failures, and hard-negative denominators."""
    zero = df[NT].eq(0)
    hard = df.zero_control.eq("hard_negative") & zero
    called = df.status.eq(ZERO)
    correct = np.where(zero, called, df.status.eq(PRESENT))
    return dict(
        n=len(df),
        zero_n=zero.sum(),
        positive_n=(~zero).sum(),
        zero_called=called[zero].sum(),
        zero_missed=df.status[zero].eq(PRESENT).sum(),
        positive_called_zero=called[~zero].sum(),
        failures=df.status.eq(FAIL).sum(),
        hard_n=hard.sum(),
        hard_called_zero=called[hard].sum(),
        balanced_agreement=(correct[zero].mean() + correct[~zero].mean()) / 2
        if zero.any() and (~zero).any()
        else np.nan,
    )


def combine(rows, model, feature, calls):
    """Retain failed endpoint status even when the binary detector would answer."""
    raw = rows[model + "_predicted_nt"].to_numpy()
    old = rows[model + "_status"].to_numpy()
    status = np.where(old == FAIL, FAIL, calls)
    if feature == "raw":
        status = np.where(old == FAIL, FAIL, "regression_only")
        output = np.where(old == FAIL, np.nan, raw)
    else:
        output = decode(raw, status)
    return (
        rows[META]
        .reset_index()
        .assign(
            model=model,
            feature=feature,
            raw_nt=raw,
            original_status=old,
            status=status,
            output_nt=output,
            zero_missed=rows[NT].eq(0).to_numpy() & (status == PRESENT),
            false_zero=rows[NT].gt(0).to_numpy() & (status == ZERO),
            failure=status == FAIL,
        )
    )


def length_metrics(group):
    """Report the contribution of zero vs nonzero predictions to the net gain."""
    raw_hit = (group.raw_nt - group[NT]).abs().le(10)
    hit = (group.output_nt - group[NT]).abs().le(10)
    delta = hit.astype(int) - raw_hit.astype(int)
    zero = group[NT].eq(0)
    return dict(
        **length_summary(group),
        zero_n=zero.sum(),
        positive_n=(~zero).sum(),
        zero_hit_gain=delta[zero].sum(),
        positive_hit_gain=delta[~zero].sum(),
        positive_within_10=hit[~zero].mean(),
    )


def archived(job):
    """P0 and P2. Preserve stage VII decisions on its evaluation side."""
    rows = job.natural[job.natural.role.eq("evaluation")]
    blocks = []
    for model in MODELS:
        original = rows[model + "_status"].to_numpy()
        for name in ("raw", "shared"):
            blocks.append(combine(rows, model, name, original))
        for name in SINGLE:
            mask = job.calls.model.eq(model) & job.calls.feature.eq(name)
            calls = job.calls[mask].set_index(ID)
            check(calls.index.is_unique, "duplicate stage VII decisions")
            calls = calls.loc[rows.index]
            check(
                calls[NT].equals(rows[NT])
                and calls.status.isin([ZERO, PRESENT]).all()
                and np.array_equal(
                    calls.status.eq(ZERO), calls.score >= calls.threshold
                ),
                "misaligned stage VII decisions",
            )
            blocks.append(combine(rows, model, name, calls.status.to_numpy()))
    df = pd.concat(blocks, ignore_index=True)
    keys = ["model", "feature"]
    if "p0" in job.stages:
        save_table(df, job.out / "p0_reads.tsv")
        for suffix, extra in (
            ("summary", []),
            ("by_length", [NT]),
            ("by_tier", ["quality_tier"]),
        ):
            save_table(
                by_group(df, keys + extra, length_metrics), job.out / f"p0_{suffix}.tsv"
            )
    if "p2" in job.stages:
        audit = df[df.feature.ne("raw")].copy()
        audit["error"] = np.select(
            [audit.failure, audit.false_zero, audit.zero_missed],
            ["failure", "positive_called_zero", "zero_called_present"],
            default="ok",
        )
        groups = {
            "all": np.ones(len(audit), dtype=bool),
            "hard_negative": audit.zero_control.eq("hard_negative"),
            "positive_20_40": audit[NT].between(1, 40),
            "tier_3": audit.quality_tier.eq("tier_3"),
            "tier_3_short": audit.quality_tier.eq("tier_3") & audit[NT].between(1, 40),
        }
        summary = [
            by_group(audit.loc[mask], keys, binary).assign(subgroup=name)
            for name, mask in groups.items()
            if mask.any()
        ]
        save_table(pd.concat(summary), job.out / "p2_summary.tsv")
        save_table(
            by_group(audit, keys + [NT, "quality_tier"], binary),
            job.out / "p2_by_length_tier.tsv",
        )
        save_table(audit[audit.error.ne("ok")], job.out / "p2_errors.tsv")
        save_table(
            audit[audit.zero_control.eq("hard_negative")],
            job.out / "p2_hard_negatives.tsv",
        )


def project(rows, matrices, train):
    """Fit directions and centering on the training side, then transform both sides."""
    zero = rows[NT].eq(0).to_numpy()
    check(zero[train].any() and (~zero[train]).any(), "need both calibration groups")
    scores = [rows.signal_mad_pa.to_numpy(), -rows.platform_coverage.to_numpy()]
    for name in EARLY:
        x = matrices[name].astype(float)
        direction = x[train & zero].mean(0) - x[train & ~zero].mean(0)
        norm = np.linalg.norm(direction)
        scores.append(x @ (direction / norm if norm > 0 else direction))
    scores = np.column_stack(scores)
    check(np.isfinite(scores).all(), "nonfinite early readout")
    center = scores[train].mean(0)
    sd = scores[train].std(0)
    z = (scores - center) / np.where(sd > 0, sd, 1.0)
    z[:, sd == 0] = 0
    return dict(zip(SINGLE, scores.T, strict=True)) | {
        name: z[:, cols].mean(1) for name, cols in JOINT.items()
    }


def fit_fold(rows, matrices, fold, train, held, features):
    """Fit one score threshold per feature, publishing held-out predictions only."""
    check(np.array_equal(train, ~held) and held.any(), "invalid split")
    zero = rows[NT].eq(0).to_numpy()
    scores = project(rows, matrices, train)
    base = rows.loc[held, [NT, FILE, "quality_tier", "zero_control"]].reset_index()
    for name in features:
        values = scores[name]
        cut = threshold(values[train], zero[train])
        yield base.assign(
            feature=name,
            fold=fold,
            calibration_n=train.sum(),
            threshold=cut,
            score=values[held],
            status=np.where(values[held] >= cut, ZERO, PRESENT),
        )


def check_projection(job, fixed):
    """Quantify any replay drift against the archived early evaluation scores."""
    records = []
    for model in MODELS:
        for feature in EARLY:
            old = job.calls[(job.calls.model == model) & (job.calls.feature == feature)]
            new = fixed[fixed.feature == feature].set_index(ID)
            old = old.set_index(ID)
            check(old.index.is_unique, "duplicate stage VII scores")
            old = old.loc[new.index]
            delta = (new.score - old.score).abs()
            records.append(
                dict(
                    model=model,
                    feature=feature,
                    max_score_delta=delta.max(),
                    max_cut_delta=(new.threshold - old.threshold).abs().max(),
                    calls_changed=(old.status != new.status).sum(),
                )
            )
    drift = pd.DataFrame(records)
    save_table(drift, job.out / "projection_check.tsv")
    check(
        drift.max_score_delta.le(1e-4).all() and drift.max_cut_delta.le(1e-4).all(),
        "early projection drift against stage VII",
    )


def validate_probes(job, matrices):
    """P1/P3. Separate file-held-out estimates from fixed-role comparisons."""
    rows = job.natural
    features = (*SINGLE, *JOINT) if "p3" in job.stages else SINGLE
    folds = [
        part
        for split in file_splits(rows)
        for part in fit_fold(rows, matrices, *split, features)
    ]
    cross = pd.concat(folds, ignore_index=True)
    check(
        not cross.duplicated([ID, "feature"]).any()
        and cross.groupby("feature").size().eq(len(rows)).all()
        and cross.fold.eq(cross[FILE]).all(),
        "bad held-out coverage",
    )
    train = rows.role.eq("calibration").to_numpy()
    fixed = pd.concat(
        list(fit_fold(rows, matrices, "calibration", train, ~train, features)),
        ignore_index=True,
    )
    if len(rows) == len(job.full):
        check_projection(job, fixed)
    if "p1" in job.stages:
        singles = cross[cross.feature.isin(SINGLE)]
        save_table(singles, job.out / "p1_reads.tsv")
        save_table(by_group(singles, ["feature"], binary), job.out / "p1_summary.tsv")
        save_table(
            by_group(singles, ["feature", FILE], binary), job.out / "p1_by_file.tsv"
        )
        errors = singles.status.eq(ZERO) != singles[NT].eq(0)
        save_table(singles[errors], job.out / "p1_errors.tsv")
        lengths = []
        for name, g in singles.groupby("feature"):
            for tag in MODELS:
                combo = combine(rows.loc[g[ID]], tag, name, g.status.to_numpy())
                lengths.append(dict(model=tag, feature=name, **length_metrics(combo)))
        save_table(pd.DataFrame(lengths), job.out / "p1_length.tsv")
    if "p3" in job.stages:
        df = pd.concat(
            [
                fixed.assign(protocol="fixed_roles"),
                cross.assign(protocol="leave_file_out"),
            ],
            ignore_index=True,
        )
        keys = ["protocol", "feature"]
        save_table(df, job.out / "p3_reads.tsv")
        save_table(by_group(df, keys, binary), job.out / "p3_summary.tsv")
        save_table(by_group(df, [*keys, FILE], binary), job.out / "p3_by_file.tsv")
        save_table(by_group(df, [*keys, NT], binary), job.out / "p3_by_length.tsv")

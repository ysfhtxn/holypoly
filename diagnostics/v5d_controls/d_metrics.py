"""V5-D. Matched C2/C5 controls, early zero readout, and long-read audit."""

import numpy as np
import pandas as pd
from ceiling_metrics import compare, summarize
from cohort import FILE, NT, check
from measures import save_table
from readout_metrics import FAIL, PRESENT, ZERO, threshold

# The second block repeats the entire 150 nt factorial with a 100 nt cap.
GRID = (
    ("p0", "local", 1.0),
    ("p1", "reliable", 1.0),
    ("p2", "local", 0.50),
    ("p2", "local", 0.25),
    ("p3", "reliable", 0.50),
    ("p3", "reliable", 0.25),
)
ARMS = {
    f"d{i + offset}": dict(
        stage=stage if cap == 150 else "p4",
        baseline=baseline,
        stream=stream,
        cap_nt=cap,
        timing=timing,
        zero_nt_length_weight=weight,
        rate_beta=0.0,
    )
    for offset, cap, baseline, stream in (
        (0, 150, "c2", "original"),
        (6, 100, "c5", "holdout100"),
    )
    for i, (stage, timing, weight) in enumerate(GRID)
}
FOCUS = "short_at_both_speeds"


def detector(frame, vectors, cap):
    """Fit a held-file early readout with zero and in-cap positive examples only."""
    x = vectors.astype(float)
    check(x.ndim == 2 and len(x) == len(frame) and np.isfinite(x).all(), "bad features")
    zero = frame[NT].eq(0).to_numpy()
    parts = []
    for name in sorted(frame[FILE].unique()):
        held = frame[FILE].eq(name).to_numpy()
        train = ~held & frame[NT].le(cap).to_numpy()
        check((zero & train).any() and (~zero & train).any(), "missing class")
        direction = x[train & zero].mean(0) - x[train & ~zero].mean(0)
        norm = np.linalg.norm(direction)
        score = x @ (direction / norm if norm > 0 else direction)
        cut = threshold(score[train], zero[train])
        parts.append(
            frame.loc[held, [FILE, NT]].assign(
                cap_nt=cap,
                calibration_n=train.sum(),
                max_fit_nt=frame.loc[train, NT].max(),
                score=score[held],
                threshold=cut,
                early_status=np.where(score[held] >= cut, ZERO, PRESENT),
            )
        )
    return pd.concat(parts, verify_integrity=True).loc[frame.index]


def combine(scores, calls, focus):
    """Preserve failures, the original regression, and early calls separately."""
    check(
        scores.index.is_unique
        and scores.index.equals(calls.index)
        and scores[[FILE, NT]].equals(calls[[FILE, NT]]),
        "unpaired zero calls",
    )
    status = calls.early_status.mask(scores.shared_status.eq(FAIL), FAIL)
    return scores.assign(
        status=status,
        early_status=calls.early_status,
        combined_nt=scores.predicted_nt.mask(status.eq(ZERO), 0).mask(status.eq(FAIL)),
        focus=scores.index.isin(focus),
    )


def strata(rows):
    """Return explicit denominators. The 199-read cohort is fixed by stage X."""
    yield "all", rows
    yield "positive", rows[rows[NT].gt(0)]
    for nt, group in rows.groupby(NT):
        yield f"nt_{int(nt)}", group
    for key in ("quality_tier", "speed_reliability", FILE):
        for value, group in rows.groupby(key, dropna=False):
            yield f"{key}={value}", group
    yield "prior_short", rows[rows.focus]


def describe(rows, ref):
    """Compare two arms on the same reads with separate raw and combined outputs."""
    check(rows.index.equals(ref.index) and rows[NT].equals(ref[NT]), "unpaired arms")
    records = []
    for mode, col in (("raw", "predicted_nt"), ("early_zero", "combined_nt")):
        status = "shared_status" if mode == "raw" else "status"
        value = rows[col].mask(rows[status].eq(FAIL))
        old = ref[col].mask(ref[status].eq(FAIL))
        data = rows.assign(output_nt=value, reference_nt=old, status=rows[status])
        for name, frame in strata(data):
            if frame.empty:
                continue
            part = compare(frame)
            # Keep both denominators when two arms have different failure masks.
            hit = (frame.output_nt - frame[NT]).abs().le(10)
            prev = (frame.reference_nt - frame[NT]).abs().le(10)
            part.update(
                gained10=(hit & ~prev).sum(),
                lost10=(prev & ~hit).sum(),
                gain_pp=100 * (hit.mean() - prev.mean()),
                paired_n=(frame.output_nt.notna() & frame.reference_nt.notna()).sum(),
                positive_called_zero=(frame[NT].gt(0) & frame.status.eq(ZERO)).sum(),
                zero_missed=(frame[NT].eq(0) & frame.status.eq(PRESENT)).sum(),
                shared_wrong=frame.shared_status.ne(frame.label_status).sum(),
                mean_gate_frames=frame.gate_sum.mean(),
                alpha=frame.alpha.iloc[0],
            )
            records.append(dict(mode=mode, group=name, **part))
    return pd.DataFrame(records)


def pairings(arms):
    """Contrast speed, weight and cap separately with the other factors fixed."""
    for key, spec in arms.items():
        for ref, control in arms.items():
            same = spec["timing"] == control["timing"]
            weight = spec["zero_nt_length_weight"] == control["zero_nt_length_weight"]
            cap = spec["cap_nt"] == control["cap_nt"]
            if weight and cap and not same and spec["timing"] == "reliable":
                yield key, ref, "timing"
            if same and cap and not weight and control["zero_nt_length_weight"] == 1:
                yield key, ref, "zero_weight"
            if same and weight and not cap and spec["cap_nt"] == 100:
                yield key, ref, "cap"


def enrich_long(rows, extra, plan):
    """P5. Quantify support at fixed stride without extrapolating missing signal."""
    extra = extra.loc[rows.index]
    common = [
        NT,
        "samples",
        "valid_frames",
        "predicted_nt",
        "ceiling_short",
        "gate_under",
    ]
    check(
        rows.index.is_unique
        and extra.index.is_unique
        and rows[common].equals(extra[common])
        and rows[NT].eq(150).all(),
        "changed 150 nt archive",
    )
    cols = [
        "has_platform",
        "chunk_start_sample",
        "chunk_end_sample",
        "available_left_samples",
        "available_right_samples",
        "required_extra_samples",
        "left_gap_samples",
        "internal_gap_samples",
        "right_gap_samples",
        "uncertain_boundary",
        "move_anomaly",
        "multiple_platforms",
        "cross_head_platform",
        "endpoint",
    ]
    df = rows.join(extra[cols])
    focus = df.mechanism.eq(FOCUS)
    check(
        focus.equals(df.ceiling_short & df.train_median_max_nt.lt(140))
        and focus.any()
        and (~focus).any(),
        "changed duration-deficit cohort",
    )
    stride = plan["model_config"]["poly_stride"]
    upper = df.valid_frames * stride / df.s_used
    return df.assign(
        cohort=np.where(focus, FOCUS, "other_150"),
        required_open_alpha=140 / upper,
        maximum_alpha_one_nt=upper,
        still_short_alpha_one=upper.lt(140),
        required_max_speed=df.alpha * stride * df.valid_frames / 140,
        within_reliable=(df.reliable_nt - 150).abs().le(10) & df.status.ne(FAIL),
        right_has_room=df.available_right_samples.ge(df.required_extra_samples)
        & df.required_extra_samples.gt(0),
    )


def audit_summary(df):
    """Report missing evidence explicitly and retain the whole 150 nt comparator."""
    result = dict(
        n=len(df),
        failures=df.status.eq(FAIL).sum(),
        still_short_alpha_one=df.still_short_alpha_one.sum(),
        no_platform=(~df.has_platform).sum(),
        within_reliable=df.within_reliable.sum(),
        no_right_samples=df.available_right_samples.eq(0).sum(),
        right_has_room=df.right_has_room.sum(),
    )
    for key in (
        "candidate_ms",
        "valid_frames",
        "s_used",
        "platform_coverage",
        "required_extra_ms",
        "required_open_alpha",
        "required_max_speed",
        "internal_gap_samples",
        "left_gap_samples",
        "right_gap_samples",
    ):
        result["median_" + key] = df[key].median()
    for flag in (
        "right_edge_unknown",
        "internal_interruption",
        "uncertain_boundary",
        "move_anomaly",
        "multiple_platforms",
        "cross_head_platform",
    ):
        result[flag + "_yes"] = df[flag].eq(1).sum()
        result[flag + "_missing"] = df[flag].isna().sum()
    return result


def audit_long(df, out):
    """Publish the historical read audit independently of any training runs."""
    save_table(df.reset_index(), out / "p5_reads.tsv")
    save_table(df[df.cohort.eq(FOCUS)].reset_index(), out / "p5_focus.tsv")
    for name, keys in (
        ("summary", ["cohort"]),
        ("by_file", ["cohort", FILE]),
        ("by_speed", ["cohort", "speed_reliability"]),
        ("by_tier", ["cohort", "quality_tier"]),
    ):
        save_table(summarize(df, keys, audit_summary), out / f"p5_{name}.tsv")

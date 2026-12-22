"""Validation-only zeroing simulations on fixed, paired read predictions."""

import numpy as np
import pandas as pd
from cohort import CLASSES, FILE, NT, check, sha, table
from decision import summary
from measures import save_table

from holypoly.training.v5b_sampling import fingerprint

KEYS = [NT, FILE, "label_source", "label_status", "quality_tier", "speed_reliability"]


def read_predictions(path, tag, meta, labels=None):
    """Require the same ordered validation cohort and active shared predictions."""
    rows = table(path)
    check(
        rows.model.eq(tag).all()
        and rows.split.eq("validation").all()
        and rows.label_source.eq(meta["label_source"]).all()
        and fingerprint(rows.index) == meta["order"]
        and (labels is None or rows[KEYS].equals(labels))
        and rows.active_status.isin(CLASSES).all()
        and rows.active_status.equals(rows.shared_status)
        and rows.active_prob_zero_nt.between(0, 1).all()
        and rows.active_prob_zero_nt.equals(rows.prob_zero_nt)
        and np.isfinite(rows.predicted_nt).all()
        and rows.saved_nt.equals(rows.predicted_nt),
        f"invalid paired validation {path}",
    )
    return rows


def simulate(rows, thresholds):
    """Keep failures visible. Zero only active zero_nt calls meeting a fixed cutoff."""
    nt = rows[NT]
    valid = rows.active_status.ne("failure")
    zero = nt.eq(0)
    called = rows.active_status.eq("zero_nt")
    raw = rows.predicted_nt
    hit = valid & (raw - nt).abs().le(10)
    policies = {"raw": called & False, "argmax": called}
    for cutoff in thresholds:
        policies[f"p>={cutoff}"] = called & rows.active_prob_zero_nt.ge(cutoff)
    for policy, mask in policies.items():
        candidate = rows.assign(saved_nt=raw.mask(mask, 0.0))
        metrics = summary(candidate, "")
        diff = (candidate.saved_nt - nt).abs().where(valid)
        ok = diff.le(10)
        frame = pd.DataFrame(
            dict(
                n=1,
                failure=~valid,
                within_10=ok,
                mean_abs_nt=diff,
                zero_n=zero,
                zero_over_10=zero & diff.gt(10),
                positive_n=~zero,
                positive_low=~zero & valid & candidate.saved_nt.le(10),
                zero_gained=zero & ok & ~hit,
                positive_zeroed=~zero & mask,
                positive_lost=~zero & hit & ~ok,
            )
        )
        for field in ("zero_gained", "positive_zeroed", "positive_lost"):
            metrics[field] = int(frame[field].sum())
        metrics["net"] = metrics["zero_gained"] - metrics["positive_lost"]
        strata = []
        for key in (NT, "quality_tier", "speed_reliability", FILE):
            grouped = frame.groupby(rows[key], dropna=False)
            result = grouped.sum()
            result["mean_abs_nt"] = grouped.mean_abs_nt.mean()
            result["within_10_pct"] = 100 * result.within_10 / result.n
            strata.append(result.assign(stratum=key).rename_axis("value").reset_index())
        yield policy, metrics, pd.concat(strata, ignore_index=True)


def report(entries, meta, thresholds, folder):
    """Recompute raw metrics and all policies without fitting or saving a threshold."""
    labels = None
    summaries, details = [], []
    for name, (path, tag, digest) in entries.items():
        check(sha(path) == digest, f"prediction digest changed {path}")
        rows = read_predictions(path, tag, meta, labels)
        if labels is None:
            labels = rows[KEYS]
        for policy, stats, strata in simulate(rows, thresholds):
            stats.update(model=name, policy=policy)
            stats.pop("pooling")
            summaries.append(stats)
            details.append(strata.assign(model=name, policy=policy))
    results = pd.DataFrame(summaries)
    print(
        results[results.policy.eq("argmax")][
            [
                "model",
                "within_10_pct",
                "positive_within_10_pct",
                "zero_gained",
                "positive_lost",
                "net",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    if folder is not None:
        save_table(results, folder / "summary.tsv")
        save_table(pd.concat(details, ignore_index=True), folder / "strata.tsv")
    return results

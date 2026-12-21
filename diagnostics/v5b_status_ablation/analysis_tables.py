"""Validation-only frame associations and paired raw-length metrics."""

import numpy as np
import pandas as pd
from calibration import branch_metrics
from cohort import CLASSES, FILE, NT, check, read_json, sha, table
from decision import summary
from measures import save_table
from status_replay import compare

from holypoly.training.v5b_sampling import fingerprint


def archived(source, tag, receipt, plan):
    """Read one scored table after checking its digest, split and order."""
    path = source / tag / "reads.tsv"
    check(
        path.resolve() == path and sha(path) == receipt["sha256"]["reads.tsv"],
        f"changed scores for {tag}",
    )
    rows = table(path)
    check(
        fingerprint(rows.index) == plan["order_sha256"]
        and rows.split.eq("validation").all()
        and rows.label_source.eq(plan["label_source"]).all()
        and rows.valid_frames.gt(0).all()
        and rows.valid_frames.eq(rows.frames).all(),
        "invalid validation table",
    )
    return rows


def associations(rows, mode, edges):
    """Condition on nominal length and file to reduce composition confounding."""
    bins = pd.cut(rows.valid_frames, [0, *edges, np.inf], right=True)
    outputs = []
    for name, prefix in (("length", mode + "_length"), ("location", "location")):
        margin = rows[prefix + "_logit_zero_nt"] - rows[prefix + "_logit_poly_present"]
        called = rows[name + "_status"].eq("zero_nt")
        data = rows[[NT, FILE, "valid_frames"]].assign(
            called_zero=called,
            margin=margin,
            shared_zero=rows.shared_status.eq("zero_nt"),
            regression_low=rows.saved_nt.le(10),
            missed_10=(rows.saved_nt - rows[NT]).abs().gt(10),
            frame_bin=bins,
        )
        for keys in ([], [NT], [NT, FILE], [NT, "frame_bin"]):
            groups = data.groupby(keys, observed=True) if keys else [((), data)]
            for values, group in groups:
                key = values if isinstance(values, tuple) else (values,)
                fields = dict(zip(keys, key, strict=True))
                ranks = group[["valid_frames", "margin"]].rank()
                rho = ranks.corr().iloc[0, 1] if len(group) > 1 else np.nan
                outputs.append(
                    dict(
                        model=rows.model.iloc[0],
                        pooling=mode,
                        branch=name,
                        stratum="+".join(keys) or "all",
                        **fields,
                        n=len(group),
                        median_frames=group.valid_frames.median(),
                        zero_calls=group.called_zero.sum(),
                        zero_fraction=group.called_zero.mean(),
                        median_zero_margin=group.margin.median(),
                        spearman=rho,
                        shared_zero=group.shared_zero.sum(),
                        raw_le_10=group.regression_low.sum(),
                        raw_outside_10=group.missed_10.sum(),
                    )
                )
    return pd.DataFrame(outputs)


def bias_audit(rows, mode):
    """Substitute only the last-layer bias when exact bias-only rows exist."""
    logits = rows[[mode + "_length_logit_" + c for c in CLASSES]].to_numpy(np.float32)
    location = rows[["location_logit_" + c for c in CLASSES]].to_numpy(np.float32)
    biases = np.unique(logits[rows.bias_only.astype(bool)], axis=0)
    check(len(biases) <= 1, "inconsistent last-layer bias")
    full = (location + logits) / 2
    check(
        np.array_equal(np.array(CLASSES)[full.argmax(1)], rows.shared_status),
        "shared status changed",
    )
    zero = rows.length_status.eq("zero_nt")
    return dict(
        model=rows.model.iloc[0],
        n=len(rows),
        bias_only=rows.bias_only.sum(),
        length_zero=zero.sum(),
        nominal_zero_group=(zero & rows[NT].eq(0)).sum(),
        positive_group=(zero & rows[NT].gt(0)).sum(),
        max_frames_called_zero=rows.valid_frames[zero].max(),
        shared_flips_if_bias_only=(
            ((location + biases[0]).argmax(1) != full.argmax(1)).sum()
            if len(biases)
            else np.nan
        ),
    )


def frame_audit(source, plan, train, out, edges):
    """P0 uses only archived predictions, including the original C5 baseline."""
    probe = read_json(source / "probe.json")
    tabs, stats = [], []
    truth = None
    for tag, mode, receipt in [
        ("C_e5", "sum", probe["models"]["C_e5"]),
        ("control_sum", "sum", train["arms"]["sum"]),
        ("control_mean", "mean", train["arms"]["mean"]),
    ]:
        rows = archived(source, tag, receipt, plan)
        keys = rows[[NT, FILE, "label_status", "valid_frames"]]
        check(truth is None or keys.equals(truth), "different validation labels")
        truth = keys
        tabs.append(associations(rows, mode, edges))
        stats.append(bias_audit(rows, mode))
    audit = pd.DataFrame(stats)
    print(audit.to_string(index=False))
    if out is not None:
        save_table(pd.concat(tabs, ignore_index=True), out / "frames.tsv")
        save_table(audit, out / "bias.tsv")


def score(rows, model, pooling, policy, edit_rate):
    """Keep the native shared prediction and label the active read-level policy."""
    rows = rows.copy()
    rows["saved_nt"] = rows.predicted_nt
    rows["model"] = model
    branches, bins = branch_metrics(rows, pooling)
    current = rows.copy()
    if policy == "location":
        current["shared_status"] = rows.location_status
        loc = rows[["location_logit_" + c for c in CLASSES]].to_numpy(float)
        weights = np.exp(loc - loc.max(1, keepdims=True))
        current["prob_zero_nt"] = weights[:, 1] / weights.sum(1)
    else:
        check(policy == "shared", "unknown status policy")
    rows["active_status"] = current.shared_status
    rows["active_prob_zero_nt"] = current.prob_zero_nt
    rows["failure_reason"] = np.where(
        rows.active_status.eq("failure"), policy + "_status_failure", ""
    )
    stats = summary(current, pooling)
    stats.update(status_policy=policy, reference_edit_pct=100 * edit_rate)
    detail = compare(current, [])
    raw = detail.loc[detail.policy.eq("raw")].copy()
    raw["status_policy"] = policy
    raw["pooling"] = pooling
    return rows, stats, raw, pd.DataFrame(branches), pd.DataFrame(bins)


def paired(first, second):
    """Count entries and exits from the tolerance window on identical validation IDs."""
    check(
        first.index.equals(second.index) and first[NT].equals(second[NT]),
        "unpaired predictions",
    )

    def hits(rows):
        """Never count a failed prediction as within tolerance."""
        diff = (rows.predicted_nt - rows[NT]).abs()
        return diff.le(10) & rows.active_status.ne("failure")

    result = []
    ref, new = hits(first), hits(second)
    for label, ids in [("all", first.index), *first.groupby(NT).groups.items()]:
        a, b = ref.loc[ids], new.loc[ids]
        result.append(
            dict(
                reference=first.model.iloc[0],
                candidate=second.model.iloc[0],
                nominal_length_nt=label,
                n=len(ids),
                gained=(~a & b).sum(),
                lost=(a & ~b).sum(),
                net=b.sum() - a.sum(),
            )
        )
    return result


def publish(out, evaluations, pairs):
    """Write comparable tables after each complete set of validation jobs."""
    save_table(pd.DataFrame([v[1] for v in evaluations]), out / "summary.tsv")
    for index, filename in [(2, "by_length"), (3, "branches"), (4, "calibration")]:
        save_table(
            pd.concat([v[index] for v in evaluations], ignore_index=True),
            out / (filename + ".tsv"),
        )
    save_table(pd.DataFrame(pairs), out / "paired.tsv")

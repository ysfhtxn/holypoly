"""Held-out alpha simulations and the signed derivative of the archived Huber loss."""

import json

import numpy as np
import pandas as pd
from ceiling_metrics import KEYS, compare, summarize
from cohort import FILE, NT, check
from measures import save_table
from window_metrics import ID

# Each variant adds only observed covariates. Bin edges are fit inside its fold.
BINS = {"s_used": 4, "speed_log_sd": 2, "platform_coverage": 2, "valid_frames": 3}
METHODS = ("native", "unit", "global", "speed", "speed_signal", "speed_signal_duration")


def folds(rows):
    """Use the original VII roles and a separate leave-one-file-out protocol."""
    train = rows.role.eq("calibration")
    yield "fixed_roles", "calibration", train, ~train
    for name in sorted(rows[FILE].unique()):
        held = rows[FILE].eq(name)
        yield "leave_file_out", name, ~held, held


def multipliers(train, held, minimum):
    """Apply robust median target/prediction ratios with nested sparse-cell fallback."""
    check(
        len(train) and len(held) and not train.index.intersection(held.index).size,
        "empty or overlapping calibration fold",
    )
    ratios = train[NT] / train.predicted_nt
    check(np.isfinite(ratios).all() and ratios.gt(0).all(), "invalid calibration ratio")
    values = pd.DataFrame(index=held.index)
    values["native"] = 1.0
    values["unit"] = 1 / held.alpha
    values["global"] = ratios.median()
    info = []
    cuts = {}
    codes = [np.zeros(len(data), dtype=int) for data in (train, held)]
    names = {
        "speed_log_sd": "speed",
        "platform_coverage": "speed_signal",
        "valid_frames": "speed_signal_duration",
    }
    previous = "global"
    for key, count in BINS.items():
        edges = np.unique(np.quantile(train[key], np.arange(1, count) / count))
        cuts[key] = edges.tolist()
        for i, data in enumerate((train, held)):
            codes[i] = codes[i] * count + np.searchsorted(
                edges, data[key], side="right"
            )
        if key not in names:
            continue
        name = names[key]
        stats = ratios.groupby(codes[0]).agg(["median", "size"])
        usable = stats["median"].where(stats["size"].ge(minimum))
        estimates = pd.Series(codes[1], index=held.index).map(usable)
        values[name] = estimates.fillna(values[previous])
        info.append(
            dict(
                method=name,
                bin_edges=json.dumps(cuts, sort_keys=True),
                usable_bins=usable.notna().sum(),
                fallback_n=estimates.isna().sum(),
                global_factor=ratios.median(),
            )
        )
        previous = name
    check(
        np.isfinite(values).all().all() and (values > 0).all().all(),
        "nonfinite simulated alpha",
    )
    return values, info


def calibrate(rows, cap, minimum):
    """Fit on eligible positive calibration targets only. Score all held-out rows."""
    check(rows[ID].is_unique and rows[FILE].nunique() >= 2, "need unique file folds")
    rows = rows.set_index(ID, drop=False)
    eligible = (
        rows[NT].between(1, cap) & rows.predicted_nt.gt(0) & rows.status.ne("failure")
    )
    output = []
    audit = []
    for protocol, fold, train, held in folds(rows):
        fitting = rows[train & eligible]
        test = rows[held]
        factors, records = multipliers(fitting, test, minimum)
        for record in records:
            audit.append(
                dict(
                    model=rows.model.iat[0],
                    protocol=protocol,
                    fold=fold,
                    calibration_cap_nt=cap,
                    fit_n=len(fitting),
                    held_n=len(test),
                    **record,
                )
            )
        result = test[[*KEYS, FILE, "cohort", "alpha", "predicted_nt"]].copy()
        result["protocol"] = protocol
        result["fold"] = fold
        result["calibration_cap_nt"] = cap
        for name in METHODS:
            result[name + "_alpha"] = test.alpha * factors[name]
            result[name + "_nt"] = test.predicted_nt * factors[name]
        output.append(result)
    df = pd.concat(output, ignore_index=True)
    check(
        not df.duplicated(["protocol", ID]).any()
        and df.protocol.eq("leave_file_out").sum() == len(rows)
        and df.protocol.eq("fixed_roles").sum() == rows.role.eq("evaluation").sum(),
        "incomplete out-of-fold predictions",
    )
    return df, pd.DataFrame(audit)


def adaptive(df, controls, minimum, out):
    """P3. Compare a common factor, feature-based factors and fixed endpoints."""
    runs = [
        calibrate(rows, controls[tag]["cap_nt"], minimum)
        for tag, rows in df.groupby("model")
    ]
    rows = pd.concat([run[0] for run in runs], ignore_index=True)
    save_table(rows, out / "p3_reads.tsv")
    save_table(pd.concat([run[1] for run in runs]), out / "p3_folds.tsv")
    keys = ["model", "protocol", "calibration_cap_nt"]
    for suffix, fields in (
        ("summary", ["cohort"]),
        ("by_length", [NT]),
        ("by_file", [FILE, "cohort"]),
        ("by_tier", ["quality_tier", "cohort"]),
    ):
        parts = []
        for method in METHODS:
            data = rows.assign(
                reference_nt=rows.predicted_nt, output_nt=rows[method + "_nt"]
            )
            parts.append(summarize(data, keys + fields, compare).assign(method=method))
        save_table(pd.concat(parts), out / f"p3_{suffix}.tsv")


def derivatives(df, loss):
    """P4. Compute per-read gradients before the batch mean, at fixed Gate."""
    check(
        loss["length_loss"] == "huber" and loss["huber_delta_nt"] > 0,
        "require the original Huber objective",
    )
    # label_status is the archived reference, separate from predicted status.
    delta = loss["huber_delta_nt"]
    w = np.where(df.label_status.eq("zero_nt"), loss["zero_nt_length_weight"], 1.0)
    dy = (df.predicted_nt - df[NT]).clip(-delta, delta) * loss["lambda_length"] * w
    return df.assign(d_loss_d_nt=dy, d_loss_d_log_alpha=dy * df.predicted_nt)


def gradient_check(df, observed):
    """Compare analytic values with the prior, independently backpropagated panel."""
    keys = ["model", ID]
    observed = observed.rename(
        columns={
            "predicted_nt": "replayed_nt",
            "d_loss_d_nt": "autograd_d_nt",
            "d_loss_d_log_alpha": "autograd_d_log_alpha",
        }
    )
    columns = [*keys, NT, "status", "predicted_nt", "d_loss_d_nt", "d_loss_d_log_alpha"]
    audit = observed.merge(df[columns], on=keys + [NT, "status"], validate="one_to_one")
    check(
        len(audit) == len(observed) > 0
        and np.allclose(audit.replayed_nt, audit.predicted_nt, rtol=0, atol=0.01)
        and np.allclose(audit.d_loss_d_nt, audit.autograd_d_nt, rtol=1e-5, atol=1e-4)
        and np.allclose(
            audit.d_loss_d_log_alpha, audit.autograd_d_log_alpha, rtol=1e-5, atol=0.01
        ),
        "stage VIII alpha gradient drift",
    )
    return audit.assign(
        abs_delta=(audit.d_loss_d_log_alpha - audit.autograd_d_log_alpha).abs()
    )


def gradient_summary(group):
    """Positive derivatives exert downward pressure under a gradient descent step."""
    d = group.d_loss_d_log_alpha
    return dict(
        n=len(d),
        predicted_failure=group.status.eq("failure").sum(),
        pushes_down=d.gt(0).sum(),
        pushes_up=d.lt(0).sum(),
        signed_sum=d.sum(),
        mean_signed=d.mean(),
        median_signed=d.median(),
        sum_abs=d.abs().sum(),
        median_abs=d.abs().median(),
    )


def gradient_balance(group):
    """Measure cancellation between the two signed group totals without resampling."""
    d = group.d_loss_d_log_alpha
    zero = group[NT].eq(0)
    z, p = d[zero].sum(), d[~zero].sum()
    total = abs(z) + abs(p)
    return dict(
        n=len(d),
        zero_n=zero.sum(),
        positive_n=(~zero).sum(),
        zero_sum=z,
        positive_sum=p,
        net_sum=z + p,
        opposing=z * p < 0,
        cancellation=1 - abs(z + p) / total if total else np.nan,
        net_mean=d.mean(),
        positive_only_mean=d[~zero].mean(),
    )


def conflict(df, controls, audit, out):
    """Show the diagnostic balance both within each cap and across all lengths."""
    keys = [
        *KEYS,
        FILE,
        "label_status",
        "cohort",
        "alpha",
        "predicted_nt",
        "d_loss_d_nt",
        "d_loss_d_log_alpha",
    ]
    rows = df[keys].copy()
    rows["above_training_cap"] = rows[NT] > rows.model.map(
        {k: v["cap_nt"] for k, v in controls.items()}
    )
    save_table(rows, out / "p4_reads.tsv")
    save_table(audit, out / "p4_gradcheck.tsv")
    save_table(
        summarize(rows, ["model", NT], gradient_summary), out / "p4_by_length.tsv"
    )
    data = pd.concat(
        [
            rows.assign(scope="all_validation"),
            rows[~rows.above_training_cap].assign(scope="within_cap"),
        ]
    )
    for suffix, fields in (("summary", []), ("by_file", [FILE])):
        save_table(
            summarize(data, ["model", "scope", *fields], gradient_balance),
            out / f"p4_{suffix}.tsv",
        )

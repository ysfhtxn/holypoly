"""Frozen D4 status and continuous length probes on the V5-I natural panel."""

import numpy as np
import pandas as pd
from cohort import FILE, NT, check
from g_metrics import ID
from i_signals import LAYERS
from i_speed import scored, summarize
from j_folds import KEYS, LOFO, STRICT, TAGS, calls, folds, report

DEPTHS = (1, 8, 12, 18)
RIDGE = 1.0


def extract(job, raw, device):
    """Restore D4 once and pool the same valid tokens as V5-I, without gradients."""
    import torch
    from e_replay import restore
    from i_layers import inputs, native

    print("Restoring D4")
    model = restore(job, "d4", device)
    check(
        len(list(model.basecaller.encoder.transformer_encoder.children())) == 18,
        "expected 18 Transformer blocks",
    )
    batch = job.plan["batch"]
    parts = []
    with torch.no_grad():
        for start in range(0, len(job.natural), batch):
            rows = job.natural.iloc[start : start + batch]
            x = inputs(rows, raw, job.plan["settings"]["chunk_size_samples"])
            _, features = native(model, rows, x, device, True)
            parts.append(features)
            if start % 128 == 0 or start + batch == len(job.natural):
                print("Frozen panel", start + len(rows), "/", len(job.natural))
    return np.concatenate(parts)


def designs(rows, features):
    """Build fixed single-layer, joint and duration controls in matched row order."""
    check(
        features.ndim == 3
        and features.shape[:2] == (len(rows), len(LAYERS))
        and np.isfinite(features).all(),
        "unexpected pooled vectors",
    )
    values = {
        f"T{k:02d}": features[:, LAYERS.index(k), :].astype(float) for k in DEPTHS
    }
    values["frames"] = rows.valid_frames.to_numpy(float)[:, None]
    values["duration_nt"] = (rows.valid_frames * rows.nt_per_unit).to_numpy()[:, None]
    groups = {name: (name,) for name in values}
    for depth in DEPTHS[1:]:
        name = f"T{depth:02d}"
        groups["T01+" + name] = ("T01", name)
    return values, groups


def status_tables(rows, values, groups):
    """Assess status complementarity against a matched, refitted T1 reference."""
    parts, audit = [], []
    for protocol in (LOFO, STRICT):
        for key, fields in groups.items():
            frame, details = calls(rows, [values[name] for name in fields], protocol)
            wrong = frame.zero_missed | frame.positive_zero
            if key == "T01":
                reference = wrong
            parts.append(
                frame.assign(
                    method=key,
                    status_wrong=wrong,
                    gained=reference & ~wrong,
                    lost=~reference & wrong,
                ).reset_index()
            )
            audit.append(details.assign(method=key))
    df = pd.concat(parts, ignore_index=True)
    check(not df.duplicated([*KEYS, ID]).any(), "duplicate status predictions")

    def summary(fields):
        """Break out zero misses and false zero calls from failures."""
        return (
            df.groupby([*KEYS, *fields])
            .agg(
                n=(ID, "size"),
                failure=("failure", "sum"),
                zero_missed=("zero_missed", "sum"),
                positive_zero=("positive_zero", "sum"),
                status_wrong=("status_wrong", "sum"),
                gained=("gained", "sum"),
                lost=("lost", "sum"),
            )
            .reset_index()
        )

    return dict(
        p3_reads=df,
        p3_summary=summary([]),
        p3_by_length=summary([NT]),
        p3_by_file=summary([FILE]),
        p3_folds=pd.concat(audit, ignore_index=True),
    )


def centered_kernel(gram, fit, held):
    """Center a linear Gram matrix using only fit rows and normalize total variance."""
    train = gram[np.ix_(fit, fit)]
    test = gram[np.ix_(held, fit)]
    mean = train.mean(0)
    train = train - mean[None, :] - mean[:, None] + mean.mean()
    test = test - mean[None, :] - test.mean(1, keepdims=True) + mean.mean()
    scale = train.diagonal().mean()
    if scale <= 1e-12:
        return np.zeros_like(train), np.zeros_like(test)
    return train / scale, test / scale


def continuous(rows, values, groups):
    """Predict nominal nt via linear ridge without class centers or an upper cap."""
    designs = dict(groups)
    for name in ("T01", "T01+T08", "T01+T12", "T01+T18"):
        designs["duration_nt+" + name] = ("duration_nt", *groups[name])
    # One [read,read] float64 Gram matrix per block. No labels or fit statistics yet.
    gram = {key: x @ x.T for key, x in values.items()}
    labels = rows[NT].to_numpy(float)
    parts, audit = [], []
    for protocol in (LOFO, STRICT):
        for fit, held, info in folds(rows, protocol):
            fit &= labels > 0
            held &= labels > 0
            if not held.any():
                continue
            info.update(held_n=held.sum(), fit_n=fit.sum())
            target = labels[fit]
            mean = target.mean()
            local = {k: centered_kernel(v, fit, held) for k, v in gram.items()}
            estimates = {
                "D4": rows.predicted_nt.to_numpy()[held],
                "duration_raw": values["duration_nt"][held, 0],
            }
            for name, fields in designs.items():
                # Average normalized blocks to give joint and single probes equal scale.
                train = sum(local[key][0] for key in fields) / len(fields)
                test = sum(local[key][1] for key in fields) / len(fields)
                train.flat[:: len(train) + 1] += RIDGE
                coef = np.linalg.solve(train, target - mean)
                estimates[name] = np.maximum(0, mean + test @ coef)
            frame = rows.loc[held, TAGS]
            for method, estimate in estimates.items():
                item = frame.assign(
                    protocol=protocol,
                    method=method,
                    estimate_nt=estimate,
                    reference_nt=estimates["D4"],
                    duration_baseline_nt=estimates["duration_nt"],
                )
                parts.append(scored(item, item.reference_nt).reset_index())
            audit.append(info)
    data = pd.concat(parts, ignore_index=True)
    check(
        data.groupby(KEYS).size().eq((labels > 0).sum()).all(),
        "incomplete continuous panel",
    )
    tables = report("p4", data)
    paired = scored(data, data.duration_baseline_nt)
    tables["p4_vs_duration"] = summarize(paired, KEYS)
    tables["p4_vs_duration_by_length"] = summarize(paired, [*KEYS, NT])
    tables["p4_folds"] = pd.DataFrame(audit)
    return tables


def probe_tables(job, features):
    """Run only requested readouts from a common [read,layer,channel] array."""
    values, groups = designs(job.natural, features)
    tables = {}
    if "p3" in job.stages:
        tables.update(status_tables(job.natural, values, groups))
    if "p4" in job.stages:
        tables.update(continuous(job.natural, values, groups))
    return tables

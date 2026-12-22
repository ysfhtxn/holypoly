"""Validation metrics on unmodified inputs, with status failures kept in the count."""

import numpy as np
import pandas as pd
from cohort import CLASSES, FILE, NT, check
from effects import slope
from measures import save_table


def summarize(rows, model, baseline=None):
    """Report tolerance on all reads and absolute differences on nonfailures."""
    groups = [("all", "all", rows)]
    for key in (NT, FILE, "quality_tier", "speed_reliability", "verified_over_150"):
        if key in rows:
            groups.extend((key, str(k), g) for k, g in rows.groupby(key))
    result = []
    if baseline is not None:
        check(
            rows.index.equals(baseline.index)
            and rows.target_nt.equals(baseline.target_nt),
            "validation IDs or labels differ",
        )
    for key, label, part in groups:
        diff = (part.predicted_nt - part.target_nt).mask(
            part.shared_status.eq("failure")
        )
        ae = diff.abs()
        item = dict(
            model=model,
            stratum=key,
            group=label,
            n=len(part),
            success=diff.count(),
            failures=diff.isna().sum(),
            zero_calls=part.shared_status.eq("zero_nt").sum(),
            status_wrong=part.shared_status.ne(part.label_status).sum(),
            mean_abs_nt=ae.mean(),
            median_abs_nt=ae.median(),
            bias_nt=diff.mean(),
            rmse_nt=np.sqrt((diff**2).mean()),
            mean_gate_sum=part.gate_sum.mean(),
            mean_rate_correction_nt=part.rate_correction_nt.mean(),
            alpha=part.alpha.iloc[0],
        )
        for tol in (1, 5, 10):
            item[f"within_{tol}_pct"] = 100 * ae.le(tol).mean()
        if baseline is not None:
            ref = baseline.loc[part.index]
            old = (
                (ref.predicted_nt - ref.target_nt)
                .abs()
                .mask(ref.shared_status.eq("failure"))
            )
            item.update(
                gained=(ae.le(10) & ~old.le(10)).sum(),
                lost=(old.le(10) & ~ae.le(10)).sum(),
                paired_n=(ae - old).count(),
                paired_delta_abs_nt=(ae - old).mean(),
            )
        result.append(item)
    return pd.DataFrame(result)


def hinges(rows, model):
    """Fit supported continuous hinges and retain fixed-knot slopes."""
    records = []
    for nt in (100, 150):
        part = rows[rows[NT].eq(nt) & rows.valid_frames.between(120, 600)]
        x = part.valid_frames.to_numpy(float)
        y = part.gate_sum.to_numpy(float)
        fits = []
        for knot in range(160, 451, 10):
            stats = slope(part, knot)
            if min(stats["n_left"], stats["n_right"]) < 30:
                continue
            design = np.column_stack([np.ones_like(x), x, np.maximum(0, x - knot)])
            coef, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
            if rank == 3:
                fits.append((np.mean((design @ coef - y) ** 2), knot, coef))
        choice = {}
        if fits:
            mse, knot, coef = min(fits, key=lambda f: f[0])
            choice = dict(
                fitted_knot=knot,
                fitted_left=coef[1],
                fitted_right=coef[1] + coef[2],
                fitted_rmse=np.sqrt(mse),
            )
        for knot in (220, 350):
            records.append(
                dict(model=model, nominal_length_nt=nt, **slope(part, knot), **choice)
            )
    return pd.DataFrame(records)


def evaluate(model, dataset, frame, plan, device, folder, tag):
    """Check the integral in float64 and save the shared status."""
    import torch
    from frames import extract

    model.eval()
    with torch.no_grad():
        values = extract(model, list(dataset), frame, plan["batch"], device)
    check(all(np.isfinite(v).all() for v in values.values()), "nonfinite validation")
    offsets = np.r_[0, frame.valid_frames.to_numpy(np.int64).cumsum()[:-1]]
    gate, rate = values["gate"].astype(float), values["rate"].astype(float)
    head = plan["model_config"]
    conversion = head["poly_stride"] / frame.s_local.clip(*head["s_local_clamp"])
    alpha = model.length_head_scalars()["alpha"]
    expected = conversion * np.add.reduceat(gate * rate, offsets)
    check(
        np.allclose(expected, values["estimate"], rtol=1e-5, atol=0.001),
        "failed to reconstruct length",
    )
    if tag in ("fixed", "global"):
        check(np.allclose(rate, alpha, atol=1e-6), "nonconstant Rate")
    if tag == "fixed":
        check(np.isclose(alpha, head["init_alpha"]), "fixed alpha changed")
    logits = (values["location_logits"] + values["length_logits"]) / 2
    rows = frame.copy()
    rows["model"] = tag
    rows["predicted_nt"] = values["estimate"]
    rows["gate_sum"] = np.add.reduceat(gate, offsets)
    rows["alpha"] = alpha
    rows["rate_correction_nt"] = expected - conversion * alpha * rows.gate_sum
    rows["shared_status"] = np.asarray(CLASSES)[logits.argmax(1)]
    rows["failure_reason"] = np.where(
        rows.shared_status.eq("failure"), "shared_status_failure", ""
    )
    rows["target_nt"] = rows.get("verified_length_nt", rows[NT])
    save_table(rows.reset_index(), folder / "reads.tsv")
    bins = rows.assign(frame_bin=rows.valid_frames // 25 * 25)
    by = bins.groupby([NT, "frame_bin"])
    curve = (
        by[["valid_frames", "gate_sum", "predicted_nt"]]
        .mean()
        .join(by.size().rename("n"))
    )
    save_table(curve.reset_index(), folder / "gate_curve.tsv")
    return rows

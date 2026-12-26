"""Paired, validation-only Gate and Rate controls using archived forward outputs."""

import numpy as np
import pandas as pd
from cohort import NT, check
from curves import frame_ms, summarize
from paired import MODELS, contributions

CLIPS = (0.05, 0.10)
META = [NT, "label_source", "duration_band", "duration_ms", "s_local", "valid_frames"]
PARTS = ("encoder", "tcn", "projection")


def paired_tables(stage, data, fields, keys=()):
    """Make marginal and original-duration summaries, with equal read weights."""
    groups = [*keys, NT]
    return {
        stage + "_reads": data.reset_index(),
        stage + "_summary": summarize(data, groups, fields),
        stage + "_duration": summarize(data, [*groups, "duration_band"], fields),
    }


def check_frames(panel, frames, head):
    """Require contiguous valid raw sample intervals including a short last frame."""
    stride = head["poly_stride"]
    n = panel.valid_frames
    check(n.gt(0).all() and n.sum() == len(frames), "incomplete Gate archive")
    ids = panel.index.repeat(n)
    index = np.arange(len(frames)) - np.repeat((n.cumsum() - n).to_numpy(), n)
    rows = panel.loc[ids]
    start = rows.chunk_start_sample.to_numpy() + index * stride
    end = np.minimum(start + stride, rows.chunk_end_sample.to_numpy())
    check(
        np.array_equal(ids, frames.read_id)
        and np.array_equal(index, frames.frame)
        and np.array_equal(start, frames.start_sample)
        and np.array_equal(end, frames.end_sample)
        and np.all(end > start)
        and np.array_equal(
            n,
            (panel.chunk_end_sample - panel.chunk_start_sample + stride - 1) // stride,
        )
        and np.array_equal(
            np.minimum(2, 3 * index // rows.valid_frames.to_numpy()), frames.third
        ),
        "frame alignment changed",
    )
    check(
        all(frames[f"gate_{k}"].between(0, 1).all() for k in range(2))
        and np.isfinite(rows.s_local).all()
        and (rows.s_local > 0).all(),
        "invalid Gate or speed",
    )
    return stride / np.clip(rows.s_local.to_numpy(), *head["s_local_clamp"])


def integrate(panel, frames, refs, head, swaps):
    """Compute four aligned products and split their interaction equally per frame."""
    unit = check_frames(panel, frames, head)
    data = frames[["read_id", "frame", "start_sample", "end_sample", "third"]].copy()
    for i in range(2):
        gate = frames[f"gate_{i}"]
        for j in range(2):
            data[f"nt_{i}{j}"] = unit * gate * frames[f"rate_{j}"]
    a, b, c, d = [data[k] for k in ("nt_00", "nt_01", "nt_10", "nt_11")]
    data["gate_delta_nt"] = ((c - a) + (d - b)) / 2
    data["rate_delta_nt"] = ((b - a) + (d - c)) / 2
    data["interaction_nt"] = d - b - c + a
    data["delta_nt"] = d - a
    data["offset_nt"] = (
        data.gate_delta_nt.abs() + data.rate_delta_nt.abs() - data.delta_nt.abs()
    ).clip(lower=0) / 2
    check(
        np.allclose(data.gate_delta_nt + data.rate_delta_nt, data.delta_nt, atol=1e-10),
        "per-frame identity failed",
    )
    fields = list(data.columns[5:])
    totals = data.groupby("read_id", sort=False)[fields].sum()
    for i, ref in enumerate(refs):
        alpha = ref.alpha.to_numpy()
        rate = frames[f"rate_{i}"].to_numpy()
        ratio = rate / np.repeat(alpha, panel.valid_frames)
        mass = frames.groupby("read_id", sort=False)[f"gate_{i}"].sum()
        check(
            ref.index.equals(panel.index)
            and (alpha > 0).all()
            and np.isfinite(ratio).all()
            and (np.abs(ratio - 1) <= head["rate_beta"] + 1e-6).all()
            and np.allclose(mass, ref.gate_sum, atol=0.01, rtol=0)
            and np.allclose(totals[f"nt_{i}{i}"], ref.predicted_nt, atol=0.01, rtol=0),
            "native Gate/Rate drift",
        )
        for j in range(2):
            check(
                np.allclose(
                    totals[f"nt_{i}{j}"], swaps[f"nt_{i}{j}{j}"], atol=1e-6, rtol=0
                ),
                "crossed product differs from archived swap",
            )
    totals["opposed"] = totals.gate_delta_nt * totals.rate_delta_nt < 0
    return data, totals, unit


def split_tables(panel, frames, totals):
    """Report paired sums and within-third sums, without treating frames as reads."""
    fields = list(totals.columns)
    results = paired_tables("p0", panel[META].join(totals), fields)
    thirds = frames.groupby(["read_id", "third"])[fields[:-1]].sum().reset_index()
    results["p0_thirds"] = summarize(
        thirds.join(panel[NT], on="read_id"), [NT, "third"], fields[:-1]
    )
    results["p0_frames"] = frames
    return results


def ablations(panel, frames, refs, unit, head):
    """Change Rate alone, preserving the native Gate, shared status and denominator."""
    parts = []
    for i, (model, ref) in enumerate(zip(MODELS, refs, strict=True)):
        alpha = np.repeat(ref.alpha.to_numpy(), panel.valid_frames)
        gate = frames[f"gate_{i}"].to_numpy()
        rate = frames[f"rate_{i}"].to_numpy()
        shape = rate / alpha
        high = rate >= 0.99 * alpha * (1 + head["rate_beta"])

        def total(values):
            """Accumulate frame values on their original read, never across reads."""
            return (
                pd.Series(values, index=frames.read_id)
                .groupby(level=0, sort=False)
                .sum()
            )

        base = panel[META].assign(
            model=model,
            alpha=ref.alpha,
            status=ref.shared_status,
            zero=ref.shared_status.eq("zero_nt"),
            failure=ref.shared_status.eq("failure"),
            held_out=(model == "holdout100") & panel[NT].gt(100),
            high_rate_mass=total(gate * high) / total(gate).replace(0, np.nan),
            native_nt=total(unit * gate * rate),
        )
        variants = dict(
            native=rate,
            fixed_alpha=alpha,
            fixed_one=np.ones_like(rate),
            unit_alpha=shape,
        )
        for clip in CLIPS:
            variants[f"clip_{round(clip * 100):02d}"] = alpha * np.clip(
                shape, 1 - clip, 1 + clip
            )
        for tag, values in variants.items():
            nt = total(unit * gate * values)
            bias = (nt - panel[NT]).mask(base.failure)
            parts.append(
                base.assign(
                    variant=tag,
                    nt=nt,
                    delta_nt=nt - base.native_nt,
                    bias_nt=bias,
                    abs_nt=bias.abs(),
                    within10_pct=bias.abs().le(10) * 100,
                )
            )
    fields = [
        "native_nt",
        "nt",
        "delta_nt",
        "bias_nt",
        "abs_nt",
        "within10_pct",
        "high_rate_mass",
        "zero",
        "failure",
    ]
    return paired_tables("p1", pd.concat(parts), fields, ["model", "variant"])


def components(panel, cross, paired, plan):
    """Attribute the eight encoder/TCN/projection swaps in Gate and in milliseconds."""
    columns = [f"gate_{k:03b}" for k in range(8)]
    values = cross[columns]
    check(
        values.index.equals(panel.index)
        and all(values[key].between(0, 1.000001).all() for key in columns)
        and np.allclose(values.gate_000, paired.original_gate, atol=1e-5, rtol=0)
        and np.allclose(values.gate_111, paired.holdout_gate, atol=1e-5, rtol=0),
        "component control drift",
    )
    fields = [name + "_delta" for name in PARTS]
    effects = contributions(values, "gate", fields)
    scale = panel.valid_frames * frame_ms(plan)
    for name in PARTS:
        effects[name + "_ms"] = effects[name + "_delta"] * scale
    effects["delta_ms"] = (effects.gate_111 - effects.gate_000) * scale
    check(
        np.allclose(effects.delta_ms, paired.delta_ms, atol=0.025, rtol=0)
        and np.allclose(effects[fields], cross[fields], atol=1e-7, rtol=0),
        "archived Gate decomposition changed",
    )
    return paired_tables("p4", panel[META].join(effects), list(effects.columns))


def evidence(rows, extra, paired, plan):
    """Inventory evidence and explicit missing states without assigning supervision."""
    fields = [
        "label_status",
        "quality_tier",
        "matching_spans",
        "platform_samples",
        "platform_coverage",
        "platform_stability",
        "signal_mad_pa",
        "head_gap_ms",
        "tail_gap_ms",
        "internal_interruption",
        "uncertain_boundary",
        "move_anomaly",
        "move_anomaly_fraction",
        "move_anomaly_spans",
    ]
    check(
        rows.index.equals(extra.index)
        and rows.index.equals(paired.index)
        and rows[NT].equals(paired[NT])
        and rows.right_edge_unknown.equals(paired.right_edge_unknown)
        and rows.platform_samples.gt(0).equals(extra.has_platform),
        "platform archive mismatch",
    )
    df = paired.join(rows[fields]).join(extra)
    df["endpoint"] = df.endpoint.fillna("missing")
    df["platform_ms"] = (
        df.platform_samples * frame_ms(plan) / plan["model_config"]["poly_stride"]
    )
    df["two_sided"] = df.endpoint.eq("two_sided")
    df["platform_two_sided"] = df.has_platform & df.two_sided
    df["positive_no_platform"] = df.label_status.eq("poly_present") & ~df.has_platform
    df["zero_with_platform"] = df.label_status.eq("zero_nt") & df.has_platform
    df["edge_missing"] = df.right_edge_unknown.isna()
    df["move_missing"] = df.move_anomaly.isna()
    df["boundary_missing"] = df.uncertain_boundary.isna()
    df["independent_truth"] = False
    metrics = [
        "duration_ms",
        "platform_ms",
        "has_platform",
        "two_sided",
        "platform_two_sided",
        "positive_no_platform",
        "zero_with_platform",
        "edge_missing",
        "move_missing",
        "boundary_missing",
        "right_edge_unknown",
        "uncertain_boundary",
        "move_anomaly",
        "internal_interruption",
        "original_ms",
        "holdout_ms",
        "delta_ms",
        "original_zero",
        "holdout_zero",
        "original_failure",
        "holdout_failure",
    ]
    keys = [NT, "label_status", "duration_band"]
    counts = df.groupby(
        [
            *keys,
            "evidence_reason",
            "has_platform",
            "endpoint",
            "right_edge_unknown",
            "uncertain_boundary",
            "move_anomaly",
            "internal_interruption",
        ],
        dropna=False,
    ).size()
    check(counts.sum() == len(df), "missing QC records")
    return dict(
        p5_reads=df.reset_index(),
        p5_summary=summarize(df, keys, metrics),
        p5_combinations=counts.rename("n").reset_index(),
    )

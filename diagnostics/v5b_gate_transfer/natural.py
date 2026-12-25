"""Signal-defined interruptions and Gate counterfactuals in native validation reads."""

import json

import numpy as np
import pandas as pd
from cohort import NT, check
from measures import save_table

EVENT_METRICS = [
    "left_gate",
    "event_gate",
    "right_gate",
    "gate_drop",
    "post_minus_pre",
    "low_gate_fraction",
    "fill_delta_nt",
]


def expand(row, streams, stride):
    """Map Gate and Rate to raw samples. Preserve the full partial-frame mass."""
    gate, rate = streams
    n = row.chunk_end_sample - row.chunk_start_sample
    widths = np.diff(np.r_[np.arange(0, n, stride), n])
    check(
        len(widths) == len(gate) == len(rate)
        and np.all((gate >= 0) & (gate <= 1))
        and np.all(rate > 0),
        "invalid native frames",
    )
    g = np.repeat(gate, widths)
    scale = np.repeat(row.nt_per_unit * rate / widths, widths)
    inside = np.zeros(n, dtype=bool)
    previous = row.chunk_start_sample
    for left, right in json.loads(row.matching_spans):
        check(previous <= left < right <= row.chunk_end_sample, "invalid platform")
        inside[left - row.chunk_start_sample : right - row.chunk_start_sample] = True
        previous = right
    check(inside.sum() == row.platform_samples, "platform size mismatch")
    return g, scale, inside


def event_effects(row, g, scale, events, plan):
    """Use signal-only intervals, bounded by adjacent events. Hold Rate fixed."""
    k = round(
        plan["primary_ms"] * plan["settings"]["calibration"]["sample_rate_hz"] / 1000
    )
    active = [e for e in events if e.meets_min_duration]
    parts = [
        (
            int(e.start_sample - row.chunk_start_sample),
            int(e.end_sample - row.chunk_start_sample),
        )
        for e in active
    ]
    records = []
    for i, ((a, b), e) in enumerate(zip(parts, active, strict=True)):
        check(0 <= a < b <= len(g), "event outside candidate")
        left = max(a - k, parts[i - 1][1] if i else 0)
        right = min(b + k, parts[i + 1][0] if i + 1 < len(parts) else len(g))
        ok = left < a < b < right
        rec = dict(
            read_id=row.Index,
            nominal_length_nt=row.nominal_length_nt,
            kind=e.kind,
            start_sample=e.start_sample,
            end_sample=e.end_sample,
            duration_ms=1000
            * (b - a)
            / plan["settings"]["calibration"]["sample_rate_hz"],
            left_samples=max(0, a - left),
            right_samples=max(0, right - b),
            event_gate=g[a:b].mean(),
            low_gate_fraction=(g[a:b] < plan["gate_cut"]).mean(),
            reason="" if ok else "missing_or_overlapping_flank",
        )
        if ok:
            before, after = g[left:a].mean(), g[b:right].mean()
            target = (before + after) / 2
            rec.update(
                left_gate=before,
                right_gate=after,
                gate_drop=target - rec["event_gate"],
                post_minus_pre=after - before,
                fill_delta_nt=np.dot(target - g[a:b], scale[a:b]),
            )
        records.append(rec)
    return records


def interrupt_record(info, events, has_platform):
    """Keep reads without evidence and aggregate events with equal read weight."""
    valid = [e for e in events if not e["reason"]]
    reason = (
        ""
        if valid
        else (
            "no_two_sided_flank"
            if events
            else "no_qualifying_event"
            if has_platform
            else "no_platform_evidence"
        )
    )
    rec = dict(info, events=len(events), paired_events=len(valid), reason=reason)
    for name in EVENT_METRICS:
        rec[name] = np.mean([e[name] for e in valid]) if valid else np.nan
    rec["fill_total_nt"] = sum(e["fill_delta_nt"] for e in valid) if valid else np.nan
    before = info["prediction_nt"] - info[NT]
    after = before + rec["fill_total_nt"]
    rec["fill_ae_gain_nt"] = abs(before) - abs(after)
    rec["fill_within10"] = float(abs(after) <= 10) if valid else np.nan
    rec["under10"] = int(before < -10)
    return rec


def gate_record(info, g, scale, inside):
    """Compare the same Rate stream with Gate open globally and on platforms only."""
    observed = info["prediction_nt"]
    target = info[NT]
    total = float(scale.sum())
    removed = (1 - g) * scale
    check(
        np.isclose(total - removed.sum(), observed, atol=0.001, rtol=1e-5),
        "unbalanced integral",
    )
    old = abs(observed - target)
    opened = abs(total - target)
    gain = opened - old
    supported = bool(inside.any())
    internal = removed[inside].sum() if supported else np.nan
    return dict(
        info,
        gate_all_open_nt=total,
        compressed_nt=removed.sum(),
        platform_compressed_nt=internal,
        nonplatform_compressed_nt=removed[~inside].sum() if supported else np.nan,
        platform_open_nt=observed + internal,
        platform_gate_ae_gain_nt=abs(observed + internal - target) - old,
        reason="" if supported else "no_platform_evidence",
        open_abs_error_nt=opened,
        ae_gain_nt=gain,
        helped=int(gain > 1e-6),
        harmed=int(gain < -1e-6),
        tied=int(abs(gain) <= 1e-6),
        open_within10=int(opened <= 10),
        gained10=int(old <= 10 < opened),
        lost10=int(opened <= 10 < old),
    )


def groups(df, columns):
    """List strata separately, retaining the unknown subgroup of every flag."""
    yield "all", "all", df
    for name in columns:
        for value, part in df.groupby(name, dropna=False):
            yield (
                name,
                "unknown" if pd.isna(value) else ("paired" if value == "" else value),
                part,
            )


def compare_gate(df, out):
    """Keep regression against nominal length separate from status calls."""
    save_table(df, out / "p4_reads.tsv")
    output = []
    for key, value, part in groups(
        df,
        [
            NT,
            "quality_tier",
            "internal_interruption",
            "move_anomaly",
            "uncertain_boundary",
            "right_edge_unknown",
            "label_status",
            "shared_status",
        ],
    ):
        stats = dict(
            group=key,
            value=value,
            n=len(part),
            platform_n=part.platform_open_nt.count(),
        )
        for col in [
            "helped",
            "harmed",
            "tied",
            "gained10",
            "lost10",
            "status_wrong",
            "failure",
        ]:
            stats[col] = part[col].sum()
        for col in [
            "within10",
            "open_within10",
            "abs_error_nt",
            "open_abs_error_nt",
            "ae_gain_nt",
            "compressed_nt",
            "platform_compressed_nt",
            "nonplatform_compressed_nt",
            "platform_gate_ae_gain_nt",
        ]:
            stats[col] = part[col].mean()
        check(
            stats["helped"] + stats["harmed"] + stats["tied"] == len(part),
            "missing Gate comparison",
        )
        output.append(stats)
    summary = pd.DataFrame(output)
    save_table(summary, out / "p4_summary.tsv")
    print(
        "p4", summary[summary.group.isin(["all", NT])].round(4).to_string(index=False)
    )


def compare_events(df, records, out):
    """Include every read and distinguish absent evidence from a measured zero."""
    save_table(df, out / "p1_reads.tsv")
    columns = [
        "read_id",
        NT,
        "kind",
        "start_sample",
        "end_sample",
        "duration_ms",
        "left_samples",
        "right_samples",
        "reason",
        *EVENT_METRICS,
    ]
    events = pd.DataFrame(records, columns=columns)
    save_table(events, out / "p1_events.tsv")
    rows = []
    for key, value, part in groups(
        df, [NT, "reason", "internal_interruption", "under10", "quality_tier"]
    ):
        paired = part[part.paired_events > 0]
        row = dict(
            group=key,
            value=value,
            n=len(part),
            event_reads=(part.events > 0).sum(),
            paired_n=len(paired),
            paired_events=paired.paired_events.sum(),
            under10=part.under10.mean(),
            abs_error_nt=part.abs_error_nt.mean(),
            within10=part.within10.mean(),
            paired_within10=paired.within10.mean(),
            paired_under10=paired.under10.mean(),
            paired_drop_fraction=(paired.gate_drop > 0).mean(),
        )
        for col in [
            *EVENT_METRICS,
            "fill_total_nt",
            "fill_ae_gain_nt",
            "fill_within10",
        ]:
            row[col] = paired[col].mean()
        rows.append(row)
    summary = pd.DataFrame(rows)
    save_table(summary, out / "p1_summary.tsv")
    print(
        "p1",
        summary[summary.group.isin(["all", "reason"])].round(4).to_string(index=False),
    )


def natural_tables(rows, events, native, ref, plan, stages, out):
    """Reconstruct both validation analyses from one frozen native pass."""
    by_read = {}
    for e in events.sort_values("start_sample").itertuples():
        by_read.setdefault(e.read_id, []).append(e)
    event_rows, interruptions, counterfactuals = [], [], []
    stride = plan["model_config"]["poly_stride"]
    for row in rows.itertuples():
        uid = row.Index
        gate, rate = native[uid]
        pred = row.nt_per_unit * np.dot(gate, rate)
        error = pred - row.nominal_length_nt
        g, scale, inside = expand(row, (gate, rate), stride)
        shared = ref.at[uid, "shared_status"]
        info = dict(
            read_id=uid,
            nominal_length_nt=row.nominal_length_nt,
            label_source=row.label_source,
            label_status=row.label_status,
            quality_tier=row.quality_tier,
            shared_status=shared,
            status_wrong=int(shared != row.label_status),
            failure=int(shared == "failure"),
            internal_interruption=row.internal_interruption,
            move_anomaly=row.move_anomaly,
            uncertain_boundary=row.uncertain_boundary,
            right_edge_unknown=row.right_edge_unknown,
            prediction_nt=pred,
            bias_nt=error,
            abs_error_nt=abs(error),
            within10=int(abs(error) <= 10),
            platform_samples=row.platform_samples,
        )
        if "p1" in stages:
            records = event_effects(row, g, scale, by_read.get(uid, []), plan)
            event_rows.extend(records)
            interruptions.append(interrupt_record(info, records, inside.any()))
        if "p4" in stages:
            counterfactuals.append(gate_record(info, g, scale, inside))
    if "p1" in stages:
        compare_events(pd.DataFrame(interruptions), event_rows, out)
    if "p4" in stages:
        compare_gate(pd.DataFrame(counterfactuals), out)

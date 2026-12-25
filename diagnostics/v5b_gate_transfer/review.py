"""Review calibrated current, archived Dorado anomalies and new Bonito emissions."""

import json
from html import escape

import numpy as np
import pandas as pd
from cohort import NT, check
from measures import save_table
from replay import status


def decode(basecaller, features):
    """Recover original Bonito Viterbi move frames and check the unchanged decoder."""
    scores = basecaller.encoder.crf(features.contiguous())
    dist = basecaller.seqdist
    path = (
        dist.viterbi((dist.posteriors(scores.float()) + 1e-8).log())
        .T[0]
        .short()
        .cpu()
        .numpy()
    )
    sequence = dist.path_to_str(path)
    check(
        len(path) == features.shape[1]
        and basecaller.decode_batch(scores) == [sequence],
        "Bonito move or sequence mismatch",
    )
    bases = np.full(len(path), "", dtype="U1")
    bases[path != 0] = list(sequence)
    return bases


def case(row, current, gate, rate, bases, shared, plan):
    """Overlay interval evidence without assigning a stall or boundary truth label."""
    stride = plan["model_config"]["poly_stride"]
    hz = plan["settings"]["calibration"]["sample_rate_hz"]
    rules = plan["settings"]["rules"]
    a, b = row.chunk_start_sample, row.chunk_end_sample
    starts = np.arange(a, b, stride)
    ends = np.minimum(starts + stride, b)
    check(
        len(starts) == len(gate) == len(bases) and len(current) == b - a,
        "review coordinate drift",
    )
    moves = starts[bases != ""]
    gaps = np.diff(moves)
    limit = max(
        round(rules["move_gap_ms"] * hz / 1000), rules["move_gap_factor"] * row.s_local
    )
    long = [
        (int(x), int(y))
        for x, y in zip(moves[:-1], moves[1:], strict=True)
        if y - x >= limit
    ]
    observed = pd.notna(row.move_anomaly_spans)
    spans = json.loads(row.move_anomaly_spans) if observed else []
    platforms = json.loads(row.matching_spans)

    def mask(intervals):
        """Overlap in raw [start,end) samples."""
        result = np.zeros(b - a, dtype=bool)
        for i, j in intervals:
            if min(b, j) > max(i, a):
                result[max(a, i) - a : min(b, j) - a] = True
        return result

    dorado, bonito, platform = mask(spans), mask(long), mask(platforms)
    check(platform.sum() == row.platform_samples, "platform mismatch")
    overlap = int((dorado & bonito).sum()) if observed else np.nan
    seq = "".join(bases)
    reason = "" if seq else "empty_bonito_sequence"
    unit = row.nt_per_unit
    info = dict(
        read_id=row.Index,
        nominal_length_nt=row.nominal_length_nt,
        shared_status=shared,
        chunk_start_sample=a,
        chunk_end_sample=b,
        platform_samples=row.platform_samples,
        s_local=row.s_local,
        physical_nt=row.platform_samples * unit / stride,
        prediction_nt=unit * np.dot(gate, rate),
        right_edge_unknown=row.right_edge_unknown,
        uncertain_boundary=row.uncertain_boundary,
        move_anomaly=row.move_anomaly,
        dorado_anomaly_samples=int(dorado.sum()) if observed else np.nan,
        bonito_long_gap_samples=int(bonito.sum()) if len(moves) >= 2 else np.nan,
        overlap_samples=overlap if len(moves) >= 2 else np.nan,
        max_internal_move_gap_ms=gaps.max() * 1000 / hz if len(gaps) else np.nan,
        terminal_no_move_ms=(b - int(moves[-1])) * 1000 / hz if len(moves) else np.nan,
        bonito_bases=len(seq),
        bonito_a_fraction=seq.count("A") / len(seq) if seq else np.nan,
        sequence=seq,
        reason=reason,
        move_reason="" if len(moves) >= 2 else "insufficient_moves",
    )

    def average(values):
        """Reduce actual sample widths, including a short terminal frame."""
        return np.add.reduceat(values.astype(float), starts - a) / (ends - starts)

    trace = pd.DataFrame(
        dict(
            read_id=row.Index,
            frame=np.arange(len(gate)),
            start_sample=starts,
            end_sample=ends,
            mean_pa=average(current),
            platform_fraction=average(platform),
            dorado_anomaly_fraction=average(dorado) if observed else np.nan,
            bonito_gap_fraction=average(bonito) if len(moves) >= 2 else np.nan,
            bonito_move=(bases != "").astype(int),
            bonito_base=bases,
            gate=gate,
            rate=rate,
            cumulative_nt=np.cumsum(gate * rate * unit),
        )
    )
    return info, trace, chart(info, current, trace)


def chart(info, current, trace):
    """Self-contained vector plot with shared raw sample coordinates."""
    a, b = info["chunk_start_sample"], info["chunk_end_sample"]
    lo, hi = float(current.min()), float(current.max())
    left = (trace.start_sample.to_numpy() - a) * 1000 / (b - a) + 110
    right = (trace.end_sample.to_numpy() - a) * 1000 / (b - a) + 110
    items = ['<svg viewBox="0 0 1130 260" xmlns="http://www.w3.org/2000/svg">']
    for y, label in [
        (20, f"{hi:.1f} pA"),
        (100, f"{lo:.1f} pA"),
        (125, "Gate 1"),
        (165, "Gate 0"),
        (187, "平台"),
        (207, "Dorado"),
        (227, "Bonito"),
    ]:
        items.append(
            f'<text x="8" y="{y}">{label}</text>'
            f'<path d="M110 {y}h1000" stroke="#dae0ea"/>'
        )
    for xs, ys, color in [
        (
            110 + np.arange(len(current)) * 1000 / (b - a),
            100 - 80 * (current - lo) / max(hi - lo, 1e-6),
            "#1b516a",
        ),
        (left, 165 - 40 * trace.gate, "#a74707"),
    ]:
        points = " ".join(f"{x:.2f},{y:.2f}" for x, y in zip(xs, ys, strict=True))
        items.append(f'<polyline fill="none" stroke="{color}" points="{points}"/>')
    for field, y, color in [
        ("platform_fraction", 182, "#738491"),
        ("dorado_anomaly_fraction", 202, "#cb583b"),
        ("bonito_gap_fraction", 222, "#9964bb"),
    ]:
        for i in np.flatnonzero(trace[field].to_numpy() > 0):
            items.append(
                f'<path stroke="{color}" stroke-width="8" '
                f'd="M{left[i]:.2f} {y}H{right[i]:.2f}"/>'
            )
    for i in np.flatnonzero(trace.bonito_move.to_numpy()):
        color = "#078275" if trace.bonito_base.iloc[i] == "A" else "#202338"
        items.append(f'<path stroke="{color}" d="M{left[i]:.2f} 214v16"/>')
    for step in range(5):
        items.append(
            f'<text x="{110 + step * 250}" y="249" text-anchor="middle">'
            f"{round(a + (b - a) * step / 4)}</text>"
        )
    return "".join(items) + "</svg>"


def review_batch(model, rows, x, output, base, chosen, plan):
    """Decode only the selected native candidate features, with no weights changed."""
    results = []
    norm = plan["standardisation"]
    shared = status(output)
    for k, row in enumerate(rows.itertuples()):
        if row.Index not in chosen:
            continue
        gate, rate = base[k]
        bases = decode(
            model.basecaller, output.encoder_features[k : k + 1, : len(gate)]
        )
        n = row.chunk_end_sample - row.chunk_start_sample
        current = x[k, :n].astype(float) * norm["stdev"] + norm["mean"]
        results.append(case(row, current, gate, rate, bases, shared[k], plan))
    return results


def review_tables(reviews, out):
    """Write local review artifacts only under the exclusive run directory."""
    reviews = sorted(reviews, key=lambda x: -x[0]["physical_nt"])
    summary = pd.DataFrame([info for info, _, _ in reviews])
    save_table(summary, out / "p3_reads.tsv")
    save_table(pd.concat([trace for _, trace, _ in reviews]), out / "p3_frames.tsv")
    cols = [
        NT,
        "physical_nt",
        "prediction_nt",
        "bonito_bases",
        "overlap_samples",
        "uncertain_boundary",
        "right_edge_unknown",
        "move_anomaly",
        "reason",
    ]
    save_table(summary[["read_id", *cols]], out / "p3_summary.tsv")
    with (out / "p3_review.html").open("x", encoding="utf-8") as page:
        page.write("""<!doctype html><meta charset="utf-8"><title>长平台复核</title>
        <style>body{max-width:1120px;margin:2em auto;font:16px sans-serif;color:#203446}
        svg{width:100%;font-size:13px}code{overflow-wrap:anywhere}
        section{break-inside:avoid;border-top:1px solid #ddd;margin-top:2em}</style>
        <h1>长平台复核</h1><p>横轴为原始 sample 坐标。蓝线为校准电流，橙线为 Gate，
        灰带为匹配平台。
        红带为归档 Dorado move 异常，紫带为 Bonito 长 move 间隔。
        绿色竖线代表 A，深色代表其他发射。
        两类间隔重叠可以提示停滞风险。边界仍须单独判断。NA 表示缺失。
        序列来自候选区间的 Bonito 解码，仅供观察。</p>""")
        for info, _, image in reviews:
            page.write(f"<section><h3>{escape(str(info['read_id']))}</h3>")
            page.write(
                f"<p>标称 {info[NT]} nt　平台时长折算 {info['physical_nt']:.2f} nt　"
                f"模型 {info['prediction_nt']:.2f} nt　"
                f"边界不确定 {info['uncertain_boundary']}　"
                f"右端未知 {info['right_edge_unknown']}　"
                f"Dorado 异常样本数 {info['dorado_anomaly_samples']}　"
                f"两者重叠 {info['overlap_samples']}</p>".replace("nan", "NA")
            )
            page.write(
                image
                + "<code>"
                + escape(info["sequence"] or info["reason"])
                + "</code></section>"
            )
    print("p3", summary[cols].round(3).to_string(index=False))

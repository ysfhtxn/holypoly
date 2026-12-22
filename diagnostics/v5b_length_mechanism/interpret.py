"""Six complementary analyses of the same frozen, ungated length estimates."""

import numpy as np
import pandas as pd
from cohort import FILE, FLAGS, NT, check
from measures import measure, save_table
from mechanism_inputs import TAG
from regions import inspect
from timing import METHODS

FOLDERS = (
    "00_replay",
    "01_gate_coverage",
    "02_duration",
    "03_rate",
    "04_speed",
    "05_interruption",
    "06_boundary",
    "07_read_atlas",
    "08_summary",
)


def score(df, values):
    """Retain all-ID coverage and compare raw vs variant on identical usable IDs."""
    ok = ~df.status_failure & values.notna()
    error = (values - df[NT]).where(ok)
    hit = error.abs().le(10)
    original = df.within_threshold & ~df.status_failure
    return dict(
        n=len(df),
        valid=int(ok.sum()),
        failure=int(df.status_failure.sum()),
        unavailable=int((~df.status_failure & values.isna()).sum()),
        mean_abs_nt=error.abs().mean(),
        median_abs_nt=error.abs().median(),
        bias_nt=error.mean(),
        within_10_pct=100 * hit.mean(),
        paired_raw_within_10_pct=100 * original[ok].mean(),
        paired_within_10_pct=100 * hit[ok].mean(),
        paired_raw_mean_abs_nt=df.abs_nt[ok].mean(),
        gained=int((hit & ~original).sum()),
        lost=int((~hit & original & ok).sum()),
        paired_ae_change_nt=(error.abs() - df.abs_nt).mean(),
    )


def comparisons(frame, columns, extra=False):
    """Report a raw reference beside each one-factor change, stratified by length."""
    result = []
    groups = [("all", frame), ("positive", frame[frame[NT].gt(0)]), *frame.groupby(NT)]
    for lab, part in groups:
        if part.empty:
            continue
        strata = [("all", part)]
        if extra:
            strata.extend(part.groupby("speed_reliability", dropna=False))
        for stratum, rows in strata:
            for name in dict.fromkeys(["predicted_nt", *columns]):
                result.append(
                    dict(
                        group=lab,
                        speed=stratum,
                        variant=name,
                        **score(rows, rows[name]),
                    )
                )
    return pd.DataFrame(result)


def decompose(df, arrays, pa, plan, alpha):
    """Check D+G+R, integrate partial-frame overlap and compute alternative lengths."""
    head = plan["model_config"]
    base = measure(df, TAG, arrays, head, alpha, 10, plan["edge"])
    base = base.join(
        df[[col for col in df if col not in base and col not in (TAG, TAG + "_status")]]
    )
    tables, events, edges = [], [], []
    for index, row in enumerate(base.itertuples()):
        first, end = arrays["offsets"][index : index + 2]
        gate = arrays["gate"][first:end].astype(float)
        rate = arrays["rate"][first:end].astype(float)
        stats, local, edge = inspect(
            row.Index, row, pa[row.Index], gate, rate, alpha, plan
        )
        events.extend(local)
        edges.extend(edge)
        tables.append(stats)
    base = base.join(pd.DataFrame(tables, index=base.index))
    base["without_rate_nt"] = base.D_nt + base.G_nt
    base["rate_ae_gain_nt"] = (base.without_rate_nt - base[NT]).abs() - base.abs_nt
    base["upper_nt"] = (1 + head["rate_beta"]) * base.D_nt
    base["gate_fixed_upper_nt"] = (1 + head["rate_beta"]) * base.without_rate_nt
    base["cap_below_band"] = base.upper_nt.lt(base[NT] - 10)
    base["gate_cap_below_band"] = base.gate_fixed_upper_nt.lt(base[NT] - 10)
    base["platform_open_nt"] = base.predicted_nt + base.platform_gate_deficit_nt
    base["outside_removed_nt"] = base.inside_contribution_nt
    check(
        (base.predicted_nt <= base.upper_nt + 1e-3).all(),
        "integral exceeds structural cap",
    )
    base["s_used"] = base.s_original.clip(*head["s_local_clamp"])
    numerator = base.s_used * base.predicted_nt
    for method in METHODS:
        s = base["s_" + method]
        check((np.isfinite(s) & s.gt(0)).all(), f"invalid timing {method}")
        denominator = s.clip(*head["s_local_clamp"])
        base["length_" + method + "_nt"] = numerator / denominator
        if method != "original":
            base["s_ratio_" + method] = base.s_used / denominator
            base["delta_" + method + "_nt"] = (
                numerator / denominator - base.predicted_nt
            )
    base["s_required"] = numerator / base[NT].where(base[NT].gt(0))
    base["s_required_ratio"] = base.s_required / base.s_used
    base["s_clamped"] = base.s_used.ne(base.s_original)
    check(
        base.prob_zero_nt.ge(0.7).equals(base.saved_prob_zero.ge(0.7)),
        "replayed zero probability crossed the 0.7 cutoff",
    )
    base["length_p07_nt"] = base.predicted_nt.mask(
        base.shared_status.eq("zero_nt") & base.prob_zero_nt.ge(0.7), 0
    ).mask(base.status_failure)
    base["failure_reason"] = np.where(base.status_failure, "shared_status_failure", "")
    base["band"] = np.select(
        [base.status_failure, base.under_threshold, base.bias_nt.gt(10)],
        ["failure", "under", "over"],
        "within",
    )
    base["within_threshold"] &= ~base.status_failure
    check(
        np.allclose(base.length_original_nt, base.predicted_nt),
        "original timing mismatch",
    )
    gaps = (
        pd.DataFrame(events)
        if events
        else pd.DataFrame(
            columns=[
                "read_id",
                "kind",
                "start_sample",
                "end_sample",
                "gap_duration_ms",
                "flank_ms",
                "gap_deficit_nt",
                "gate_recovery_ms",
            ]
        )
    )
    return base, gaps, pd.DataFrame(edges)


def summary_groups(base):
    """Stratify overlapping evidence without labeling any signal interval as truth."""
    columns = [
        "predicted_nt",
        "bias_nt",
        "abs_nt",
        "within_threshold",
        "D_nt",
        "G_nt",
        "R_nt",
        "gate_mean",
        "platform_gate_coverage",
        "platform_gate_deficit_nt",
        "outside_contribution_nt",
        "weighted_rate",
        "rate_ae_gain_nt",
        "s_local",
        "cap_below_band",
        "gate_cap_below_band",
        "union_ms",
        "left_gate_mean",
        "right_gate_mean",
        "right_slope_nt_ms",
        "right_active",
    ]
    summaries = []
    for field in [
        "band",
        FILE,
        *FLAGS,
        "right_active",
        "left_active",
        "cap_below_band",
    ]:
        group = base.groupby([NT, field], dropna=False)
        stats = group[columns].mean().join(group.size().rename("n"))
        stats["with_platform"] = group.has_platform.sum()
        stats["failures"] = group.status_failure.sum()
        stats.index.names = [NT, "value"]
        summaries.append(stats.reset_index().assign(feature=field))
    return pd.concat(summaries, ignore_index=True)


def correlations(base):
    """Rank correlation within nominal groups excludes missing or constant pairs."""
    rows = []
    for length, part in base.groupby(NT):
        for x in [
            "s_local",
            "speed_log_sd",
            "signal_mad_pa",
            "platform_stability",
            "bias_nt",
            "abs_nt",
        ]:
            for y in ("weighted_rate", "R_nt", "gate_mean", "rate_ae_gain_nt"):
                valid = part[[x, y]].dropna()
                rho = valid.rank().corr().iloc[0, 1] if len(valid) > 1 else np.nan
                rows.append(
                    {NT: length, "x": x, "y": y, "n": len(valid), "spearman": rho}
                )
    return pd.DataFrame(rows)


def publish(out, base, gaps, edges, review, plan):
    """Write one row per selected ID plus structured event and sensitivity tables."""
    _, gate, duration, rate, speed, interrupt, boundary, atlas, summary = [
        out / key for key in FOLDERS
    ]
    save_table(base.reset_index(), summary / "read_decomposition.tsv")
    save_table(summary_groups(base), summary / "strata.tsv")
    save_table(
        review.join(base[[FILE, "s_local", "predicted_nt", "bias_nt"]]).reset_index(),
        atlas / "pages.tsv",
    )
    save_table(gaps, interrupt / "events.tsv")
    save_table(edges, boundary / "windows.tsv")
    save_table(correlations(base), rate / "correlations.tsv")
    metrics = {
        gate: [
            "gate_mean",
            "gate_sum",
            "gate_low",
            "gate_high",
            "has_platform",
            "gate_inside_platform",
            "gate_outside_platform",
            "platform_gate_coverage",
            "platform_gate_deficit_nt",
            "outside_contribution_nt",
        ],
        duration: [
            "D_nt",
            "G_nt",
            "R_nt",
            "effective_samples",
            "gate_duration_ms",
            "raw_duration_ms",
            "upper_nt",
            "cap_below_band",
            "gate_cap_below_band",
        ],
        rate: [
            "rate_mean",
            "weighted_rate",
            "rate_low",
            "rate_high",
            "early_rate",
            "mid_rate",
            "late_rate",
            "R_nt",
            "rate_ae_gain_nt",
        ],
        speed: [
            "s_used",
            "s_whole_read",
            "s_nearest2",
            "s_head_median",
            "s_train_median",
            "s_reliability",
            "s_ratio_nearest2",
            "s_ratio_head_median",
            "s_ratio_whole_read",
            "delta_nearest2_nt",
            "delta_head_median_nt",
            "delta_whole_read_nt",
            "s_required_ratio",
            "selected_after_head",
            "nearest_gap_samples",
            "head_fallback",
            "s_clamped",
        ],
        interrupt: [
            "platform_gap_count",
            "unstable_count",
            "gate_dip_count",
            "union_count",
            "union_ms",
            "fill_gate_nt",
            "fill_rate_nt",
            "fill_both_nt",
        ],
        boundary: [
            "first_gate",
            "last_gate",
            "left_gate_mean",
            "right_gate_mean",
            "left_active",
            "right_active",
            "left_gate_deficit_nt",
            "right_gate_deficit_nt",
            "gate_delay_ms",
            "gate_tail_gap_ms",
            "left_platform_delay_ms",
            "right_platform_gap_ms",
            "right_slope_nt_ms",
            "right_edge_unknown",
        ],
    }
    for folder, cols in metrics.items():
        groups = base.groupby([NT, "band"])
        stats = groups[cols].mean().join(groups.size().rename("n"))
        stats["with_platform"] = groups.has_platform.sum()
        save_table(stats.reset_index(), folder / "by_length_band.tsv")
    for folder, cols in (
        (gate, ["gate_all_open_nt", "platform_open_nt", "outside_removed_nt"]),
        (rate, ["without_rate_nt"]),
        (speed, ["length_" + k + "_nt" for k in METHODS]),
        (interrupt, [k for k in base if k.startswith("fill_") and "ms_nt" in k]),
        (
            summary,
            [
                "length_p07_nt",
                "without_rate_nt",
                "fill_both_nt",
                "length_nearest2_nt",
                "length_head_median_nt",
                "length_whole_read_nt",
                "length_train_median_nt",
                "length_reliability_nt",
            ],
        ),
    ):
        save_table(comparisons(base, cols, folder == speed), folder / "comparison.tsv")
    indicators = base[
        [
            "has_platform",
            "cap_below_band",
            "gate_cap_below_band",
            "right_active",
            "right_edge_unknown",
            "internal_interruption",
            "move_anomaly",
        ]
    ].copy()
    indicators["gate_dip"] = base.gate_dip_count.gt(0)
    indicators["variable_speed"] = base.speed_reliability.eq("variable")
    keys = [NT, "band", *indicators.columns]
    save_table(
        base[[NT, "band"]]
        .join(indicators)
        .groupby(keys, dropna=False)
        .size()
        .rename("n")
        .reset_index(),
        summary / "overlap.tsv",
    )
    write_report(summary, base, plan)


def write_report(folder, df, plan):
    """Generate a concise Chinese report of measured effects and nonidentifiability."""
    long = df[df[NT].ge(80)]
    failed = int(df.status_failure.sum())
    raw = score(df, df.predicted_nt)
    zeroing = score(df, df.length_p07_nt)
    lines = [
        "# Poly(A) 长度积分诊断",
        "",
        f"检查点 `{TAG}`，训练后的 α 为 {df.alpha.iloc[0]:.6f}。"
        f"共 {len(df)} 条验证读段，"
        f"状态失败 {failed} 条。原始回归与状态置零分别记录。",
        "标称构建长度为弱标签。候选平台和风险标记不能证明真实边界、碱基中断或截断。",
        "±10 nt 表示与构建标称长度相差不超过 10 nt，状态失败计为未命中。"
        "绝对差仅在有效输出上计算。",
        "定向样本只解释个例，比例不能外推。"
        if plan["mode"] == "smoke"
        else "完整验证集。未使用 test。",
        "",
        f"本次样本的原始回归 ±10 nt 比例为 {raw['within_10_pct']:.2f}%，"
        f"共享状态判零且概率 ≥0.7 时置零后为 {zeroing['within_10_pct']:.2f}%。"
        f"新增 {zeroing['gained']} 条，损失 {zeroing['lost']} 条。"
        f"缺少候选平台的有 {(~df.has_platform).sum()} 条。",
        "",
        "## 每条 read 的长度来源",
        "",
        "D 为全开 Gate、基准 Rate 的持续时间贡献，"
        "G 是 Gate 调整，R 是含交互项的 Rate 调整。",
        f"逐条重建 D + G + R 的最大绝对差为 {df.replay_error_nt.abs().max():.6f} nt。",
        "",
        "|标称 nt|读段|平均 D|平均 G|平均 R|平均预测|平均绝对差|±10 nt|上限不足|",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for nt, part in df.groupby(NT):
        m = score(part, part.predicted_nt)
        lines.append(
            f"|{nt}|{len(part)}|{part.D_nt.mean():.2f}|{part.G_nt.mean():.2f}|"
            f"{part.R_nt.mean():.2f}|{part.predicted_nt.mean():.2f}|{m['mean_abs_nt']:.2f}|"
            f"{m['within_10_pct']:.2f}%|{part.cap_below_band.sum()}|"
        )
    lines.extend(["", "## 长 Poly 诊断", ""])
    if len(long):
        supported = long[long.has_platform]
        lines.extend(
            [
                f"- 标称 ≥80 nt 共 {len(long)} 条，其中 {len(supported)} 条有候选平台。"
                f"上限低于标称减 10 nt 的有 {long.cap_below_band.sum()} 条。",
                "- 平台内 Gate 贡献缺口均值 "
                f"{supported.platform_gate_deficit_nt.mean():.2f} nt，"
                f"平台外贡献均值 {supported.outside_contribution_nt.mean():.2f} nt。",
                f"- {long.union_count.gt(0).sum()} 条含内部间隙或 Gate 低谷。"
                f"末端 {plan['primary_ms']:g} ms 平均 Gate "
                f"≥ {plan['gate_cut']:g} 的有 {long.right_active.sum()} 条。"
                "末端活跃不能量化信号之外缺失的 nt。",
                f"- Rate 修正让 {long.rate_ae_gain_nt.gt(0).sum()} 条更接近标称，"
                f"让 {long.rate_ae_gain_nt.lt(0).sum()} 条偏离标称。"
                f"原计时有 {long.selected_after_head.gt(0).sum()} 条使用了"
                "越过候选起点或位于其后的窗口。",
                "",
                "|离线替换|有效读段|平均绝对差 nt|±10 nt|新增命中|损失命中|",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for key in [
            "predicted_nt",
            "length_p07_nt",
            "without_rate_nt",
            "fill_gate_nt",
            "fill_rate_nt",
            "fill_both_nt",
            *["length_" + k + "_nt" for k in METHODS[1:]],
        ]:
            s = score(long, long[key])
            lines.append(
                f"|{key}|{s['valid']}|{s['mean_abs_nt']:.2f}|{s['within_10_pct']:.2f}%|"
                f"{s['gained']}|{s['lost']}|"
            )
    lines.extend(
        [
            "",
            "无候选平台时，平台内外贡献记为 NA。"
            "比较平台替换效果请使用 comparison.tsv 中的配对列。",
            f"前置计时窗口不足两段时保留原计时，共 {df.head_fallback.sum()} 条。",
            "替换实验只描述固定特征下的数值敏感性，不能将不同方案的收益相加。",
            "",
            "[逐条分解](read_decomposition.tsv) · "
            "[图册](../07_read_atlas/read_atlas.pdf) · "
            "[页码](../07_read_atlas/pages.tsv) · [分层结果](strata.tsv)",
        ]
    )
    (folder / "REPORT.md").write_text("\n".join(lines) + "\n")

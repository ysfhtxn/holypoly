"""Display the bounded audit evidence; never reopen BAM/POD5 or load a model."""

from __future__ import annotations

import argparse
import csv
import html
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent


def render(run_dir: Path) -> None:
    """Create ten contact sheets and a linked index covering every selected read."""
    run_dir = run_dir.resolve(strict=True)
    if not run_dir.is_relative_to(ROOT / "outputs"):
        raise ValueError("outputs must remain in this diagnostic")
    with (run_dir / "reports/review_results.tsv").open() as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    profiles = {
        row["read_id"]: row
        for row in json.loads((run_dir / "signal_audit/profiles.json").read_text())
    }
    if len(rows) != 100 or set(profiles) != {row["read_id"] for row in rows}:
        raise ValueError("all 100 reads need a signal display profile")
    output = run_dir / "figures/contact_sheets"
    output.mkdir(exist_ok=False)
    plt.rcParams.update(
        {"font.size": 8, "axes.spines.top": False, "axes.spines.right": False}
    )
    pages = []
    for offset in range(0, len(rows), 10):
        group = rows[offset : offset + 10]
        fig, axes = plt.subplots(
            10,
            2,
            figsize=(15, 19),
            layout="constrained",
            gridspec_kw={"width_ratios": [1, 1.5]},
        )
        for pair, row in zip(axes, group, strict=True):
            profile = profiles[row["read_id"]]
            for axis, kind in zip(pair, ("full", "context"), strict=True):
                values = profile[kind]
                axis.fill_between(
                    values["sample"],
                    values["min_pa"],
                    values["max_pa"],
                    color="#9ca3af",
                    alpha=0.4,
                    linewidth=0,
                )
                axis.plot(values["sample"], values["mean_pa"], color="#334155", lw=0.65)
                axis.axvspan(
                    profile["start_sample"],
                    profile["end_sample"],
                    color="#14b8a6",
                    alpha=0.22,
                )
                for bound in (profile["start_sample"], profile["end_sample"]):
                    axis.axvline(bound, color="#d97706", lw=0.8)
                axis.set(ylabel="Current (pA)", xlabel="Raw sample (acquisition order)")
            pair[0].set_title(
                f"{row['review_alias']} | {row['review_stratum']} | "
                f"pred={float(row['predicted_length_nt']):.3g} nt",
                loc="left",
                fontsize=8,
            )
            q = (
                float(row["candidate_mean_q"])
                if row["candidate_mean_q"]
                else float("nan")
            )
            pair[1].set_title(
                f"Called A={row['called_a_count']}, "
                f"longest A={row['called_longest_a_run']}; "
                f"Q={q:.1f}; samples={row['candidate_samples']}; "
                f"base-edge={row['touches_called_edge']}",
                loc="left",
                fontsize=8,
            )
        page = offset // 10 + 1
        fig.suptitle(
            f"Near-zero prediction audit: reads {offset + 1}–{offset + 10}/100",
            fontsize=14,
        )
        fig.supxlabel(
            "Green = original candidate; orange = provisional move boundaries. "
            "Signal shape does not establish Poly identity."
        )
        path = output / f"{page:02d}_reads_{offset + 1:03d}_{offset + 10:03d}.png"
        fig.savefig(path, dpi=110)
        plt.close(fig)
        pages.append(path)
    index = run_dir / "reports/REVIEW_INDEX.html"
    pieces = [
        '<!doctype html><meta charset="utf-8"><title>100-read near-zero audit</title>',
        "<style>body{font:14px sans-serif;max-width:1500px;"
        "margin:24px auto;padding:12px}"
        "table{border-collapse:collapse;width:100%}"
        "td,th{border:1px solid #ccc;padding:6px}"
        "code{word-break:break-all}img{width:100%}.a{background:#ccfbf1}</style>",
        "<h1>100条近零预测：逐 read 证据</h1>",
        "<p>本页仅展示序列、provisional moves及信号证据。"
        "A计数、时长比和波形均不是逐read真实长度；"
        "接触观测边缘不证明截断；未经独立证实不得赋予0 nt标签。"
        "分层抽样不能代表总体比例。</p>",
        '<p><a href="review_results.tsv">下载逐read证据表</a></p>',
    ]
    for page, path in enumerate(pages):
        group = rows[page * 10 : page * 10 + 10]
        pieces.append(
            f'<h2>第{page + 1}页</h2><img loading="lazy" '
            f'src="../figures/contact_sheets/{path.name}">'
        )
        pieces.append(
            "<table><tr><th>Read</th><th>长度预测 / 状态</th>"
            "<th>局部序列（绿色为候选）</th><th>当前证据归类</th></tr>"
        )
        for row in group:
            local = (
                html.escape(row["left_context_80bases"])
                + '<span class="a">'
                + html.escape(row["candidate_sequence"])
                + "</span>"
                + html.escape(row["right_context_80bases"])
            )
            pieces.append(
                f"<tr><td>{row['review_alias']}</td>"
                f"<td>{float(row['predicted_length_nt']):.4g} nt<br>"
                f"{html.escape(row['model_status'])}</td><td><code>{local}</code></td><td>"
                f"{html.escape(row['review_outcome'])}<br>{html.escape(row['review_reason'])}</td></tr>"
            )
        pieces.append("</table>")
    index.write_text("\n".join(pieces))
    (run_dir / "metadata/display_manifest.json").write_text(
        json.dumps(
            {
                "reads": len(rows),
                "contact_sheets": [str(path.relative_to(run_dir)) for path in pages],
                "index": str(index.relative_to(run_dir)),
                "raw_data_reopened": False,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    render(parser.parse_args().run_dir)

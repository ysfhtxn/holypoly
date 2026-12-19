"""Independently verify a completed gate diagnostic without opening signals."""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from cohort import CLASSES, FLAGS, NT, check, local_roots, read_json, sha

from holypoly.core.config import ConfigError


def verify(out):
    """Validate fingerprints, denominators, status and ragged frame reconstruction."""
    done = read_json(out / "complete.json")
    check(done["status"] == "complete", "run incomplete")
    for name, digest in done["sha256"].items():
        path = (out / name).resolve(strict=True)
        check(path.is_relative_to(out) and sha(path) == digest, f"corrupt file {name}")
    plan = read_json(out / "plan.json")
    check(plan["output"] == str(out), "run directory mismatch")
    n = plan["selected"]
    rows = pd.read_csv(
        out / "01_frames/reads.tsv", sep="\t", float_precision="round_trip"
    )
    paired = pd.read_csv(out / "04_read_comparison/paired.tsv", sep="\t")
    check(
        len(paired) == n
        and paired.read_id.is_unique
        and rows.split.eq("validation").all()
        and len(rows) == n * len(plan["models"]),
        "non-unique validation rows",
    )
    pages = pd.read_csv(out / "04_read_comparison/pages.tsv", sep="\t")
    check(
        len(pages) == sum(plan["review"].values())
        and pages.read_id.is_unique
        and pages.read_id.isin(paired.read_id).all()
        and pages.page.tolist() == list(range(1, len(pages) + 1)),
        "bad review page list",
    )
    for tag in plan["models"]:
        df = rows[rows.model == tag].reset_index(drop=True)
        with np.load(out / f"01_frames/{tag}.npz", allow_pickle=False) as saved:
            gate = saved["gate"].astype(float)
            rate = saved["rate"].astype(float)
            offsets = saved["offsets"]
            check(
                df.read_id.equals(paired.read_id)
                and np.array_equal(saved["read_id"], df.read_id)
                and np.array_equal(np.diff(offsets), df.valid_frames)
                and offsets[0] == 0
                and offsets[-1] == len(gate) == len(rate)
                and np.all((gate >= 0) & (gate <= 1)),
                f"frame mismatch {tag}",
            )
            if tag != "E15":
                logits = (saved["location_logits"] + saved["length_logits"]) / 2
                check(
                    np.isfinite(logits).all()
                    and np.array_equal(
                        np.asarray(CLASSES)[logits.argmax(axis=1)], df.shared_status
                    ),
                    f"invalid status {tag}",
                )
            total = np.add.reduceat(gate * rate, offsets[:-1])
            speed = np.clip(df.s_local, *plan["model_config"]["s_local_clamp"])
            replay = total * plan["stride"] / speed
            check(
                np.allclose(replay, df.predicted_nt, rtol=1e-5, atol=1e-3)
                and np.allclose(
                    replay, df.D_nt + df.G_nt + df.R_nt, rtol=1e-6, atol=1e-5
                )
                and np.allclose(df.gate_high + df.gate_middle + df.gate_low, 1),
                f"replay mismatch {tag}",
            )
    keys = ["model", NT]
    expected = rows.groupby(keys).size()
    for name in [
        "02_saturation/by_length",
        "03_decomposition/by_length",
        "05_status_conflict/counts",
        "06_quality_association/by_flag",
    ]:
        summary = pd.read_csv(out / (name + ".tsv"), sep="\t")
        if "feature" in summary:
            check(set(summary.feature) == set(FLAGS), "missing risk strata")
            groups = [g for _, g in summary.groupby("feature")]
        else:
            groups = [summary]
        for group in groups:
            check(
                expected.equals(group.groupby(keys).n.sum()), f"invalid counts {name}"
            )
    print(f"Verified {len(plan['models'])} models × {n} reads, {len(pages)} pages")
    print(out / "07_report/REPORT.md")


def main():
    """Resolve the named results under the configured work root."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/local.yaml"))
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    check(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.name), "invalid name")
    paths, work, data = local_roots(args.config)
    dest = (work / paths.results_dir / "v5b_gate_diagnostic" / args.name).resolve(
        strict=True
    )
    check(
        dest.is_relative_to(work) and not dest.is_relative_to(data),
        "unsafe results path",
    )
    verify(dest)


if __name__ == "__main__":
    try:
        main()
    except ConfigError as exc:
        raise SystemExit(f"配置错误 — {exc}") from None

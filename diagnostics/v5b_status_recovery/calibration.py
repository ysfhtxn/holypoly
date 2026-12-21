"""Audit location, length and shared zero probabilities on saved validation rows."""

import argparse
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from cohort import CLASSES, NT, PROJECT, check, local_roots, read_json, sha, table
from measures import save_table
from run import write_json

from holypoly.training.v5b_sampling import fingerprint


def branch_metrics(rows, pooling):
    """Rebuild three-class decisions and measure calibration for zero vs nonzero."""
    # [validation reads, 3] in stored class order. Average logits in forward dtype.
    loc = rows[["location_logit_" + c for c in CLASSES]].to_numpy(np.float32)
    length = rows[[pooling + "_length_logit_" + c for c in CLASSES]].to_numpy(
        np.float32
    )
    target = rows.label_status.to_numpy()
    zero = target == "zero_nt"
    n0 = int(zero.sum())
    check(
        0 < n0 < len(rows)
        and np.isin(target, ["poly_present", "zero_nt"]).all()
        and np.array_equal(zero, rows[NT].eq(0)),
        "expected paired zero and positive weak labels",
    )
    baseline = rows.location_status.to_numpy() == target
    scores, bins = [], []
    for branch, logits in (
        ("location", loc),
        ("length", length),
        ("shared", (loc + length) / 2),
    ):
        check(np.isfinite(logits).all(), "nonfinite status logits")
        status = np.array(CLASSES)[logits.argmax(1)]
        check(np.array_equal(status, rows[branch + "_status"]), "saved status differs")
        x = logits.astype(np.float64)
        weights = np.exp(x - x.max(1, keepdims=True))
        prob = weights[:, 1] / weights.sum(1)
        if branch == "shared":
            check(
                np.allclose(prob, rows.prob_zero_nt, rtol=1e-6, atol=1e-9),
                "saved shared probabilities differ",
            )
        # Rank ties count half. Failure predictions remain a separate class.
        ranks = pd.Series(prob).rank().to_numpy()
        auc = (ranks[zero].mean() - (n0 + 1) / 2) / (len(rows) - n0)
        keys = dict(model=rows.model.iloc[0], pooling=pooling, branch=branch)
        idx = np.minimum((10 * prob).astype(int), 9)
        ece = 0.0
        for i in np.unique(idx):
            mask = idx == i
            freq, avg = zero[mask].mean(), prob[mask].mean()
            ece += mask.mean() * abs(freq - avg)
            bins.append(
                dict(
                    **keys,
                    lower=i / 10,
                    upper=(i + 1) / 10,
                    n=mask.sum(),
                    predicted_zero=avg,
                    observed_zero=freq,
                )
            )
        correct = status == target
        scores.append(
            dict(
                **keys,
                n=len(rows),
                errors=(~correct).sum(),
                zero_missed=(zero & (status != "zero_nt")).sum(),
                positive_called_zero=(~zero & (status == "zero_nt")).sum(),
                failures=(status == "failure").sum(),
                fixed_vs_location=(~baseline & correct).sum(),
                lost_vs_location=(baseline & ~correct).sum(),
                zero_auc=auc,
                zero_brier=np.mean((prob - zero) ** 2),
                zero_ece=ece,
            )
        )
    return scores, bins


def collect(source):
    """Require unchanged control and baseline tables in validation order."""
    plan = read_json(source / "plan.json")
    train = read_json(source / "train.json")
    probe = read_json(source / "probe.json")
    check(
        read_json(source / "complete.json")["status"]
        == train["status"]
        == probe["status"]
        == "complete"
        and read_json(source / "prepare.json")["plan_sha256"]
        == sha(source / "plan.json")
        and train["matched_rng"]
        and not plan["test_evaluated"],
        "incomplete or unpaired training run",
    )
    tag = f"C_e{plan.get('start_epoch', 5)}"
    scores, bins, digests = [], [], {}
    labels = None
    for folder, mode, receipt in (
        (tag, "sum", probe["models"][tag]),
        ("control_sum", "sum", train["arms"]["sum"]),
        ("control_mean", "mean", train["arms"]["mean"]),
    ):
        path = source / folder / "reads.tsv"
        digests[folder] = sha(path)
        check(
            path.resolve() == path
            and digests[folder] == receipt["sha256"]["reads.tsv"],
            f"changed source {folder}",
        )
        rows = table(path)
        check(
            fingerprint(rows.index) == plan["order_sha256"]
            and rows.split.eq("validation").all()
            and rows.label_source.eq(plan["label_source"]).all()
            and (labels is None or labels.equals(rows[NT])),
            "validation membership or labels differ",
        )
        labels = rows[NT]
        summary, hist = branch_metrics(rows, mode)
        scores.extend(summary)
        bins.extend(hist)
    return pd.DataFrame(scores), pd.DataFrame(bins), digests


def main():
    """Print the CPU-only audit and optionally publish a new aggregate directory."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--source", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/local.yaml"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()
    start = datetime.now(UTC).isoformat()
    paths, work, data = local_roots(args.config)
    root = work / paths.results_dir / "v5b_status_recovery"
    source, out = root / args.source, root / args.name
    for folder in (source, out):
        check(
            re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", folder.name)
            and folder.parent == root
            and folder.resolve() == folder
            and folder.is_relative_to(work)
            and not any(folder.is_relative_to(p) for p in (PROJECT, data)),
            f"invalid diagnostic directory {folder}",
        )
    check(
        not out.exists() and source.is_dir(),
        "expected completed source and new output name",
    )
    scores, bins, digests = collect(source)
    print(scores.round(6).to_string(index=False))
    print("Output" if args.run else "Dry run", out)
    if not args.run:
        return
    plan = read_json(source / "plan.json")
    raw = paths.resolve_pod5_root() or Path(plan["pod5_root"]).resolve()
    check(not out.is_relative_to(raw), "output under POD5 root")
    git = subprocess.check_output(
        ["git", "-C", str(PROJECT), "rev-parse", "HEAD"], text=True
    ).strip()
    out.mkdir()
    save_table(scores, out / "branches.tsv")
    save_table(bins, out / "calibration.tsv")
    write_json(
        out / "complete.json",
        dict(
            status="complete",
            source=str(source),
            input_sha256=digests,
            source_plan_sha256=sha(source / "plan.json"),
            git=git,
            code=sha(Path(__file__)),
            command=sys.argv,
            started=start,
            finished=datetime.now(UTC).isoformat(),
            python=sys.version,
            numpy=np.__version__,
            pandas=pd.__version__,
            label_source=plan["label_source"],
            test_evaluated=False,
            sha256={p.name: sha(p) for p in out.glob("*.tsv")},
        ),
    )


if __name__ == "__main__":
    main()

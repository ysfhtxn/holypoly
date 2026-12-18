"""Verify the complete factorial design and evaluate planned risk limits."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from collect import check_output, now, write
from evaluate import RUNS
from locked import digest, read
from paired_data import CFG, HERE
from position_probe import GRID
from train_paired import verify


def audit_training(root):
    """Check pairing, two full epochs, unchanged splits, heads and restored weights."""
    runs = root / "runs"
    meta = read(runs / "completed.json")
    assert meta["script"] == digest(HERE / "train_paired.py")
    assert meta["table"] == digest(runs / "epochs.tsv") and meta["design"] == CFG
    assert set(meta["records"]) == set(RUNS[1:])
    assert digest(root / "selection.tsv") == read(root / "lock.json")["table"]
    chosen = pd.read_csv(root / "selection.tsv", sep="\t")
    train = set(chosen.loc[chosen.split.eq("train"), "read_id"])
    valid = set(chosen.loc[chosen.split.eq("validation"), "read_id"])
    assert train.isdisjoint(valid) and len(train) == 1792 and len(valid) == 700
    rows = []
    for name, hashval in meta["records"].items():
        path = runs / name
        assert digest(path / "record.json") == hashval
        log = read(path / "record.json")
        for k, sha in log["files"].items():
            assert digest(path / k) == sha
        assert [v["step"] for v in log["epochs"]] == [224, 448]
        for r in log["epochs"]:
            assert name == f"{r['seed']}_{r['arm']}"
            assert r["sequence_examples"] == 224
            assert np.isfinite(r["joint_loss"])
        last = log["epochs"][-1]
        assert min(last[k + "_change"] for k in ["encoder", "gate", "rate"]) > 0
        rows.extend(log["epochs"])
        v = pd.read_csv(path / "validation.tsv", sep="\t")
        assert set(v.read_id) == valid and len(v) == 700
        diff = v.predicted_length_nt - v.nominal_length_nt
        assert np.isclose(diff[v.nominal_length_nt.gt(0)].abs().mean(), last["val_mae"])
        if name.endswith("_B"):
            schedule = pd.read_csv(path / "layouts.tsv", sep="\t")
            assert set(schedule.read_id) == train
            counts = schedule.groupby("read_id").offset_sample.agg(
                ["min", "max", "size"]
            )
            assert counts["size"].eq(2).all() and counts["min"].eq(0).all()
            assert (
                counts["max"].gt(0).all() and (schedule.offset_sample % 12 == 0).all()
            )
    verify(rows)
    assert len(rows) == 40 and sum(r["step"] for r in rows if r["epoch"] == 2) == 8960
    return pd.DataFrame(rows).query("epoch==2")


def assess(metrics, contrasts):
    """Perform the 4/5 paired check, the three proposed alerts and mechanism check."""
    assert metrics.groupby("group")[["n", "missing"]].nunique().eq(1).all().all()
    # Treat one-ULP differences between equal weighted fractions as ties.
    lookup = contrasts.round(12).set_index(["group", "contrast", "metric"])
    for arm, against, comparison in [
        ("A", "zero", "A_vs_zero"),
        ("B", "zero", "B_vs_zero"),
        ("C", "zero", "C_vs_zero"),
        ("D", "zero", "D_vs_zero"),
        ("B", "A", "position_original"),
        ("C", "A", "speed_left"),
        ("D", "A", "D_vs_A"),
        ("D", "C", "position_half"),
        ("D", "B", "speed_augmented"),
        ("D", "zero_half", "D_vs_zero_half"),
        ("C", "zero_half", "C_vs_zero_half"),
    ]:
        result = dict(arm=arm, reference=against, contrast=comparison)
        for group in ["positive", "macro"]:
            a = lookup.loc[(group, comparison, "mae")]
            b = lookup.loc[(group, comparison, "within10")]
            result[group + "_mae_delta"] = a.delta
            result[group + "_within10_delta"] = b.delta
            both = sum((a[str(seed)] < 0) & (b[str(seed)] > 0) for seed in CFG["seeds"])
            result[group + "_both_improved"] = int(both)
            result[group + "_pass"] = bool(a.delta < 0 and b.delta > 0 and both >= 4)
        for name, group, metric, limit in [
            ("zero_gt10", "0", "high10", 0.01),
            ("zero_status", "0", "wrong_status", 0.01),
            ("sixty_high", "60", "high10", 0.02),
        ]:
            effect = lookup.loc[(group, comparison, metric)]
            result.update(
                {
                    name: effect.delta,
                    name + "_lo": effect.lo,
                    name + "_hi": effect.hi,
                    name + "_flag": "alert"
                    if effect.delta >= limit
                    else ("uncertain" if effect.hi >= limit else "within_sample_limit"),
                }
            )
        response = lookup.loc[("long", comparison, "position_rms")]
        original = lookup.loc[("long", comparison, "mae")]
        result.update(
            long_rms_delta=response.delta,
            long_mae_delta=original.delta,
            mechanism=bool(response.delta < 0 and original.delta <= 0),
        )
        yield result


def verify_replay(current, previous):
    """Check IDs and every prediction of the untouched five-layout reference."""
    reference = current[current.run.eq("zero") & current.status.eq("ok")]
    a = reference.set_index("read_id")
    b = previous.set_index("read_id")
    assert a.index.is_unique and b.index.is_unique
    assert set(a.index) == set(b.index)
    b = b.loc[a.index]
    assert a.file.equals(b.file)
    assert a.nominal_length_nt.equals(b.nominal_length_nt)
    changes = {pos: float((a[pos + "_nt"] - b[pos]).abs().max()) for pos in GRID}
    assert max(changes.values()) < 0.002
    return changes


def verify_batches(folder, rows, old, previous):
    """Check equal batch sizes strictly and report cross-size differences."""
    checks = folder.parent.parent / "batch_check"
    meta = read(checks / "checks.json")
    assert meta["old"] == digest(old.parent / "run.json")
    assert meta["current"] == digest(folder.parent / "complete.json")
    assert meta["script"] == digest(HERE / "batch_check.py")
    for name, sha in meta["files"].items():
        assert digest(checks / name) == sha
    origin = old.parent / "paired.tsv"
    assert digest(origin) == read(old.parent / "run.json")["tables"]["paired"]
    states = pd.read_csv(origin, sep="\t", usecols=["read_id", "arm", "shared_status"])
    labels = previous[["read_id", "file", "nominal_length_nt"]]
    batches = {}
    for size in [4, 8]:
        data = pd.read_csv(
            checks / f"batch_{size}.tsv", sep="\t", float_precision="round_trip"
        )
        assert data.read_id.is_unique and set(data.read_id) == set(labels.read_id)
        batches[size] = labels.merge(data, on="read_id", validate="1:1")
    a, b = batches[4], batches[8]
    formatted = a.rename(columns={pos: pos + "_nt" for pos in GRID})
    formatted = formatted.assign(run="zero", status="ok")
    results = dict(
        log=digest(checks / "checks.json"),
        batch4=verify_replay(formatted, previous),
        batch8=verify_replay(rows, b),
    )
    state4 = states.pivot(index="read_id", columns="arm", values="shared_status")
    state8 = rows[rows.run.eq("zero") & rows.status.eq("ok")].set_index("read_id")
    assert np.array_equal(state8.loc[b.read_id].shared_status, b.left_status)
    cross = {}
    for pos in GRID:
        key = pos + "_status"
        assert np.array_equal(state4.loc[a.read_id, pos], a[key])
        drift = (a[pos] - b[pos]).abs()
        first = a[pos] - a.nominal_length_nt
        second = b[pos] - b.nominal_length_nt
        cross[pos] = dict(
            max_nt=float(drift.max()),
            mean_nt=float(drift.mean()),
            outside_bound=int((drift >= 0.002).sum()),
            status_changes=int((a[key] != b[key]).sum()),
            high10_changes=int(((first > 10) != (second > 10)).sum()),
            within_changes={
                str(t): int(((first.abs() <= t) != (second.abs() <= t)).sum())
                for t in [1, 5, 10]
            },
        )
    results["between_batch_sizes"] = cross
    return results


def verify_predictions(folder, tag):
    """Verify timing failures, matched IDs, timing scale and the reference replay."""
    rows = pd.read_csv(
        folder / "predictions.tsv", sep="\t", float_precision="round_trip"
    )
    counts = rows.groupby("run").size()
    assert set(counts.index) == set(RUNS)
    assert counts.eq(700 if tag == "final" else 2100).all()
    assert not rows.duplicated(["run", "read_id"]).any()
    assert rows.groupby("read_id").run.nunique().eq(len(RUNS)).all()
    missing = rows.status.eq("failure")
    assert rows.loc[missing, "predicted_length_nt"].isna().all()
    assert rows.loc[missing, "failure_reason"].notna().all()
    valid = rows[~missing]
    assert valid.predicted_length_nt.equals(valid.left_nt)
    s = valid.s_local
    expected = valid.original_nt * s.clip(4, 60) / np.sqrt(s * CFG["s0"]).clip(4, 60)
    error = (expected - valid.half_nt).abs().max()
    assert error < 0.002
    result = dict(
        candidates=len(rows) // len(RUNS),
        failures=int(missing.sum() // len(RUNS)),
        max_rescale_difference_nt=float(error),
    )
    if tag == "review":
        old = check_output(HERE.parent / "encoder_position/outputs/analysis")
        key = "per_read.tsv"
        sha = digest(old / key)
        assert sha == read(old / "analysis.json")["output"][key]
        previous = pd.read_csv(old / key, sep="\t", float_precision="round_trip")
        result.update(reference=sha, replay=verify_batches(folder, rows, old, previous))
    return result


def run():
    """Write validation means, audit trails and paired safety comparisons."""
    start = now()
    root = check_output(Path(sys.argv[1]))
    valid = audit_training(root)
    results = []
    archive = {}
    replay = {}
    for tag in ["final", "review"]:
        out = root / tag / "tables"
        path = out / "stats.json"
        info = read(path)
        assert info["code"] == digest(HERE / "paired_stats.py")
        for k, sha in info["tables"].items():
            assert digest(out / k) == sha
        archive[tag] = digest(path)
        replay[tag] = verify_predictions(out, tag)
        metrics = pd.read_csv(out / "metrics.tsv", sep="\t")
        contrasts = pd.read_csv(out / "contrasts.tsv", sep="\t")
        for row in assess(metrics, contrasts):
            results.append(dict(cohort=tag, **row))
    folder = check_output(root / "summary")
    folder.mkdir()
    write(folder / "guardrails.tsv", results)
    columns = [
        "val_mae",
        "val_within10",
        "val_crf",
        "gate_change",
        "rate_change",
        "encoder_change",
    ]
    write(folder / "validation.tsv", valid.groupby("arm")[columns].mean().reset_index())
    with (folder / "checks.json").open("x") as f:
        json.dump(
            dict(
                start=start,
                end=now(),
                command=sys.argv,
                script=digest(__file__),
                runs=digest(root / "runs/completed.json"),
                statistics=archive,
                replay=replay,
                files={p.name: digest(p) for p in folder.glob("*.tsv")},
            ),
            f,
            indent=2,
        )


if __name__ == "__main__":
    run()

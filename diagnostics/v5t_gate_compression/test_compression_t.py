"""V5-T synthetic archive and counterfactual tests. No signals or weights."""

import json
import sys

import experiment_t as cli
import numpy as np
import pandas as pd
import pytest
from cohort import FILE, LABEL, NT, sha
from t_archive import Snapshot, packed
from t_controls import (
    binary,
    length_interval,
    paired,
    rate_controls,
    replacements,
    summarize,
    tradeoff,
)
from t_metrics import compensation, gate_profile, masks


def test_options(monkeypatch):
    """All six stages default to a read-only check. Reject path components."""
    for stage in (*cli.PRIORITIES, "all"):
        cmd = ["run", stage, "--name", "fresh", "--source", "old"]
        monkeypatch.setattr(sys, "argv", cmd)
        args, stages = cli.options()
        assert not args.run
        assert stages == (cli.PRIORITIES if stage == "all" else (stage,))
    for extra in (["--name", "../outside"], ["--source", ".."], ["--run", "--dry-run"]):
        monkeypatch.setattr(sys, "argv", cmd + extra)
        with pytest.raises(SystemExit):
            cli.options()


def toy(step=512, tag="d10", beta=0.0):
    """Build unequal valid grids with odd tails, a zero call and one failed read."""
    ids = pd.Index(["a", "b", "c", "d", "e"], name="read_id")
    edges = np.array([0, 5, 7, 10, 12, 13])
    g = np.array([0, 0.1, 0.5, 0.9, 1, 0.25, 0.75, 1, 0, 1, 1, 1, 0.1])
    if step > 512:
        g[1] = 0.25
    counts = np.diff(edges)
    sums = np.add.reduceat(g, edges[:-1])
    early = np.array(["zero_nt"] + ["poly_present"] * 4)
    status = early.copy()
    status[3] = "failure"
    rows = pd.DataFrame(
        {
            NT: [0, 20, 150, 150, 20],
            FILE: "file",
            "model": tag,
            "step": step,
            "label_source": LABEL,
            "label_status": early,
            "quality_tier": "tier_2",
            "speed_reliability": "stable",
            "focus": [False, False, True, False, False],
            "valid_frames": counts,
            "chunk_start_sample": 0,
            "chunk_end_sample": counts * 6 - 1,
            "s_local": 12.0,
            "s_used": 12.0,
            "alpha": 0.8,
            "duration_equiv_nt": counts / 2,
            "gate_sum": sums,
            "gate_coverage": sums / counts,
            "rate_beta": beta,
            "rate_correction_nt": 0.0,
            "constant_rate_nt": sums * 0.4,
            "predicted_nt": sums * 0.4,
            "combined_nt": np.where(
                status == "failure",
                np.nan,
                np.where(status == "zero_nt", 0, sums * 0.4),
            ),
            "shared_status": status,
            "early_status": early,
            "status": status,
            "failure_reason": np.where(status == "failure", "failed", ""),
            "flip1": 0.0,
            "flip2": 0.0,
            "even_gate": 0.5,
            "odd_gate": 0.5,
            "absolute_gap": 0.0,
            "frequent_flips": False,
        },
        index=ids,
    )
    return Snapshot(rows, g, edges)


def archive_gate(path, snap, **changes):
    """Save the valid frames in V5-S packed format."""
    values = dict(
        gate=snap.gate.astype(np.float32),
        read_ids=np.array(list(snap.rows.index)),
        offsets=snap.offsets,
    )
    np.savez_compressed(path, **(values | changes))


def test_packed(tmp_path):
    """Do not mix odd tails, missing IDs, changed row order or corrupted gates."""
    src = toy()
    path = tmp_path / "toy.npz"
    archive_gate(path, src)
    snap = packed(src.rows, path)
    ids = pd.Index(["c", "a", "e"])
    part = snap.subset(ids)
    assert part.rows.index.equals(ids)
    assert part.offsets.tolist() == [0, 3, 8, 9]
    np.testing.assert_allclose(part.gate, np.r_[src.gate[7:10], src.gate[:5], 0.1])
    for bad in (pd.Index(["f"]), pd.Index(["a", "a"])):
        with pytest.raises(ValueError, match="panel ID"):
            snap.subset(bad)
    with pytest.raises(ValueError, match="IDs"):
        packed(src.rows.iloc[::-1], path)
    for change in (
        dict(offsets=src.offsets + 1),
        dict(gate=np.ones_like(src.gate, dtype=np.float32)),
        dict(gate=np.full(src.gate.shape, np.nan, dtype=np.float32)),
    ):
        archive_gate(path, src, **change)
        with pytest.raises(ValueError):
            packed(src.rows, path)


def test_thresholds_and_rates():
    """Check Gate band boundaries, tie handling and exact constant Rate controls."""
    snap = toy()
    profile = gate_profile(snap)
    assert profile.loc["a", ["low", "mid", "high"]].tolist() == [0.2, 0.6, 0.2]
    assert profile.loc["a", "binary_coverage"] == 0.6
    assert profile.loc["c", "entropy_bits"] == 0
    _, data = paired(snap.rows, list(binary(snap, 6))[1])
    assert data.loc["a", "fixed_nt"] == pytest.approx(1.2)
    assert data.fixed_nt.equals(data.lower_nt) and data.fixed_nt.equals(data.upper_nt)
    controls = {x[0]: x[4] for x in rate_controls(snap, 0.6, 6)}
    np.testing.assert_allclose(controls["alpha_0512"], snap.rows.gate_sum * 0.3)
    np.testing.assert_allclose(controls["rate_one"], snap.rows.gate_sum * 0.5)
    np.testing.assert_allclose(controls["open"], snap.rows.valid_frames * 0.4)
    donor = toy(2048)
    donor.rows.loc["a", "s_used"] += 1
    with pytest.raises(ValueError, match="unaligned"):
        replacements(snap, donor, 6)


def test_local_bounds():
    """Unobserved frame rates must always give lengths inside both bounds."""
    rng = np.random.default_rng(23)
    snap = toy(beta=0.1)
    for _ in range(15):
        g = snap.gate
        delta = rng.uniform(-0.1, 0.1, size=g.shape)
        snap.rows["rate_correction_nt"] = 0.4 * snap.total(g * delta)
        for h in (g, np.zeros_like(g), rng.random(g.shape), (g >= 0.5).astype(float)):
            fixed, low, high = length_interval(snap, h, 6)
            exact = 0.4 * snap.total(h * (1 + delta))
            np.testing.assert_allclose(fixed, 0.4 * snap.total(h))
            assert (low <= exact + 1e-12).all() and (high >= exact - 1e-12).all()
            if h is g:
                np.testing.assert_allclose(low, high)
                np.testing.assert_allclose(low, exact)


def test_compensation():
    """Inverse coverage cancels duration. Constant variables have undefined rho."""
    d = np.array([1.0, 2.0, 3.0, 4.0])
    rows = pd.DataFrame(
        dict(
            duration_equiv_nt=d,
            gate_coverage=1 / d,
            predicted_nt=1.0,
            status=["poly_present"] * 3 + ["failure"],
        )
    )
    stats = compensation(rows)
    assert stats["n_log"] == 3
    assert stats["rho_duration_gate"] == pytest.approx(-1)
    assert stats["log_gate_slope"] == pytest.approx(-1)
    assert stats["log_mass_nt_slope"] == stats["log_prediction_slope"] == 0
    assert np.isnan(stats["rho_duration_predicted"])
    assert np.isnan(compensation(rows.assign(duration_equiv_nt=2))["log_gate_slope"])


def test_pairing():
    """A masked failure stays in n. Early zero prevents raw background spill."""
    rows = toy().rows
    before = pd.Series([0, 20, 119, 150, 20], index=rows.index)
    after = pd.Series([18, 42, 145, 150, 20], index=rows.index)
    control = ("test", "native", None, before, after, after - 8, after + 8)
    _, data = paired(rows, control)
    assert pd.isna(data.loc["d", "combined_nt"])
    groups = masks(data)
    scores = tradeoff(data, groups)
    assert scores["zero_raw_gt10"] == 1 and scores["zero_combined_gt10"] == 0
    assert scores["hard_gained10"] == 1 and scores["short_lost10"] == 1
    assert scores["long_guaranteed10"] == 0 and scores["long_possible10"] == 1
    all_reads = next(summarize(data, True, groups))
    assert all_reads["n"] == 5 and all_reads["failures"] == 1
    assert all_reads["net10"] == 0 and all_reads["hits10"] == 3


def fake_source(root):
    """Write all six synthetic V5-S arms at the three smoke observation points."""
    source = root / "results" / "v5s_gate_trajectory" / "previous"
    arms, budgets = cli.design(cli.PRIORITIES, False, 2048)
    ids = toy().rows.index
    fields = dict(
        test_evaluated=False,
        training=True,
        stages=list(cli.PRIORITIES),
        smoke=False,
        steps=2048,
    )
    plan = dict(
        label_source=LABEL,
        coordinates="raw sample [start,end)",
        order=cli.fingerprint(ids),
        selected=len(ids),
        test_evaluated=False,
        raw_root=str(root.parent / "raw"),
        gate_cut=0.5,
        model_config=dict(poly_stride=6, use_exit_bias=False, s_local_clamp=[4, 60]),
    )
    for tag, spec in arms.items():
        folder = source / tag
        folder.mkdir(parents=True)
        for step in (512, 896, 2048):
            snap = toy(step, tag, spec["rate_beta"])
            if step != 2048:
                snap = snap.subset(ids[:-1])
            snap.rows.assign(cap_nt=spec["cap_nt"], gate_mode=spec["gate_mode"]).to_csv(
                folder / f"reads_{step:04d}.tsv", sep="\t"
            )
            archive_gate(folder / f"gate_{step:04d}.npz", snap)
    cli.write_json(
        source / "plan.json",
        dict(
            **fields,
            seed=1,
            arms=arms,
            budgets=budgets,
            input_plan=plan,
            label_source=LABEL,
            selected=len(ids),
            validation_order=plan["order"],
            panel_n=len(ids) - 1,
            panel_order=cli.fingerprint(ids[:-1]),
        ),
    )
    hashes = {
        str(p.relative_to(source)): sha(p) for p in source.rglob("*") if p.is_file()
    }
    cli.write_json(
        source / "complete.json", dict(**fields, status="complete", sha256=hashes)
    )
    return source


def test_all_outputs(tmp_path, monkeypatch):
    """Round trip an archive through dry run, smoke, and bad-source rejection."""
    work = tmp_path / "work"
    raw = tmp_path / "raw"
    raw.mkdir()
    source = fake_source(work)
    monkeypatch.setenv("HOLYPOLY_DATA_ROOT", str(raw))
    monkeypatch.setenv("HOLYPOLY_WORK_ROOT", str(work))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run",
            "all",
            "--name",
            "new",
            "--source",
            "previous",
            "--smoke",
            "--config",
            "configs/default.yaml",
        ],
    )
    args, stages = cli.options()
    job = cli.prepare(args, stages)
    cli.execute(job, args)
    assert not job.out.exists()
    args.run = True
    job = cli.prepare(args, stages)
    cli.execute(job, args)
    out = job.out
    receipt = json.loads((out / "complete.json").read_text())
    assert receipt["smoke"] and not receipt["training"]
    assert all(sha(out / k) == v for k, v in receipt["sha256"].items())

    def read(name):
        """Read a single synthetic output table."""
        return pd.read_csv(out / (name + ".tsv"), sep="\t")

    assert set(read("overview").stage) == set(stages)
    for stage in stages:
        assert not read(stage + "_reads").empty
        assert read(stage + "_summary").smoke.all()
    assert len(read("archive_check")) == 6 * 3
    assert not read("p1_quintiles").empty
    p4 = read("p4_summary")
    assert set(zip(p4.step, p4.donor_step, strict=True)) == {
        (512, 2048),
        (896, 2048),
        (2048, 512),
        (2048, 896),
    }
    p5 = read("p5_summary")
    assert p5[p5.scope.eq("endpoint")].short_n.eq(2).all()
    assert p5[p5.scope.eq("panel")].short_n.eq(1).all()
    assert set(read("p5_metrics")["mode"]) == {"raw", "early_zero"}
    with pytest.raises(ValueError, match="existing output"):
        cli.prepare(args, stages)
    args.name = "link"
    (out.parent / "link").symlink_to(raw, target_is_directory=True)
    with pytest.raises(ValueError, match="unsafe"):
        cli.prepare(args, stages)
    args.name = "corrupt"
    (source / "d10" / "gate_0512.npz").write_bytes(b"changed")
    job = cli.prepare(args, stages)
    with pytest.raises(ValueError, match="changed result"):
        cli.execute(job, args)
    assert (job.out / "failure.json").is_file()
    assert not (job.out / "complete.json").exists()

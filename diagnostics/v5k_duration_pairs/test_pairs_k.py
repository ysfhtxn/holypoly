"""CPU synthetic matching, attribution and held-file pair probe checks."""

import sys
from types import SimpleNamespace

import experiment_k as cli
import k_bias
import k_pairs
import k_probe
import numpy as np
import pandas as pd
import pytest
from cohort import FILE, NT, read_json, sha
from g_metrics import ID
from i_signals import LAYERS


def fixture():
    """Three files, two raw ties per file, unpaired reads, a zero and failures."""
    sizes = [1200, 1200, 1198, 1198, 1259, 1257, 1316, 1317, 600, 30]
    lengths = [100, 150, 100, 150, 100, 150, 100, 150, 100, 0]
    rows = pd.DataFrame(
        {
            FILE: np.repeat(list("abc"), 10),
            NT: lengths * 3,
            "chunk_start_sample": 12,
            "chunk_end_sample": np.tile(sizes, 3) + 12,
            "sample_rate_hz": 5000.0,
            "quality_tier": "toy",
            "speed_reliability": "stable",
            "failure_reason": "",
            "model": "d4",
            "cap_nt": 150,
            "s_used": 12.0,
            "alpha": 0.9,
            "failure": False,
            "shared_status": "poly_present",
            "status": "poly_present",
            "early_status": "poly_present",
        },
        index=pd.Index([f"r{i}" for i in range(30)], name=ID),
    )
    rows["valid_frames"] = (rows.chunk_end_sample - rows.chunk_start_sample + 5) // 6
    rows["nt_per_unit"] = 6 / rows.s_used
    rows["gate_sum"] = rows.valid_frames * 0.8
    rows["predicted_nt"] = rows.gate_sum * rows.alpha * rows.nt_per_unit
    rows.loc[rows[NT] == 0, ["status", "early_status"]] = "zero_nt"
    rows.loc["r4", ["status", "shared_status", "failure", "failure_reason"]] = [
        "failure",
        "failure",
        True,
        "toy",
    ]
    rows["combined_nt"] = rows.predicted_nt.mask(rows.status.eq("zero_nt"), 0).mask(
        rows.failure
    )
    evidence = rows.copy()
    for field in k_pairs.RISK:
        evidence[field] = 1.0
    evidence.loc["r0", "move_anomaly"] = np.nan
    data, pairs = k_pairs.match(rows, 42)
    job = SimpleNamespace(
        refs={"d4": rows, "d10": rows.assign(model="d10", cap_nt=100)},
        plan=dict(train_median=12.0, training_seed=42),
        stages=cli.PRIORITIES,
        models=("d4",),
        evidence=evidence,
        candidates=data,
        pairs=pairs,
        matched=data.index[data.matched],
    )
    job.natural, job.probe_pairs = k_probe.panel(rows, pairs, False, 42)
    return job


def test_cli(monkeypatch):
    """Keep preflight the default and reject unsafe names and contradictory options."""
    common = ["--source", "prior", "--name", "new"]
    for mode in (*cli.MODES, *cli.PRIORITIES):
        monkeypatch.setattr(sys, "argv", ["k", mode, *common])
        args, stages = cli.options()
        assert not args.run and stages == cli.MODES.get(mode, (mode,))
    for args in (
        ["--source", ".."],
        ["--name", "../dst"],
        ["--smoke"],
        ["--run", "--dry-run"],
    ):
        monkeypatch.setattr(sys, "argv", ["k", "cpu", *common, *args])
        with pytest.raises(SystemExit):
            cli.options()


def test_match():
    """Enforce no reuse, exact matches first, file isolation and outcome blindness."""
    job = fixture()
    rows = job.refs["d4"]
    pairs = job.pairs
    assert len(pairs) == 12 and pairs.exact_raw.sum() == 6
    assert job.candidates.matched.sum() == 24 and len(job.candidates) == 27
    assert job.natural.index.is_unique and job.natural.index.isin(job.matched).all()
    a, b = k_pairs.sides(rows, pairs)
    assert a[FILE].equals(b[FILE]) and a.valid_frames.equals(b.valid_frames)
    assert a[NT].eq(100).all() and b[NT].eq(150).all()
    _, repeat = k_pairs.match(rows.assign(predicted_nt=999.0, gate_sum=0.0), 42)
    pd.testing.assert_frame_equal(pairs, repeat)
    small, smoke = k_probe.panel(rows, pairs, True, 42)
    assert len(small) == 12 and smoke.groupby(FILE).size().eq(2).all()
    assert smoke.index.isin(pairs.index).all()
    with pytest.raises(ValueError, match="grid"):
        k_pairs.match(rows.assign(valid_frames=1), 42)
    with pytest.raises(ValueError, match="no matched"):
        k_pairs.match(rows[rows[NT] == 100], 42)


def test_evidence():
    """Unknown move flags do not count as negatives and failed pairs stay visible."""
    job = fixture()
    speed = k_pairs.speed_tables(job)["p2_summary"]
    move = speed[
        (speed.metric == "move_anomaly") & (speed.cohort == "same_frame")
    ].iloc[0]
    assert move.n == 12 and move.used == 10 and move.tied == 10
    gate = k_pairs.gate_tables(job)["p1_summary"]
    assert gate.mean_delta.eq(0).all()
    assert gate[gate.cohort == "same_frame"].used.eq(11).all()


def test_attribution():
    """Check signed closure at a partial frame, identity speed, zero calls and drift."""
    rows = fixture().refs["d4"]
    out = k_bias.decompose(rows, 12.0)
    valid = out[~out.failure]
    assert valid.speed_nt.eq(0).all() and valid.frame_rounding_nt.gt(0).any()
    assert np.allclose(valid[k_bias.TERMS].sum(axis=1), valid.bias_nt)
    assert np.allclose(valid.bias_nt + valid.status_delta_nt, valid.combined_bias_nt)
    assert valid.loc[valid[NT] == 0, "combined_bias_nt"].eq(0).all()
    assert out.loc["r4", k_bias.TERMS].isna().all()
    with pytest.raises(ValueError, match="close"):
        k_bias.decompose(rows.assign(predicted_nt=0.0), 12.0)


def features(job):
    """Return a length-associated feature and a pure sample-count negative control."""
    x = np.zeros((len(job.natural), len(LAYERS), 3))
    x[:, 0, 0] = job.natural[NT].to_numpy()
    x[:, LAYERS.index(8), 0] = job.natural.chunk_end_sample.to_numpy()
    return x


def test_probe():
    """Cancel pure time, check label swapping and exclude failed pairs from fitting."""
    job = fixture()
    rows, pairs = job.natural, job.probe_pairs
    x = features(job)
    tables = k_probe.compare(rows, pairs, x, 42)
    summary = tables["p3_summary"]
    assert summary.loc[summary.method.eq("T01"), "pair_score"].eq(1).all()
    controls = summary[summary.method.isin(["frames", "T08"])]
    assert controls.pair_score.eq(0.5).all() and controls.permutation_p.eq(1).all()
    assert (summary.max_stat_p >= summary.permutation_p).all()
    for fold in tables["p3_folds"].itertuples():
        assert fold.held_file not in fold.fit_files.split(",")
    data = tables["p3_reads"]
    assert data.loc[data.failed_pair, "credit"].isna().all()
    # Swap only the signals of one exact pair. Its margin must flip sign.
    pair = pairs[pairs.exact_raw].iloc[0]
    ix = rows.index.get_indexer([pair.id100, pair.id150])
    x[ix] = x[ix[::-1]]
    flipped = k_probe.compare(rows, pairs, x, 42)["p3_reads"]
    used = (data.method == "T01") & (data.pair_id == pair.pair_id)
    assert np.allclose(data.loc[used, "margin"], -flipped.loc[used, "margin"])
    other = (
        (data[FILE] == pair[FILE]) & ~data.failed_pair & (data.pair_id != pair.pair_id)
    )
    assert np.allclose(data.loc[other, "margin"], flipped.loc[other, "margin"])


def test_all(monkeypatch, tmp_path):
    """Publish all six tables with a synthetic feature provider and check receipts."""
    job = fixture()
    job.root = job.source = tmp_path
    (tmp_path / "complete.json").write_text("{}")
    job.source_hash = "toy"
    job.out = tmp_path / "new"
    job.started = cli.utc()
    job.head = job.endpoints = {}
    args = SimpleNamespace(config=cli.HERE / "run.sh", smoke=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    with pytest.raises(ValueError, match="one physical"):
        cli.execute(job, args)
    assert not job.out.exists()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(cli, "signals", lambda job: None)
    monkeypatch.setattr(cli, "extract", lambda job, raw, device: features(job))
    monkeypatch.setattr(cli, "setup", lambda *args: None)
    cli.execute(job, args)
    done = read_json(job.out / "complete.json")
    assert all(sha(job.out / item) == digest for item, digest in done["sha256"].items())
    for s in cli.PRIORITIES:
        assert (job.out / f"{s}_summary.tsv").is_file()
    frame = pd.read_csv(job.out / "p4_reads.tsv", sep="\t")
    assert frame.loc[frame.failure, "estimate_nt"].isna().all()
    assert len(frame) == 120 and not frame.gained.any() and not frame.lost.any()
    with pytest.raises(FileExistsError):
        cli.execute(job, args)

"""CPU-only synthetic checks of V5-G, including its V5-E/F replay anchors."""

import sys
from types import SimpleNamespace

import experiment_g as cli
import g_metrics as metrics
import g_replay as replay
import numpy as np
import pandas as pd
import pytest
import test_saturation_f as previous
import torch
from cohort import read_json, sha

from tests.isolated.helpers import tiny_v5_basecaller


def test_options(monkeypatch):
    """Preflight by default, require run names, reject conflicting modes."""
    argv = ["run", "all", "--name", "new", "--source", "parent"]
    for stage in ("all", *cli.PRIORITIES):
        monkeypatch.setattr(sys, "argv", ["run", stage, *argv[2:]])
        args, stages = cli.options()
        assert not args.run and (stage == "all" or stages == (stage,))
    for extra in (["--name", ".."], ["--source", "../x"], ["--dry-run", "--run"]):
        monkeypatch.setattr(sys, "argv", argv + extra)
        with pytest.raises(SystemExit):
            cli.options()


def test_edit_geometry():
    """Only the selected span changes. Unsupported inputs remain unscored fillers."""
    ref = pd.DataFrame(
        dict(
            chunk_start_sample=[1500, 1700],
            chunk_end_sample=[2415, 2615],
            matching_spans=["[[1520,2410]]", "[[1720,2610]]"],
            position=[8, 9],
        )
    )
    donors = pd.DataFrame(
        dict(head_start_sample=[700, 800], p3_reason=["", "unavailable"])
    )
    rows = metrics.design(ref, donors, 1800)
    x = np.tile(np.arange(1800, dtype=np.float32), (2, 1))
    heads = np.ones((2, metrics.SIZE), np.float32) * -2
    source = [np.full(890, -3), None]
    for mode in metrics.MODES + metrics.ORDER:
        edited, bounds = metrics.edits(rows, x, heads, source, mode, 11)
        a, b, reason = bounds[0]
        assert not reason and np.array_equal(x[0, :a], edited[0, :a])
        assert np.array_equal(x[0, b:], edited[0, b:])
        assert not np.array_equal(x[0, a:b], edited[0, a:b])
        if mode in metrics.ORDER:
            assert np.array_equal(np.sort(x[0]), np.sort(edited[0]))
            assert np.array_equal(
                metrics.edits(rows, x, heads, source, mode, 11)[0], edited
            )
        else:
            assert bounds[1][-1] == "unavailable" and np.array_equal(x[1], edited[1])
    for side in metrics.LAYOUTS:
        y, n, left = metrics.flank(rows, x, heads, 576, side)
        assert n.tolist() == [1491, 915]
        assert np.array_equal(y[0, left : left + 915], x[0, :915])
        assert (y[0, :1491] == -2).sum() == 576
    donors.loc[0, "head_start_sample"] = 0
    assert not metrics.design(ref, donors, 1800).continuous_ok.any()
    donors.loc[0, "head_start_sample"] = 1000
    with pytest.raises(ValueError, match="donor"):
        metrics.design(ref, donors, 1800)


def test_mass_and_patch():
    """Allocate fractions of partial frames and keep suffix patch off padding."""
    pair = np.ones(3), np.ones(3)
    assert metrics.mass(pair, 1, 13, 3, 13) == 2.5
    assert metrics.mass(pair, 1, 13, 0, 3) == 0.5
    x = torch.arange(220, dtype=torch.float32).reshape(1, 220, 1)
    z = torch.full_like(x, -1)
    for side in ("prefix", "suffix"):
        p = replay.patch_tensor(x, z, np.array([60]), np.array([31]), side)
        if side == "prefix":
            assert torch.equal(p[:, :5], x[:, :5]) and (p[:, 5:] == -1).all()
        else:
            assert torch.equal(p[:, 197:208], x[:, 5:16])
            assert (p[:, :197] == -1).all() and (p[:, 208:] == -1).all()


def tiny():
    """Expose four independently hookable blocks with no training."""
    model = tiny_v5_basecaller()
    model.encoder.transformer_encoder = torch.nn.Sequential(
        *(torch.nn.Identity() for _ in range(4))
    )
    return model


def test_all(tmp_path, monkeypatch):
    """Replay synthetic signals with a new upstream region and verify receipts."""
    monkeypatch.setattr(previous, "tiny", tiny)
    job = previous.tiny_job(tmp_path, monkeypatch)
    job.e = dict(sources={})
    job.models = ("d4",)
    center = job.center.xs(("d4", 8), level=("model", "copies"))
    job.center = center.assign(cut_sample=center.donor_end_sample + 1500)
    with np.load(tmp_path / "cache" / "cache.npz") as arr:
        raw = arr["signal"]
    path = tmp_path / "cache" / "upstream.npz"
    rng = np.random.default_rng(45)
    np.savez(
        path,
        signal=np.r_[
            rng.normal(size=1500), raw[:1199], rng.normal(size=1500), raw[1199:]
        ].astype(np.float32),
        offsets=[0, 2699, 5399],
        read_ids=["x", "y"],
    )
    job.entries = [dict(name=path.name, sha256=sha(path), path="toy", count=2)]
    frame = job.panel.assign(
        chunk_start_sample=1500,
        chunk_end_sample=[2699, 2700],
        matching_spans=["[[1500,2699]]", "[[1500,2700]]"],
        position=[0, 1],
    )
    donors = frame.assign(head_start_sample=800, p3_reason=["", "short_interior"])
    job.panel = metrics.design(frame, donors, 3600)
    job.audit = frame.assign(
        has_platform=[True, False],
        platform_samples=[1199, 0],
        matching_spans=["[[1500,2699]]", "[]"],
        s_used=12.0,
        open_nt=100.0,
        failure=[False, True],
        zero=False,
        predicted_abs_nt=abs(frame.predicted_nt - 150),
    )
    args = SimpleNamespace(config=path, smoke=True)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(cli, "setup", lambda *args: torch.device("cpu"))
    cli.execute(job, args)
    receipt = read_json(job.out / "complete.json")
    for key, value in receipt["sha256"].items():
        assert sha(job.out / key) == value

    def read(key):
        """Load generated synthetic results."""
        return pd.read_csv(job.out / f"{key}.tsv", sep="\t")

    assert read("p0_summary").used.eq(1).all()
    assert len(read("p1_reads")) == 6
    summary = read("p2_summary")
    assert summary.used.eq(1).all()
    # The fixture's D4 speed is 12 raw samples/nt, independent of encoder stride.
    rows = read("p2_reads")
    assert rows.loc[~rows.supported, ["added_nt", "response"]].isna().all().all()
    for data in (rows[rows.supported], summary):
        expected_nt = data.added_samples / 12.0
        assert set(expected_nt) == {24.0, 48.0}
        assert np.allclose(data.added_nt, expected_nt)
        assert np.allclose(data.response, data.delta_nt / expected_nt)
    assert len(read("p3_ranked")) == 256
    assert len(read("p4_reads")) == 20
    assert read("p5_summary").used.eq(1).all()
    assert read("p5_reads").platform_nt.isna().sum() == 1
    with pytest.raises(FileExistsError):
        cli.execute(job, args)

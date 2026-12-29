"""Synthetic paired signal and archive checks for all six V5-H stages."""

import sys
from types import SimpleNamespace

import experiment_h as cli
import g_metrics
import g_replay
import h_audit
import h_replay
import numpy as np
import pandas as pd
import pytest
import test_saturation_f as previous
import torch
from cohort import read_json, sha
from timing import METHODS

from tests.isolated.helpers import tiny_v5_basecaller


def test_options(monkeypatch):
    """Require safe run names and keep preflight the default."""
    args = ["--source", "prior", "--name", "new"]
    for stage in ("all", "cpu", *cli.PRIORITIES):
        monkeypatch.setattr(sys, "argv", ["h", stage, *args])
        opt, parts = cli.options()
        assert not opt.run
        if stage == "cpu":
            assert parts == ("p4", "p5")
        elif stage != "all":
            assert parts == (stage,)
    for more in (
        ["--name", ".."],
        ["--source", "../old"],
        ["--smoke"],
        ["--run", "--dry-run"],
    ):
        monkeypatch.setattr(sys, "argv", ["h", "cpu", *args, *more])
        with pytest.raises(SystemExit):
            cli.options()


def test_pairs():
    """Preserve the two fixed donors, phase, order and unsupported fillers."""
    x = np.arange(2 * 2500, dtype=np.float32).reshape(2, -1)
    rows = pd.DataFrame(
        dict(
            samples=[1253, 1200],
            supported=[True, False],
            left=12,
            right=1188,
            span=1176,
        )
    )
    heads = -1 - x[:, :576]
    for frames in (96, 232, 384):
        a, b, n = h_replay.fixed_inputs(rows, x, heads, frames)
        end = frames * 6
        assert n.tolist() == [end, 1200]
        assert np.array_equal(a[0, :end], np.resize(x[0, 312:888], end))
        assert np.array_equal(b[0, :end], np.resize(heads[0], end))
        assert not a[0, end:].any() and not b[0, end:].any()
        assert np.array_equal(a[1], x[1]) and np.array_equal(b[1], x[1])
    for left in range(0, 577, 144):
        y, n, k = g_metrics.flank(rows, x, heads, 576, left)
        assert n.tolist() == [1829, 1200] and k == left
        assert np.array_equal(y[0, k : k + 1253], x[0, :1253])
        assert np.array_equal(np.r_[y[0, :k], y[0, k + 1253 : n[0]]], heads[0])
    with pytest.raises(ValueError, match="phase"):
        g_metrics.flank(rows, x, heads, 576, 1)


def test_groups():
    """Every union must contain exactly its listed, non-overlapping blocks."""
    masks = h_replay.design(9)["groups"]
    assert (
        masks == h_replay.design(9)["groups"] and masks != h_replay.design(10)["groups"]
    )
    for rep in range(3):
        blocks = [masks[f"r{rep}_{j}"] for j in range(8)]
        assert sorted(sum(blocks, [])) == list(range(128))
    for key, channels in masks.items():
        rep, code = key.split("_")
        assert channels == sum([masks[rep + "_" + d] for d in code], [])
        assert len(set(channels)) == len(channels) == 16 * len(code)


def test_timing():
    """Distinguish an alpha rescue, an open ceiling limit, a fallback and a failure."""
    frame = pd.DataFrame(
        {k: 0 for k in h_audit.KEYS}, index=pd.Index(list("abcd"), name="read_id")
    )
    frame = frame.assign(
        nominal_length_nt=150,
        focus=[True, True, False, False],
        alpha=0.9,
        predicted_nt=[135.0, 108.0, 135.0, 135.0],
        gate_sum=[300, 240, 300, 300],
        s_local=12.0,
        s_used=12.0,
        valid_frames=[300, 240, 300, 300],
        chunk_end_sample=[1799, 1440, 1800, 1800],
        candidate_nt=[1799 / 12, 120.0, 150.0, 150.0],
        failure=[False, False, False, True],
        platform_samples=0,
        has_platform=False,
    )
    cases = frame.assign(
        **{k: False for k in h_audit.RISK},
        group="test",
        sample_rate_hz=5000,
        head_fallback=[False, False, True, False],
        platform_coverage=0.0,
        platform_gap_ms=0.0,
        **{"s_" + k: 12.0 for k in METHODS},
    )
    out = h_audit.timing(frame, cases, dict(s_local_clamp=[4.0, 60.0]))
    a = out["p4_reads"]
    assert a.cohort.tolist() == ["in_band", "still_short", "other_150", "failure"]
    assert a.usable_methods.tolist() == [6, 6, 4, 0]
    assert a.always_limited.tolist() == [False, True, False, False]
    assert a.raw_gap_ms.iloc[1] == 48
    assert a.rounding_nt.iloc[0] == pytest.approx(1 / 12)
    g = out["p4_grid"]
    assert len(g) == 48 and g.platform_nt.isna().all()
    assert g.loc[~g.usable, "fixed_nt"].isna().all()


def test_status(tmp_path, monkeypatch):
    """Preserve zero labels and failures, including conflicting shared/early calls."""
    frame = pd.DataFrame(
        {k: 0 for k in h_audit.KEYS}, index=pd.Index(list("abc"), name="read_id")
    )
    frame = frame.assign(
        nominal_length_nt=[0, 20, 20],
        predicted_nt=[45.0, 20.0, 21.0],
        shared_status=["zero_nt", "poly_present", "failure"],
        label_status=["zero_nt", "poly_present", "poly_present"],
        failure=[False, False, True],
        failure_reason=["", "", "failed"],
        gate_fraction=1.0,
    )
    ref = frame.assign(
        early_status="zero_nt",
        status=["zero_nt", "zero_nt", "failure"],
        combined_nt=[0, 0, np.nan],
    )
    tables = h_audit.consistency(frame, ref)
    rows = tables["p5_reads"]
    assert rows.shared_zero_gt10.tolist() == [True, False, False]
    assert rows.gained.tolist() == [True, False, False]
    assert rows.lost.tolist() == [False, True, False]
    assert rows.raw_band.tolist() == ["gt10", "gt10", "failure"]
    with pytest.raises(ValueError, match="combined length"):
        h_audit.consistency(frame, ref.assign(combined_nt=0))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    job = SimpleNamespace(
        started=cli.utc(),
        models=(),
        out=tmp_path / "cpu",
        stages=("p5",),
        source=tmp_path,
        source_hash="toy",
        meta={"seed": 7, "focus_n": 0},
        plan={},
        head={},
        endpoints={},
        tables=tables,
    )
    cli.execute(job, SimpleNamespace(config=cli.HERE / "run.sh", smoke=False))
    assert read_json(job.out / "complete.json")["stages"] == ["p5"]
    assert not (job.out / "cache").exists()


def tiny():
    """Use 18 independent hookable blocks with a small deterministic context effect."""

    class Context(torch.nn.Module):
        def forward(self, x):
            """Allow suffix edits to affect earlier tokens."""
            return x + 0.025 * x.mean(1, keepdim=True)

    model = tiny_v5_basecaller()
    model.encoder.transformer_encoder = torch.nn.Sequential(
        *(Context() for _ in range(18))
    )
    return model


def test_replay(tmp_path, monkeypatch):
    """Replay fresh V5-G controls then match them during a CPU-only H sweep."""
    monkeypatch.setattr(previous, "tiny", tiny)
    job = previous.tiny_job(tmp_path, monkeypatch)
    job.started = cli.utc()
    job.models = ("d4",)
    center = job.center.xs(("d4", 8), level=("model", "copies"))
    job.center = center.assign(cut_sample=center.donor_end_sample + 1500)
    with np.load(tmp_path / "cache" / "cache.npz") as arr:
        signal = arr["signal"]
    rng = np.random.default_rng(55)
    path = tmp_path / "cache" / "heads.npz"
    np.savez(
        path,
        signal=np.r_[
            rng.normal(size=1500), signal[:1199], rng.normal(size=1500), signal[1199:]
        ].astype(np.float32),
        offsets=[0, 2699, 5399],
        read_ids=["x", "y"],
    )
    job.entries = [dict(name=path.name, sha256=sha(path), path="toy", count=2)]
    panel = job.panel.assign(
        chunk_start_sample=1500,
        chunk_end_sample=[2699, 2700],
        matching_spans=["[[1500,2699]]", "[[1500,2700]]"],
        position=[0, 1],
    )
    donors = panel.assign(head_start_sample=800, p3_reason=["", "short_interior"])
    job.panel = g_metrics.design(panel, donors, 3600)
    job.stages = ("p2", "p4")
    prior = g_replay.replay(job, torch.device("cpu"))
    job.flanks = prior["p2_reads"].set_index(["read_id", "added_samples", "arm"])
    job.layers = prior["p4_reads"].set_index(["read_id", "layer", "arm"])
    job.tables = {}
    job.stages = ("p0", "p1", "p2", "p3")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(cli, "setup", lambda *args: torch.device("cpu"))
    args = SimpleNamespace(config=path, smoke=True)
    cli.execute(job, args)
    receipt = read_json(job.out / "complete.json")
    for name, digest in receipt["sha256"].items():
        assert sha(job.out / name) == digest

    def read(key):
        """Load a synthetic outcome table."""
        return pd.read_csv(job.out / f"{key}.tsv", sep="\t")

    assert read("p0_summary").used.eq(1).all()
    assert len(read("p0_curve")) == 22
    p1 = read("p1_reads")
    ok = p1[p1.supported]
    assert np.allclose(ok.added_nt, ok.added_samples / 12)
    assert np.allclose(ok.response, ok.delta_nt / ok.added_nt)
    pairs = read("p1_pairs")
    assert len(pairs) == 6 and np.allclose(
        pairs.right_minus_left_nt,
        pairs.retained_gap_nt + pairs.background_gap_nt,
        atol=0.01,
    )
    p2 = read("p2_reads")
    assert len(p2) == 60 and p2.layer.nunique() == 15
    assert np.allclose(
        p2.delta_nt,
        p2.prefix_restored_nt + p2.inserted_delta_nt + p2.suffix_delta_nt,
        atol=0.01,
    )
    p3 = read("p3_by_size")
    assert p3.channels.tolist() == [16, 32, 64, 96, 112] and p3.used.eq(2).all()
    assert p3.interaction_nt.iloc[0] == 0.0
    with pytest.raises(FileExistsError):
        cli.execute(job, args)

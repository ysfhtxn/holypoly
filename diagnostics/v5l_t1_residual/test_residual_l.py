"""Synthetic checks for V5-L read, pair, residual and segment diagnostics."""

import sys
from types import SimpleNamespace

import experiment_l as cli
import i_signals
import j_probes
import l_pairs
import l_regression as reg
import l_segments
import numpy as np
import pandas as pd
import pytest
import test_pairs_k as previous
import test_response_h as previous_h
import test_saturation_f as previous_f
import torch
from cohort import FILE, NT, read_json, sha
from j_folds import STRICT


def fixture():
    """Make archived speed evidence and nonconstant synthetic feature channels."""
    job = previous.fixture()
    job.scores = job.refs["d4"].copy()
    rng = np.random.default_rng(19)
    for key in reg.SPEEDS[1:]:
        job.scores[key] = rng.uniform(10.0, 15.0, len(job.scores))
    job.early = rng.normal(size=(len(job.scores), 6))
    job.pairs = l_pairs.annotate(job.scores, job.pairs)
    job.probe_pairs = job.pairs
    job.anchor = l_pairs.probe(job, "p2", job.scores, job.pairs, {"T01": job.early})[
        "p2_reads"
    ]
    job.anchor = job.anchor[job.anchor.method == "T01"].reset_index(drop=True)
    return job


def test_cli(monkeypatch):
    """Default to preflight, reject path components and accidental GPU requests."""
    common = ["--source", "k", "--name", "new"]
    for mode in (*cli.MODES, *cli.PRIORITIES):
        monkeypatch.setattr(sys, "argv", ["l", mode, *common])
        args, parts = cli.options()
        assert not args.run and parts == cli.MODES.get(mode, (mode,))
    for extra in (
        ["--name", "a/.."],
        ["--source", ".."],
        ["--smoke"],
        ["--run", "--dry-run"],
    ):
        monkeypatch.setattr(sys, "argv", ["l", "cpu", *common, *extra])
        with pytest.raises(SystemExit):
            cli.options()


def test_speed_balance():
    """Use symmetric speed ratios and keep failed pairs out of the score."""
    job = fixture()
    row = job.pairs.iloc[0]
    x = job.scores.copy()
    x.loc[[row.id100, row.id150], "s_used"] = [10.0, 10.9]
    x.loc[[row.id100, row.id150], "s_nearest2"] = [13.0, 10.0]
    job.pairs = l_pairs.annotate(x, job.pairs)
    data = l_pairs.matching(job)["p1_reads"]
    assert data.used_10pct.iloc[0] and not data.both_10pct.iloc[0]
    assert data.loc[data.failed_pair, ["T01", "speed", "native"]].isna().all().all()
    x.loc[[row.id100, row.id150], "s_used"] = [10.9, 10.0]
    assert l_pairs.annotate(x, job.pairs).s_used_ratio.iloc[0] == pytest.approx(1.09)


def test_speed_projection():
    """Information entirely explained by measured speed disappears after projection."""
    job = fixture()
    x = np.log(job.scores.s_nearest2.to_numpy())[:, None]
    result = l_pairs.probe(job, "p2", job.scores, job.pairs, {"T01": x})
    data = result["p2_summary"]
    assert data.loc[data.method == "T01_adjusted", "pair_score"].eq(0.5).all()
    assert (data.max_stat_p >= data.permutation_p).all()
    for row in result["p2_folds"].itertuples():
        assert row.held_file not in row.fit_files.split(",")
    for region in ("start", "middle", "end"):
        out = l_pairs.probe(
            job, "p3", job.scores, job.pairs, {"T01": job.early, region: x}
        )
        group = out["p3_summary"]
        assert (
            group.loc[group.method == region + "_adjusted", "pair_score"].eq(0.5).all()
        )


def test_split_and_leakage():
    """Check excluded reads cannot alter a held prediction."""
    job = fixture()
    rows = job.scores
    for protocol in (reg.CAP, STRICT):
        for fit, held, info in reg.split(rows, protocol):
            assert not (fit & held).any()
            assert rows.loc[fit, NT].gt(0).all() and rows.loc[held, NT].gt(0).all()
            assert not rows.loc[fit, "failure"].any()
            assert info["held_file"] not in info["fit_files"].split(",")
            if protocol == STRICT:
                assert info["held_length_nt"] not in rows.loc[fit, NT].values
            else:
                assert rows.loc[fit, NT].le(100).all()
    first, _ = reg.predictions(job, "d4", reg.CAP)
    changed = (rows[NT].gt(100) | rows[FILE].eq("a")) & (rows.index != "r1")
    job.refs["d4"].loc[changed, "predicted_nt"] += 1000
    job.early[changed] *= 100.0
    second, _ = reg.predictions(job, "d4", reg.CAP)
    focus = first.read_id == "r1"
    assert np.allclose(
        first.loc[focus, "estimate_nt"], second.loc[focus, "estimate_nt"]
    )
    assert first.loc[first.failure, "estimate_nt"].isna().all()


def test_pooling():
    """Keep odd valid token counts, ignore padding and recover the whole T1 mean."""
    tensor = torch.tensor(
        [[1.0, 2.0, 3.0, 4.0, 5.0, 9.0, 900.0], [1.0, 1.0, 3.0, 4.0, 5.0, 600.0, 700.0]]
    )[:, :, None]
    out = l_segments.pool(tensor, [11, 10])
    assert out["start"].ravel().tolist() == [1.5, 1.0]
    assert out["middle"].ravel().tolist() == [3.5, 2.0]
    assert out["end"].ravel().tolist() == [7.0, 4.5]
    assert np.allclose(out["T01"].ravel(), [4.0, 2.8])
    with pytest.raises(ValueError, match="grid"):
        l_segments.pool(tensor, [4, 5])


def test_native_replay(tmp_path, monkeypatch):
    """Exercise a synthetic 18-layer checkpoint and verify the pooled T1 anchor."""
    monkeypatch.setattr(previous_f, "tiny", previous_h.tiny)
    job = previous_f.tiny_job(tmp_path, monkeypatch)
    job.natural = job.scores = job.panel
    job.scan = i_signals.selection(SimpleNamespace(natural=job.natural))
    job.plan["batch"] = 2
    job.probe_pairs = None
    device = torch.device("cpu")
    raw = i_signals.signals(job)
    job.early = j_probes.extract(job, raw, device)[:, 0, :].astype(float)
    monkeypatch.setattr(l_segments, "probe", lambda *args: {})
    data = l_segments.segments(job, raw, device)["p3_replay"]
    assert data.relative_l2.max() < 1e-6
    job.early += 100
    with pytest.raises(ValueError, match="drift"):
        l_segments.segments(job, raw, device)


def test_cpu(tmp_path, monkeypatch):
    """Verify end-to-end table publication, alignment and failure records."""
    job = fixture()
    job.root = job.source = tmp_path
    (tmp_path / "complete.json").write_text("{}")
    path = tmp_path / "early_features.npz"
    np.savez(path, read_ids=job.scores.index.to_numpy(str), transformer_1=job.early)
    job.early_source = (tmp_path, dict(sha256={path.name: sha(path)}))
    job.source_hash = "toy"
    job.out = tmp_path / "analysis"
    job.started = cli.utc()
    job.head = job.endpoints = {}
    job.models = ()
    job.stages = cli.CPU
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    args = SimpleNamespace(config=cli.HERE / "run.sh", smoke=False)
    cli.execute(job, args)
    done = read_json(job.out / "complete.json")
    assert all(sha(job.out / k) == v for k, v in done["sha256"].items())
    for s in cli.CPU:
        assert (job.out / f"{s}_summary.tsv").is_file()
    data = pd.read_csv(job.out / "p5_vs_timing.tsv", sep="\t")
    ctrl = data[data.method.eq("timing_nearest")]
    assert len(ctrl) > 0 and ctrl.gained.eq(0).all() and ctrl.lost.eq(0).all()
    assert set(data.model) == {"d4", "d10"}
    with pytest.raises(FileExistsError):
        cli.execute(job, args)

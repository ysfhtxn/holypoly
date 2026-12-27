"""Stage V synthetic tests. No external signals, weights or GPU are needed."""

import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import transition_layers as layers
import transition_pairs as pairs
import transition_replay as replay
import transition_study as cli
from duration_replay import design
from duration_tables import scores
from insertions import observe
from test_duration import fixture_tables
from test_gate_window import tiny


def test_preflight(monkeypatch):
    """Default to preflight and reject ambiguous or unsafe requests."""
    cmd = ["transition_study.py", "all", "--name", "current", "--source", "old"]
    monkeypatch.setattr(sys, "argv", cmd)
    assert not cli.options().run
    for bad in (
        ["--name", ".."],
        ["--source", "../../old"],
        ["--run", "--dry-run"],
        ["--ru"],
    ):
        monkeypatch.setattr(sys, "argv", cmd + bad)
        with pytest.raises(SystemExit):
            cli.options()


def test_matching(tmp_path):
    """Check same frames, matched nt, exact duration and unmatched support."""
    full, base, head = fixture_tables()
    full["sample_rate_hz"] = [5000] * 5 + [4000]
    full["samples"] = [1800, 1800, 1800, 2100, 2400, 1800]
    full["chunk_end_sample"] = full.chunk_start_sample + full.samples
    full["valid_frames"] = full.samples // 6
    full["s_local"] = [12.0, 12.0, 15.0, 14.0, 10.0, 12.0]
    full["candidate_equivalent_nt"] = full.samples / full.s_local
    # Keep synthetic Gate sums within the shorter valid spans.
    full.loc["b", "c2_gate_frames"] = 290
    full.loc["c", "c2_gate_frames"] = 270
    for name in ("c2", "c5"):
        full[name + "_nt"] = (
            full[name + "_gate_frames"] * 6 / full.s_local * (2 if name == "c5" else 1)
        )
        base.loc[base.model.eq(name), "predicted_nt"] = full[name + "_nt"].to_numpy()
    a = pairs.frame_pairs(full)
    b = pairs.zero_pairs(full)
    assert set(a.match) == {"same_frames", "same_equivalent"}
    assert a[a.match == "same_equivalent"].right_id.tolist() == ["d"]
    assert b.right_id.tolist() == ["b"]
    job = SimpleNamespace(
        stages=cli.CPU,
        full=full,
        scores=scores(full, base, head),
        frame_pairs=a,
        zero_pairs=b,
        out=tmp_path,
    )
    pairs.audits(job)
    summary = pd.read_csv(tmp_path / "p5_summary.tsv", sep="\t")
    assert summary.delta_raw_ms.eq(0).all() and summary.n.eq(1).all()
    assert not pd.read_csv(tmp_path / "p5_reads.tsv", sep="\t").matched.all()
    with pytest.raises(ValueError, match="reused"):
        pairs.compare(job.scores, pd.concat([b, b]))


def example():
    """Use three partial tails spanning insertion, deletion and mixed cases."""
    n = np.array([959, 1901, 2981])
    panel = pd.DataFrame(
        dict(
            nominal_length_nt=[80, 100, 150],
            valid_frames=(n + 5) // 6,
            chunk_start_sample=600,
            chunk_end_sample=n + 600,
            original_samples=n,
            matching_spans=[f"[[600,{k + 600}]]" for k in n],
            s_local=12.0,
            nt_per_unit=0.5,
            sample_rate_hz=5000.0,
            head_start_sample=0,
        ),
        index=pd.Index(["a", "b", "c"], name="read_id"),
    )
    width = 9000
    rng = np.random.default_rng(42)
    x = np.zeros((len(n), width), dtype=np.float32)
    for i, k in enumerate(n):
        x[i, :k] = rng.normal(size=k)
    head = rng.normal(2, 3, (len(n), 576)).astype("float32")
    return panel, design(panel, width), x, head


def test_resize():
    """Require prefix/suffix identity when going from each point to the next."""
    panel, spec, x, _ = example()
    rows = panel.join(spec)
    before = x.copy()
    previous = None
    for target in replay.TARGETS:
        y, n, cut = replay.resize(rows, x, target)
        assert (cut % 12 == 0).all()
        assert np.array_equal(n % 12, rows.original_samples % 12)
        assert ((n + 5) // 6 == target - (rows.valid_frames % 2)).all()
        for i, k in enumerate(n):
            assert not y[i, k:].any()
            if previous:
                old, m, c = previous
                j = c[i]
                assert np.array_equal(old[i, :j], y[i, :j])
                assert np.array_equal(old[i, j : m[i]], y[i, j + k - m[i] : k])
        previous = y, n, cut
    assert np.array_equal(before, x)


def test_spectrum():
    """Isolate means, variances, normalized spectra and phase in the edited window."""
    _, _, x, head = example()
    a = x[:, : replay.SIZE].astype(float)
    b = head[:, : replay.SIZE].astype(float)
    changes = replay.treatments(a, b)
    for key, val in changes.items():
        use_mean = key in ("mean", "mean_variance", "background")
        use_var = key in ("variance", "mean_variance", "background")
        assert np.allclose(val.mean(1), (b if use_mean else a).mean(1))
        assert np.allclose(val.std(1), (b if use_var else a).std(1))

    def power(samples):
        """Remove mean and scale before comparing Fourier magnitude."""
        z = (samples - samples.mean(1, keepdims=True)) / samples.std(1, keepdims=True)
        return np.abs(np.fft.rfft(z, axis=1))

    assert np.allclose(power(changes["spectrum"]), power(b))
    assert np.allclose(power(changes["phase"]), power(a))
    with pytest.raises(ValueError, match="constant"):
        replay.treatments(a, np.zeros_like(b))


def test_alignment():
    """Copy just the retained short sequence, leaving long input padding intact."""
    old = torch.arange(9).reshape(1, 9, 1)
    new = old + 10
    patched = layers.splice(old, new, np.array([4]), np.array([9]), 4, 2)
    assert patched.flatten().tolist() == [0, 1, 12, 13, 2, 3, 4, 17, 18]
    with pytest.raises(ValueError, match="grid"):
        layers.splice(old, new, np.array([3]), np.array([9]), 4, 2)


def test_crossings():
    """A read may temporarily return to its analytic template."""
    frame = pd.DataFrame(
        dict(
            model="c2",
            read_id="a",
            nominal_length_nt=150,
            target=replay.TARGETS,
            valid_frames=np.array(replay.TARGETS) - 1,
            close_1nt=True,
        )
    )
    frame.loc[[1, 2, 29, 30], "close_1nt"] = False
    r = replay.departures(frame).iloc[0]
    assert r.first_gap_gt1_frame == 209 and r.sustained_gap_gt1_frame == 489
    assert r.reentries == 1


@torch.no_grad()
def test_all_edits(monkeypatch, tmp_path):
    """Run the four replay stages against an untrained tiny Bonito v5 on CPU."""
    panel, spec, x, head = example()
    speed = torch.full((len(panel),), 12.0)
    net = tiny(15)
    n = panel.original_samples.to_numpy()
    base = observe(net, x, n, speed)
    full = panel.assign(
        c2_nt=base.values,
        c2_status=base.calls,
        c2_gate_frames=[g.sum() for g, _ in base.frames],
    )
    y = x.copy()
    for i, k in enumerate(spec.target):
        y[i, k : k + replay.SIZE] = head[i, : replay.SIZE]
    ref = observe(net, y, n, speed)
    background = (
        panel.reset_index()
        .assign(
            model="c2",
            predicted_nt=ref.values,
            new_status=ref.calls,
            edit_start_sample=spec.target.to_numpy() + 600,
        )
        .set_index(["model", "read_id"])
    )
    plan = dict(batch=len(n), settings=dict(chunk_size_samples=x.shape[1]))
    job = SimpleNamespace(
        out=tmp_path,
        stages=cli.GPU,
        full=full,
        panel=panel,
        design=spec,
        plan=plan,
        src=tmp_path,
        entries=[],
        arms=(("c2", "tuned"),),
        background=background,
    )
    monkeypatch.setattr(replay, "inputs", lambda *args: (x, head))
    monkeypatch.setattr(replay, "restore", lambda *args: net)
    replay.verify_grid(job)
    replay.replay(job, "cpu")
    one, two, three, four = [
        pd.read_csv(tmp_path / f"p{i}_reads.tsv", sep="\t") for i in range(1, 5)
    ]
    assert len(one) == 31 * len(n) and one.step_response.isna().sum() == len(n)
    assert len(two) == 15 * len(n)
    assert two.groupby(["read_id", "target"]).native_nt.nunique().eq(1).all()
    assert set(three.layer) == {"unpatched", *layers.stages(net)}
    assert three[three.layer.eq("block_4")].residual_abs_nt.max() < 0.001
    assert np.allclose(
        three.length_change_nt, three.inserted_change_nt + three.restored_nt, atol=0.001
    )
    assert len(four) == len(replay.SPECTRAL) * len(n)
    assert np.array_equal(observe(net, x, n, speed).values, base.values)

"""Synthetic CPU checks for the stage VII profiles and calibration protocol."""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import gate_profiles as gate
import numpy as np
import pandas as pd
import pytest
import readout_metrics as scores
import readout_study as cli
import torch
from insertions import observe
from test_gate_window import tiny
from test_transition import example
from transition_replay import resize


def test_options(monkeypatch):
    """Reject overwrites through unsafe names and incompatible execution requests."""
    cmd = ["readout_study.py", "all", "--name", "test", "--source", "source"]
    for stage in (*cli.PRIORITIES, "all", "natural", "long"):
        monkeypatch.setattr(sys, "argv", [cmd[0], stage, *cmd[2:]])
        assert not cli.options().run
    for invalid in (
        ["--name", ".."],
        ["--source", "/foo"],
        ["--run", "--dry-run"],
        ["--smoke", "--full-validation"],
    ):
        monkeypatch.setattr(sys, "argv", cmd + invalid)
        with pytest.raises(SystemExit):
            cli.options()


def test_nested_split():
    """Changing the budget must never move calibration reads to evaluation."""
    df = pd.DataFrame(dict(nominal_length_nt=np.repeat([0, 20, 60], 31)))
    big = cli.split_panel(df, 14, None)
    tiny_panel = cli.split_panel(df, 14, 8)
    assert len(big) == 93 and len(tiny_panel) == 24
    assert big.loc[tiny_panel.index].equals(tiny_panel)
    assert big.equals(cli.split_panel(df, 14, None))


def test_position_controls():
    """Preserve length, phase, outer samples and Fourier amplitude."""
    panel, spec, x, _ = example()
    rows = panel.join(spec)
    small = resize(rows, x, 400)
    large = resize(rows, x, 500)
    cuts, _ = gate.aligned(small, large)
    donor = np.stack(
        [a[i * 6 : i * 6 + 600] for a, i in zip(large[0], cuts, strict=True)]
    )
    choices = list(gate.controls(small, large, 10))
    assert len(choices) == 6
    for pos, method, y, where in choices:
        for i, j in enumerate(where * 6):
            assert np.array_equal(y[i, :j], small[0][i, :j])
            assert np.array_equal(
                y[i, j + 600 : large[1][i]], small[0][i, j : small[1][i]]
            )
            assert not y[i, large[1][i] :].any()
            a = y[i, j : j + 600]
            assert np.allclose(
                abs(np.fft.rfft(a)), abs(np.fft.rfft(donor[i])), atol=1e-4
            )
            if method == "copied":
                assert np.array_equal(a, donor[i])
            if pos == "original":
                assert j == small[2][i]


def test_gradient():
    """Compare the reported local derivative to autograd on a synthetic integral."""
    z = torch.tensor([[0.0, -1.0, 18.0, -22.0, 2.0]], requires_grad=True)
    unit = 0.5
    alpha = 1.8
    g = z.sigmoid()
    derivative = torch.autograd.grad((unit * alpha * g).sum(), z)[0].sum()
    obs = SimpleNamespace(
        frames=[(g[0].detach().numpy().astype(float), np.full(5, alpha))],
        calls=["zero_nt"],
    )
    rows = pd.DataFrame(dict(nominal_length_nt=[0], nt_per_unit=unit))
    out = gate.sensitivity(rows, obs, z.detach().numpy(), "synthetic").set_index(
        "phase"
    )
    assert out.at["all", "derivative_nt"] == pytest.approx(derivative.item(), abs=1e-7)
    assert out.at["all", "zero_slope"] > 0
    assert out.at["even", "frames"] == 3 and out.at["odd", "frames"] == 2


def test_calibration_only_and_failure():
    """An evaluation outcome cannot select a weight, and failure must stay missing."""
    rows = pd.DataFrame(
        dict(
            nominal_length_nt=[0, 40, 0, 60],
            role=["calibration"] * 2 + ["evaluation"] * 2,
        )
    )
    a = np.array([[0.0, 2.0, 0.0], [2.0, 0.0, 0.0], [1.0, 3.0, 0.0], [0.0, 1.0, 4.0]])
    b = a[:, [1, 0, 2]]
    rows["c2_status"] = scores.fusion(a, b, 0.5)
    best = list(scores.variants(rows, "c2", dict(location=a, length=b)))[-1]
    assert best[1] == 0.6 and best[3] == 1
    rows.loc[2:, "nominal_length_nt"] = [60, 0]
    assert (
        list(scores.variants(rows, "c2", dict(location=a, length=b)))[-1][1] == best[1]
    )
    out = scores.decode(
        np.array([12, 15, 23]), np.array(["zero_nt", "failure", "poly_present"])
    )
    assert out[0] == 0 and np.isnan(out[1]) and out[2] == 23
    assert (
        scores.threshold(
            np.array([1.0, 1.0, 2.0, 2.0]), np.array([False, False, True, True])
        )
        == 2.0
    )


@torch.no_grad()
def test_six_stages(monkeypatch, tmp_path):
    """Exercise all outputs on a tiny model, including heatmap and held-out decoding."""
    panel, spec, x, _ = example()
    net = tiny(11)
    enc = net.basecaller.encoder
    enc.transformer_encoder = torch.nn.Sequential(
        enc.transformer_encoder[0], torch.nn.Identity(), torch.nn.Identity()
    ).eval()
    small = resize(panel.join(spec), x, 400)
    large = resize(panel.join(spec), x, 500)
    cuts, extra = gate.aligned(small, large)
    speed = torch.full((len(panel),), 12.0)
    old, new = [observe(net, *data[:2], speed) for data in (small, large)]
    ref = gate.contributions(panel, old, new, new, cuts, extra)
    ids = pd.Index(["zero_a", "pos_a", "zero_b", "pos_b"], name="read_id")
    natural = panel.iloc[[0, 0, 1, 1]].set_axis(ids).copy()
    natural["nominal_length_nt"] = [0, 40, 0, 60]
    natural["samples"] = natural.original_samples
    natural["role"] = ["calibration"] * 2 + ["evaluation"] * 2
    natural["quality_tier"] = "tier_2"
    natural["zero_control"] = ["hard_negative", None, "review", None]
    natural["signal_mad_pa"] = [25.0, 2.0, 26.0, 3.0]
    natural["platform_coverage"] = [0.2, 0.9, 0.1, 0.8]
    raw = x[[0, 0, 1, 1]].copy()
    raw[::2, :100] *= -1
    obs = observe(net, raw, natural.samples.to_numpy(), torch.full((4,), 12.0))
    arms = [("c2", "tuned"), ("c5", "tuned")]
    for tag, _ in arms:
        natural[tag + "_predicted_nt"] = obs.values
        natural[tag + "_gate_frames"] = [g.sum() for g, _ in obs.frames]
        natural[tag + "_status"] = obs.calls
    job = SimpleNamespace(
        out=tmp_path,
        stages=cli.PRIORITIES,
        plan=dict(
            batch=4,
            settings=dict(chunk_size_samples=x.shape[1]),
            model_config=dict(s_local_clamp=(4.0, 60.0)),
        ),
        src=tmp_path,
        entries=[],
        full=natural,
        panel=panel,
        design=spec,
        arms=arms,
        long=True,
        shuffle_seed=1,
        pair_ids=ids,
        selected=pd.concat([panel, natural]),
        anchor=pd.concat([ref.assign(model=m) for m, _ in arms]).set_index(
            ["model", "read_id"]
        ),
        natural=natural,
    )
    monkeypatch.setattr(gate, "restore", lambda *args: net)
    monkeypatch.setattr(gate, "cached_chunks", lambda *args: np.vstack([x, raw]))
    gate.replay(job, "cpu")

    def read(key):
        """Read the generated synthetic TSV."""
        return pd.read_csv(tmp_path / (key + ".tsv"), sep="\t")

    assert all((tmp_path / f"p{i}_summary.tsv").is_file() for i in range(6))
    assert len(read("p0_frames")) == 2 * sum(len(g) for g, _ in old.frames)
    assert len(read("p1_summary")) == 12
    assert (
        read("p1_reads")
        .query("position=='original' and method=='copied'")
        .vs_original_nt.eq(0)
        .all()
    )
    assert read("p2_summary").condition.nunique() == 4
    for stage in ("p3", "p4", "p5"):
        assert set(read(stage + "_reads").read_id) == set(ids[2:])
    assert (
        read("p3_summary")
        .query("feature=='signal_mad_pa'")
        .balanced_agreement.eq(1)
        .all()
    )
    assert len(read("p4_summary")) == 2 * (len(scores.WEIGHTS) + 1)
    assert read("p5_summary").variant.eq("raw").sum() == 2
    png = subprocess.check_output(
        [
            str(cli.PROJECT / ".venv/bin/python"),
            "-B",
            str(Path(__file__).with_name("heatmap.py")),
            str(tmp_path),
        ],
        env=dict(os.environ, MPLCONFIGDIR=str(tmp_path / "mpl")),
    )
    assert png.startswith(b"\x89PNG") and len(png) > 15000
    with pytest.raises(ValueError, match="drift"):
        gate.native_anchor(obs, natural.assign(c2_predicted_nt=0), "c2")

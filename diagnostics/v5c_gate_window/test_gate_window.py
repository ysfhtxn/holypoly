"""Synthetic Bonito v5 tests. CPU only, no real model, training, or signal archive."""

import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import window_replay
import window_study
from bonito.nn import TransformerEncoderLayer
from insertions import DOSES, comparison, edit, frame_differences, observe, with_margins
from last_attention import PROBS, attention_map, captured, last_layer
from test_limits import HEAD
from test_prefix_study import inputs
from window_metrics import distance_curve, equivalent_width, trajectory_tables

from holypoly.models.model import HolypolyModel
from tests.isolated.helpers import tiny_v5_basecaller


def test_options(monkeypatch):
    """Default to preflight, disallow traversal and conflicting execution switches."""
    args = ["window_study.py", "all", "--probe", "a", "--trace", "b", "--name", "c"]
    monkeypatch.setattr(sys, "argv", args)
    assert not window_study.options().run
    for bad in (["--name", "../d"], ["--trace", "/missing"], ["--run", "--dry-run"]):
        monkeypatch.setattr(sys, "argv", args + bad)
        with pytest.raises(SystemExit):
            window_study.options()


def tiny(seed):
    """Use the native attention, RMSNorm, FFN, upsampling and TCN implementations."""
    torch.manual_seed(seed)
    caller = tiny_v5_basecaller()
    caller.encoder.transformer_encoder = torch.nn.Sequential(
        TransformerEncoderLayer(8, 2, 16, 1.3, 0.5, attn_window=[5, 8])
    )
    return (
        HolypolyModel(caller, **dict(HEAD, rate_beta=0.0)).eval().requires_grad_(False)
    )


@pytest.fixture(scope="module")
@torch.no_grad()
def synthetic():
    """Build independent endpoint reference values for both parities and both doses."""
    plan, panel, spec, raw = inputs()
    rows = panel.join(spec)
    models = {key: tiny(seed) for seed, key in enumerate(window_study.ARMS)}
    order = []
    frames = []
    speed = torch.tensor([12.0, 12.0])
    for (tag, mode), net in models.items():
        base = observe(net, raw, rows.original_samples.to_numpy(), speed)
        for dose in DOSES:
            y, n, cuts = edit(raw, rows, dose)
            z = observe(net, y, n, speed)
            order.append(
                comparison(rows, base, z, cuts, dose).assign(
                    model=tag,
                    encoder=mode,
                    step=2048,
                    alpha=net.length_head_scalars()["alpha"],
                    native_abs_drift_nt=0.0,
                    extended_abs_drift_nt=0.0,
                )
            )
            if mode == "tuned":
                frames.append(
                    frame_differences(rows, base, z, cuts, dose).assign(model=tag)
                )
    traj = with_margins(
        pd.concat(order, ignore_index=True), ["model", "encoder", "step", "read_id"]
    )
    return models, raw, plan, rows, traj, pd.concat(frames, ignore_index=True)


def test_curves(synthetic, tmp_path):
    """Check edited-position mapping, frame counts, alpha accounting and a bad cut."""
    _, _, _, rows, traj, frames = synthetic
    df, _, _ = distance_curve(frames, rows)
    assert df[df.phase == "both"].frames.sum() == len(frames)
    assert df[df.side == "suffix"].end_bin_hi.min() == 20
    corrupted = frames.copy()
    corrupted.loc[0, "changed_frame"] += 2
    with pytest.raises(ValueError, match="aligned"):
        distance_curve(corrupted, rows)
    trajectory_tables(tmp_path, traj, rows)
    width = equivalent_width(traj, rows)
    obs = width[width.encoder.eq("tuned")].set_index(["model", "read_id", "copies"])
    orig = frames.groupby(["model", "read_id", "copies"]).native_gate.sum()
    assert np.allclose(orig, obs.native_gate_frames.loc[orig.index])
    with pytest.raises(ValueError, match="unpaired"):
        equivalent_width(traj.iloc[1:], rows)


@torch.no_grad()
def test_attention_reconstruction(synthetic):
    """Verify local masking against the real native output and detect a changed V."""
    models, x, _, rows, _, _ = synthetic
    model = next(iter(models.values()))
    _, snap = captured(
        model, x, rows.original_samples.to_numpy(), torch.tensor([12.0, 12.0]), True
    )
    args = (
        last_layer(model).self_attn,
        snap,
        rows.center.to_numpy() // 12,
        (rows.valid_frames.to_numpy() + 1) // 2,
        0,
    )
    mix = attention_map(*args)
    assert np.allclose(sum(mix[k] for k in PROBS), 1)
    assert np.max(mix["max_mix_error"]) < 1e-5
    assert not mix["inserted_mass"].any()
    snap.mixed = snap.mixed + 0.5
    with pytest.raises(ValueError, match="reconstruction"):
        attention_map(*args)


def test_replay(synthetic, monkeypatch, tmp_path):
    """Validate swaps, native anchors, branch controls and hook removal."""
    models, x, plan, rows, traj, _ = synthetic
    job = SimpleNamespace(
        panel=rows,
        trace=traj,
        stages=window_study.ALL,
        arms=window_study.ARMS,
        src=tmp_path,
        entries=[],
        out=tmp_path,
        plan=plan,
        meta={"steps": 2048},
    )
    monkeypatch.setattr(
        window_replay, "restore", lambda job, tag, mode, device: models[(tag, mode)]
    )
    monkeypatch.setattr(window_replay, "cached_chunks", lambda *args: x)
    window_replay.replay(job, "cpu")

    def read(stage):
        """Read a synthetic per-read result table."""
        return pd.read_csv(tmp_path / (stage + "_reads.tsv"), sep="\t")

    a, b, c, d = map(read, window_study.GPU)
    effects = read("p5_effects")
    assert len(effects) == 8
    assert np.allclose(
        effects.net, effects.encoder_only + effects.heads_only + effects.interaction
    )
    assert b.delta_marginal_response.notna().all()
    assert [len(x) for x in (a, b, c, d)] == [48, 80, 112, 64]
    assert np.allclose(a[PROBS].sum(axis=1), 1.0)
    assert a[a.copies.eq(8)].reach_last_token.eq(0).all()
    assert (
        d[d.encoder_from.eq(d.heads_from)].change_marginal_response.abs().max() < 1e-6
    )
    assert d[d.encoder_from.ne(d.heads_from)].change_native_nt.abs().max() > 1e-3
    assert (
        c[c.patch.eq("conv2")].change_nt.to_numpy()
        == c[c.patch.eq("update")].change_nt.to_numpy()
    ).all()
    assert all(
        not layer._forward_hooks and not layer._forward_pre_hooks
        for net in models.values()
        for layer in net.modules()
    )
    job.trace = traj.assign(predicted_nt=traj.predicted_nt + 1)
    with pytest.raises(ValueError, match="stage I replay drift"):
        window_replay.replay(job, "cpu")

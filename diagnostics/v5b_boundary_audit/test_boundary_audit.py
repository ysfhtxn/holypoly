"""Synthetic CPU coverage of matched reads, aligned traces and archived medians."""

import sys
from types import SimpleNamespace

import audit
import encoder_trace as trace
import numpy as np
import pandas as pd
import pytest
import torch
from cohort import NT, sha
from consensus import STEPS, consistency, ensemble, validate_panel
from interventions import streams
from matched import match, signals, spatial
from perturb import forward
from replay import status
from speed_grid import predict
from test_limits import HEAD

from holypoly.models.model import HolypolyModel
from tests.isolated.helpers import tiny_v5_basecaller

PLAN = dict(
    model_config=HEAD,
    settings=dict(chunk_size_samples=2400, calibration=dict(sample_rate_hz=5000)),
    train_median=12.0,
    gate_cut=0.5,
    batch=2,
)
PARAMS = (300.0, 500.0, 0.15)


def read(root, name):
    """Read a synthetic output only."""
    return pd.read_csv(root / f"{name}.tsv", sep="\t")


def test_matching_and_batches(tmp_path):
    """Require both calipers and preserve unmatched candidates and missing QC."""
    data = pd.DataFrame(
        {
            NT: [100, 150, 150, 100, 100, 150, 100, 60, 150],
            "duration_ms": [410, 408, 410, 500, 300, 520, 450, 410, 450],
            "s_local": [11, 11, 11, 12, 11, 13, 16, 11, 11],
        },
        index=pd.Index(list("abcdefghi"), name="read_id"),
    )
    group = match(data, 300, 20, 1)
    assert group.index.tolist() == list("abcdfgi")
    assert group.pair.dropna().to_dict() == {"a": 1, "c": 1, "d": 2, "f": 2}
    assert group.loc[["b", "g", "i"], "reason"].eq("no_unused_match").all()
    assert audit.intact(data, ["i", "c", "b"], 2).index.tolist() == list("abcdi")
    with pytest.raises(ValueError, match="no matched"):
        match(data.iloc[3:6], 300, 19, 1)
    fields = [
        "speed_log_sd",
        "signal_mad_pa",
        "platform_coverage",
        "platform_stability",
        "head_gap_ms",
        "tail_gap_ms",
        "move_anomaly",
        "move_anomaly_fraction",
        "internal_interruption",
        "uncertain_boundary",
        "right_edge_unknown",
        "gate_mean",
        "effective_rate",
        "prediction_nt",
        "nt_max",
        "ae_gain_max_nt",
    ]
    group[fields] = 0.0
    group.loc["a", "signal_mad_pa"] = np.nan
    signals(
        group.assign(
            label_source="toy", shared_status="poly_present", speed_reliability="stable"
        ),
        tmp_path,
    )
    table = read(tmp_path, "p0_summary").set_index("feature")
    assert table.loc["signal_mad_pa", "supported"] == 1
    assert table.loc["duration_ms", "mean_diff"] == 10
    assert len(read(tmp_path, "p0_reads")) == len(group)


def test_move_gate():
    """Keep a partial terminal frame and distinguish an absent annotation from []."""
    row = SimpleNamespace(
        Index="sim",
        nominal_length_nt=100,
        chunk_start_sample=10,
        chunk_end_sample=26,
        matching_spans="[[10,26]]",
        platform_samples=16,
        move_anomaly_spans="[[16,22]]",
        move_anomaly=1,
        nt_per_unit=6.0,
    )
    frames = np.array([1.0, 0.0, 1.0]), np.ones(3)
    info, bins = spatial(row, frames, PLAN)
    assert info["gate_drop"] == 1 and info["risk_suppressed_nt"] == 6
    assert info["low_gate_fraction"] == 1 and info["risk_samples"] == 6
    assert sum(z["contribution_nt"] for z in bins) == 12
    row.move_anomaly_spans = "[]"
    assert spatial(row, frames, PLAN)[0]["reason"] == "no_anomaly_on_platform"
    row.move_anomaly_spans = np.nan
    missing, bins = spatial(row, frames, PLAN)
    assert missing["reason"] == "missing_move_evidence"
    assert np.isnan(missing["control_gate"]) and np.isnan(bins[0]["risk_fraction"])


@pytest.mark.parametrize("offset", [-96, 96])
def test_layer_alignment(offset):
    """Remove the correct side of the overlap at both 12 and 6 samples/frame."""
    rows = pd.DataFrame(
        {NT: [100, 150], "chunk_start_sample": 600, "chunk_end_sample": [2400, 2411]}
    )
    torch.manual_seed(7)
    base, moved = {}, {}
    for layer, step in [("conv", 12), ("transformer_01", 12), ("upsample", 6)]:
        x = torch.randn(2, 2400 // step, 4)
        base[layer] = x
        moved[layer] = x.roll(-offset // step, dims=1)
    results = trace.layer_change(base, moved, rows, offset, "sim", 2400, 6)
    assert all(z["relative_l2"] == 0 for z in results)
    assert results[-1]["common_frames"] == (1811 - max(offset, 0)) // 6
    with pytest.raises(ValueError, match="phase"):
        trace.layer_change(base, moved, rows, 6, "bad", 2400, 6)


@pytest.mark.parametrize("stages", [audit.ALL, ("p1",), ("p2",), ("p3",)])
@torch.no_grad()
def test_replay(tmp_path, monkeypatch, stages):
    """Exercise the real hooks, cropping and pairing with a tiny synthetic v5."""
    n = np.array([1800, 1811])
    rows = pd.DataFrame(
        dict(
            nominal_length_nt=[100, 150],
            pod5_file_id="fake.pod5",
            chunk_start_sample=600,
            chunk_end_sample=600 + n,
            s_local=12.0,
            valid_frames=(n + 5) // 6,
            nt_per_unit=0.5,
            duration_ms=n / 5,
            matching_spans=["[[600,2400]]", "[[600,2411]]"],
            platform_samples=n,
            move_anomaly_spans=["[[634,700]]", np.nan],
            move_anomaly=[1, np.nan],
            label_source="toy",
        ),
        index=pd.Index(["one", "two"], name="read_id"),
    )
    audit.check_window(rows, PLAN, stages)
    with pytest.raises(ValueError, match="panel window"):
        audit.check_window(rows.assign(chunk_start_sample=1), PLAN, stages)
    path = tmp_path / "cache" / "synthetic.npz"
    path.parent.mkdir()
    raw = np.random.default_rng(8).normal(size=4811).astype(np.float32)
    np.savez(path, read_ids=["one", "two"], signal=raw, offsets=[0, 2400, 4811])
    entries = [dict(name=path.name, sha256=sha(path), path="fake.pod5", count=2)]
    x = np.zeros((2, 2400), np.float32)
    x[0, :1800] = raw[600:2400]
    x[1, :1811] = raw[3000:]
    history = np.stack([raw[216:600], raw[2616:3000]])
    both, valid = trace.change(rows, x, history, -384, "both")
    assert np.array_equal(valid, n + 384)
    assert np.array_equal(both[:, :96], history[:, :96]) and not both[:, 96:288].any()
    assert np.array_equal(both[:, 288:384], history[:, 288:])
    assert np.array_equal(both[:, 384:], x[:, :-384])
    torch.manual_seed(42)
    caller = tiny_v5_basecaller()
    caller.encoder.transformer_encoder = torch.nn.Sequential(
        torch.nn.Identity(), torch.nn.Identity()
    )
    model = HolypolyModel(caller, **HEAD).eval().requires_grad_(False)
    native = forward(model, x, n, torch.tensor([12.0, 12.0]))
    frames = streams(native.length, rows.valid_frames.to_numpy())
    ref = rows.assign(
        shared_status=status(native),
        predicted_nt=native.length.length_nt.numpy(),
        gate_sum=[g.sum() for g, _ in frames],
    )
    group = match(ref, 300, 20, 1) if "p1" in stages else None
    monkeypatch.setattr(trace, "restore", lambda *args: model)
    trace.replay(
        (tmp_path, {}, entries, ref, rows), group, rows, PLAN, stages, tmp_path, "cpu"
    )
    assert not any(m._forward_hooks for m in model.modules())
    if "p1" in stages:
        assert len(read(tmp_path, "p1_profile")) == 20
        assert read(tmp_path, "p1_summary").missing_moves.sum() == 1
        assert np.allclose(
            read(tmp_path, "p1_bins").groupby("read_id").contribution_nt.sum(),
            ref.predicted_nt,
        )
    if "p2" in stages:
        assert len(read(tmp_path, "p2_reads")) == 2 * 7 * 4
    if "p3" in stages:
        result = read(tmp_path, "p3_reads")
        assert len(result) == 10 and len(read(tmp_path, "p3_interactions")) == 2
        assert result[result.condition == "zero"].delta_vs_zero_nt.eq(0).all()
        assert np.allclose(
            result.delta_vs_zero_nt,
            result.gate_effect_nt + result.rate_residual_nt,
            atol=0.005,
        )


def test_panel(tmp_path):
    """Recompute speed before taking the median. Never drop a changed status."""
    panel = pd.DataFrame(
        dict(
            nominal_length_nt=[100, 150],
            s_local=[12.0, 10.0],
            speed_log_sd=0.1,
            duration_ms=400.0,
            prediction_nt=[120.0, 150.0],
            shared_status=["poly_present", "zero_nt"],
            label_source="toy",
        ),
        index=pd.Index(["one", "two"], name="read_id"),
    )
    panel = panel.join(predict(panel, PLAN, PARAMS, ("local", "max")).add_prefix("nt_"))
    parts = []
    for offset in [sign * k for k in STEPS for sign in (-1, 1)]:
        obs = panel.assign(
            duration_ms=400.0 - offset, prediction_nt=[100.0 + offset, 150.0]
        )
        calibrated = predict(obs, PLAN, PARAMS, ("local", "max"))
        for arm in ("local", "max"):
            parts.append(
                obs.reset_index().assign(
                    arm=arm,
                    condition=f"shift_ms_{offset}",
                    valid_samples=2000 - 5 * offset,
                    original_status=panel.shared_status.to_numpy(),
                    original_nt=panel.prediction_nt.to_numpy(),
                    shared_status=[
                        "failure" if offset == 5 else "poly_present",
                        "zero_nt",
                    ],
                    baseline_nt=panel["nt_" + arm].to_numpy(),
                    adjusted_nt=calibrated[arm].to_numpy(),
                )
            )
    raw = pd.concat(parts, ignore_index=True)
    for broken in [
        raw.iloc[1:],
        pd.concat([raw, raw.iloc[:1]]),
        raw.assign(adjusted_nt=0),
    ]:
        with pytest.raises(ValueError):
            validate_panel(broken, panel, PLAN, PARAMS)
    data = validate_panel(raw, panel, PLAN, PARAMS)
    consistency(data, panel, tmp_path)
    ensemble(data, panel, tmp_path)
    first = read(tmp_path, "p4_reads").iloc[0]
    assert first.n_boundaries == 3 and first.median_nt == 105 and first.mad_nt == 10
    assert first.status_disagreement and first.any_failure
    summary = read(tmp_path, "p5_summary")
    record = summary.query(
        "group=='all' and arm=='local' and strategy=='median_5ms'"
    ).iloc[0]
    assert record.ae_gain_same_speed_nt == 7.5 and record.status_zero == 1
    assert len(read(tmp_path, "p5_stability")) == 2 * 8 * 3


def test_cli(monkeypatch):
    """Require new safe names, explicit execution and finite positive calipers."""
    args = ["audit.py", "all", "--name", "boundary", "--source", "toy"]
    monkeypatch.setattr(sys, "argv", args)
    config, stages = audit.options()
    assert not config.run and stages == audit.ALL and len(trace.variants(stages)) == 10
    for extra in [
        ["--name", "../bad"],
        ["--match-ms", "nan"],
        ["--match-speed", "0"],
        ["--dry-run", "--run"],
    ]:
        monkeypatch.setattr(sys, "argv", args + extra)
        with pytest.raises(SystemExit):
            audit.options()

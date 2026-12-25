"""Synthetic CPU regression tests for the six independent plateau probes."""

import copy
import sys

import numpy as np
import pandas as pd
import plateau
import plateau_replay as replay
import pytest
import torch
from cohort import NT, sha
from curves import TIME_EDGES, bands, current_features, curves, gate_position
from interventions import streams
from layer_patch import check_encoder, pretrained_model, splice
from perturb import forward
from replay import status
from test_limits import HEAD

from holypoly.models.model import HolypolyModel
from tests.isolated.helpers import tiny_v5_basecaller

PLAN = dict(
    model_config=HEAD,
    settings=dict(chunk_size_samples=2400, calibration=dict(sample_rate_hz=5000)),
    batch=2,
    gate_cut=0.5,
    train_median=12.0,
    standardisation=dict(standardise=1, mean=90.0, stdev=20.0),
)


def read(root, name):
    """Load only a temporary synthetic table."""
    return pd.read_csv(root / (name + ".tsv"), sep="\t")


def examples():
    """A matched pair with unequal end phases and a synthetic nearby batch."""
    n = np.array([1800, 1811, 1521, 1756])
    return pd.DataFrame(
        dict(
            nominal_length_nt=[100, 150, 80, 100],
            s_local=[12.0, 12.0, 10.0, 14.0],
            chunk_start_sample=600,
            chunk_end_sample=600 + n,
            valid_frames=(n + 5) // 6,
            nt_per_unit=6 / np.array([12.0, 12.0, 10.0, 14.0]),
            duration_ms=n / 5.0,
            duration_band=bands(n / 5.0, TIME_EDGES),
            speed_band="toy",
            label_source="toy",
            pod5_file_id="fake.pod5",
            shared_status="poly_present",
            right_edge_unknown=1,
            internal_interruption=[1, 0, 0, 0],
        ),
        index=pd.Index(["one", "two", "three", "four"], name="read_id"),
    )


def test_duration_and_right_edge(tmp_path):
    """Include short terminal frames in Gate mass. Use true widths in profiles."""
    rows = examples().assign(
        gate_sum=50.0, gate_mean=0.2, effective_rate=1.0, prediction_nt=20.0
    )
    rows.loc["four", NT] = 0
    rows.loc["four", "shared_status"] = "failure"
    curves(rows, PLAN, tmp_path)
    table = read(tmp_path, "p0_reads")
    assert table.effective_ms.eq(60).all()
    assert table.fixed_speed_nt.iloc[2] == pytest.approx(20 * 10 / 12)
    assert table.shared_status.iloc[3] == "failure"
    assert table.duration_band.iloc[0] == "(350,400]"
    row = list(rows.itertuples())[1]
    g = np.zeros(row.valid_frames)
    record, _ = gate_position(row, g, PLAN)
    assert record["no_open"] and np.isnan(record["mass05_to_end_ms"])
    g[-1] = 1.0
    record, profile = gate_position(row, g, PLAN)
    assert record["first_to_end_ms"] == 1 and record["last_to_end_ms"] == 0
    assert record["effective_ms"] == pytest.approx(1.2)
    assert profile[0]["gate"] == pytest.approx(5 / 125)
    assert not profile[-1]["full_bin"]
    g[1] = 0.5
    assert gate_position(row, g, PLAN)[0]["open_runs"] == 2
    assert np.isnan(current_features(np.ones(125), 5000)["corr_lag1"])


def test_splice():
    """Distinguish the update of one layer from its cumulative output."""
    clean = torch.arange(24).reshape(2, 6, 2).float()
    moved = clean + 100
    counts = np.array([4, 2])
    original = moved.clone()
    result = splice(moved, clean, 2, counts)
    assert torch.equal(moved, original)
    assert torch.equal(result[:, :2], moved[:, :2])
    assert torch.equal(result[1, 4:], moved[1, 4:])
    assert torch.equal(result[0, 2:], clean[0, :4])
    residual = splice(moved, clean, 2, counts, (moved - 2, clean - 5))
    assert torch.equal(residual[0, 2:], moved[0, 2:] + 3)
    with pytest.raises(ValueError, match="unaligned"):
        splice(moved, clean, 3, counts)


def model_pair():
    """Use two small blocks with weights so the final-layer check is exercised."""
    torch.manual_seed(7)
    caller = tiny_v5_basecaller()
    caller.encoder.transformer_encoder = torch.nn.Sequential(
        torch.nn.Linear(8, 8), torch.nn.Linear(8, 8)
    )
    model = HolypolyModel(caller, **HEAD).eval().requires_grad_(False)
    pre = copy.deepcopy(model)
    pre.basecaller.encoder.transformer_encoder[-1].weight.add_(0.15)
    return model, pre


def test_pretrained(tmp_path, monkeypatch):
    """Require the exact initializer and reject any frozen-layer changes."""
    model, pre = model_pair()
    cfg = tmp_path / "config.toml"
    cfg.write_text("test")
    w = tmp_path / "weights_7.tar"
    w.write_bytes(b"toy")
    files = dict(model_config=cfg, bonito_weights=w)
    plan = dict(PLAN, hashes={k: sha(v) for k, v in files.items()})

    def load(path, **kwargs):
        """Use an in-memory encoder and assert explicit checkpoint selection."""
        assert kwargs["weights"] == "7" and not kwargs["compile"]
        return pre.basecaller

    monkeypatch.setattr("bonito.util.load_model", load)
    other = pretrained_model(files, model, plan, "cpu")
    assert len(check_encoder(model, other)) == 1
    assert torch.equal(
        model.length_head.gate_proj.weight, other.length_head.gate_proj.weight
    )
    pre.basecaller.encoder.transformer_encoder[0].weight.add_(0.2)
    with pytest.raises(ValueError, match="final Transformer"):
        check_encoder(model, other)
    w.write_bytes(b"bad")
    with pytest.raises(ValueError, match="changed initializer"):
        pretrained_model(files, model, plan, "cpu")


@pytest.mark.parametrize(
    "stages", [plateau.ALL, ("p1",), ("p2",), ("p3",), ("p4",), ("p5",)]
)
@torch.no_grad()
def test_replay(stages, tmp_path, monkeypatch):
    """Exercise mixed batches and every standalone replay on synthetic signal."""
    model, pre = model_pair()
    rows = examples()
    path = tmp_path / "cache" / "test.npz"
    path.parent.mkdir()
    offsets = np.r_[0, rows.chunk_end_sample.cumsum()]
    data = np.random.default_rng(33).normal(size=offsets[-1]).astype(np.float32)
    np.savez(
        path, read_ids=rows.index.to_numpy(dtype=str), offsets=offsets, signal=data
    )
    entries = [dict(name=path.name, sha256=sha(path), path="fake.pod5", count=4)]
    x = np.zeros((len(rows), 2400), dtype=np.float32)
    for i, row in enumerate(rows.itertuples()):
        x[i, : row.chunk_end_sample - 600] = data[offsets[i] + 600 : offsets[i + 1]]
    h = np.stack([data[k + 216 : k + 600] for k in offsets[:2]])
    groups = rows.iloc[:2].assign(pair=1)
    panel = (
        rows.index[:2]
        if set(stages).intersection(("p2", "p3", "p4"))
        else rows.index[:0]
    )
    raw, history = replay.inputs(tmp_path, entries, rows, panel, 2400)
    assert np.array_equal(x, raw) and np.array_equal(history, h[: len(panel)])
    refs = []
    for i in [0, 2]:
        batch = rows.iloc[i : i + 2]
        speed = torch.tensor(batch.s_local.to_numpy(), dtype=torch.float32)
        native = forward(
            model, x[i : i + 2], (batch.chunk_end_sample - 600).to_numpy(), speed
        )
        gs = streams(native.length, batch.valid_frames.to_numpy())
        refs.append(
            batch.assign(
                predicted_nt=native.length.length_nt.numpy(),
                gate_sum=[g.sum() for g, _ in gs],
                shared_status=status(native),
            )
        )
        if i == 0:
            obs, _ = replay.extend(model, batch, x[:2], h, 384, PLAN, speed, native)
            baseline = batch.assign(
                cropped_nt=obs["nt"], cropped_status=obs["status"]
            ).loc[panel]
    target = rows.index if set(stages).intersection(["p1", "p3"]) else rows.index[:0]
    frozen = (tmp_path, {}, entries, pd.concat(refs), rows)
    monkeypatch.setattr(replay, "restore", lambda *args: model)
    monkeypatch.setattr(replay, "pretrained_model", lambda *args: pre)
    replay.run_batches(
        frozen,
        groups,
        target,
        baseline,
        PLAN,
        stages,
        96,
        {"mock": True} if "p3" in stages else {},
        tmp_path,
        "cpu",
    )
    assert not any(m._forward_hooks for m in model.modules())
    if "p1" in stages:
        assert read(tmp_path, "p1_summary").n.sum() == 4
    if "p2" in stages:
        results = read(tmp_path, "p2_reads")
        assert len(results) == 12
        assert results.query("layer=='upsample'").abs_delta_nt.max() < 0.01
        assert set(results.patch) == {"state", "update"}
    if "p3" in stages:
        assert len(read(tmp_path, "p3_native_reads")) == 4
        assert set(read(tmp_path, "p3_reads").encoder) == {"pretrained", "tuned"}
    if "p4" in stages:
        df = read(tmp_path, "p4_reads")
        assert len(df) == 8 and len(read(tmp_path, "p4_crossings")) == 2
        assert np.allclose(df.delta_vs_zero_nt, df.nt - df.zero_prefix_nt)
    if "p5" in stages:
        result = read(tmp_path, "p5_reads")
        assert len(result) == 2 and len(read(tmp_path, "p5_pairs")) == 1
        assert result.mean_pa.iloc[0] == pytest.approx(90 + x[0, :1800].mean() * 20)


def test_cli(monkeypatch):
    """Validate stage grouping, execution mode and path traversal protection."""
    argv = ["plateau.py", "all", "--source", "toy", "--name", "fresh"]
    monkeypatch.setattr(sys, "argv", argv)
    args, stages = plateau.options()
    assert stages == plateau.ALL and not args.run and args.step_samples == 48
    for extra in [
        ["--name", "../escape"],
        ["--run", "--dry-run"],
        ["--step-samples", "15"],
    ]:
        monkeypatch.setattr(sys, "argv", argv + extra)
        with pytest.raises(SystemExit):
            plateau.options()

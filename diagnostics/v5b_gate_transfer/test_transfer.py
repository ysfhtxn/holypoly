"""Synthetic CPU checks. No raw dataset, trained weights or GPU."""

import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import transfer
from cohort import NT, sha
from interventions import streams
from natural import event_effects, expand, gate_record, interrupt_record
from perturb import duration, forward, native_forward, shift
from replay import status
from review import case, decode
from test_context import examples
from test_limits import HEAD

from holypoly.models.model import HolypolyModel
from tests.isolated.helpers import tiny_v5_basecaller


def test_duration_and_offset(tmp_path):
    """Paired background and unmodified flanks stay fixed across durations."""
    rows, x, head, _ = examples(tmp_path)
    baseline = x.copy()
    for gap in (8, 32):
        for extra in (0, 96, 192):
            bg, valid, cuts, reasons = duration(
                rows, x, head, 6, gap, extra, "background"
            )
            control = duration(rows, x, head, 6, gap, extra, "repeat")[0]
            assert reasons == ["", "no_matched_platform"]
            assert valid.tolist() == [989 + 6 * (gap + extra), 1200]
            a = cuts[0] * 6
            end = a + gap * 6
            assert np.array_equal(bg[0, a:end], head[0, 288 - gap * 3 : 288 + gap * 3])
            assert np.array_equal(bg[0, end : end + 288], x[0, a : a + 288])
            assert np.array_equal(bg[0, end:], control[0, end:])
            assert np.array_equal(bg[0, :a], x[0, :a])
            assert np.array_equal(bg[1], x[1])
    for offset in [25, 50, 100, 200, 400]:
        y, n, _ = shift(rows, x, head, -offset)
        assert n[0] == 989 + offset and np.array_equal(y[0, :offset], head[0, -offset:])
        assert np.array_equal(y[0, offset : n[0]], x[0, :989])
        crop, n, _ = shift(rows, x, head, offset)
        assert n[0] == 989 - offset and np.array_equal(
            crop[0, : n[0]], x[0, offset:989]
        )
        assert not crop[0, n[0] :].any()
    assert shift(rows, x, head, 1000)[2][0] == "empty_after_crop"
    assert shift(rows, x, head, -600)[2][0] == "insufficient_history"
    assert np.array_equal(baseline, x)


def test_event_and_gate_signs():
    """Respect raw offsets, short terminal frames and missing flanks."""
    row = SimpleNamespace(
        Index="sim",
        nominal_length_nt=30,
        chunk_start_sample=30,
        chunk_end_sample=46,
        matching_spans="[[30,42]]",
        platform_samples=12,
        nt_per_unit=12.0,
    )
    g, r, inside = expand(row, (np.array([1.0, 0.0, 1.0]), np.ones(3)), 6)
    assert np.allclose(r[-4:], 3)
    event = SimpleNamespace(
        start_sample=36, end_sample=42, meets_min_duration=True, kind="unstable"
    )
    plan = dict(
        primary_ms=5, settings=dict(calibration=dict(sample_rate_hz=5000)), gate_cut=0.5
    )
    events = event_effects(row, g, r, [event], plan)
    info = {NT: 30, "prediction_nt": 24}
    assert events[0]["gate_drop"] == 1 and events[0]["fill_delta_nt"] == 12
    assert interrupt_record(info, events, True)["fill_ae_gain_nt"] == 0
    assert interrupt_record(info, [], False)["reason"] == "no_platform_evidence"
    event.start_sample = 30
    assert event_effects(row, g, r, [event], plan)[0]["reason"]
    event.meets_min_duration = False
    assert event_effects(row, g, r, [event], plan) == []
    for target, classification in [
        (30, "tied"),
        (24, "gained10"),
        (36, "lost10"),
        (0, "helped"),
    ]:
        rec = gate_record({NT: target, "prediction_nt": 24}, g, r, inside)
        assert rec[classification] == 1 and rec["platform_compressed_nt"] == 12
        assert rec["gate_all_open_nt"] == 36


def test_review_and_decoder():
    """Check moves against a stand-in for Bonito and preserve missing evidence."""
    path = torch.tensor([[1], [0], [0], [2]])
    dist = SimpleNamespace(
        posteriors=lambda x: x, viterbi=lambda x: path, path_to_str=lambda x: "AC"
    )
    caller = SimpleNamespace(
        encoder=SimpleNamespace(crf=lambda x: x),
        seqdist=dist,
        decode_batch=lambda x: ["AC"],
    )
    features = torch.ones((1, 4, 5))
    bases = decode(caller, features)
    assert bases.tolist() == ["A", "", "", "C"]
    caller.decode_batch = lambda x: ["CA"]
    with pytest.raises(ValueError, match="Bonito"):
        decode(caller, features)
    row = SimpleNamespace(
        Index="case",
        nominal_length_nt=150,
        chunk_start_sample=9,
        chunk_end_sample=30,
        s_local=5,
        nt_per_unit=1.2,
        platform_samples=21,
        matching_spans="[[9,30]]",
        move_anomaly_spans="[[21,28]]",
        move_anomaly=True,
        right_edge_unknown=True,
        uncertain_boundary=True,
    )
    plan = dict(
        model_config=HEAD,
        settings=dict(
            calibration=dict(sample_rate_hz=5000),
            rules=dict(move_gap_ms=2, move_gap_factor=2),
        ),
    )
    args = row, np.arange(21), np.ones(4), np.ones(4)
    rec, frame, html = case(*args, bases, "poly_present", plan)
    assert (
        rec["overlap_samples"] == 6 and frame.mean_pa.iloc[-1] == 19 and "<svg" in html
    )
    row.move_anomaly_spans = np.nan
    rec, _, _ = case(*args, np.full(4, ""), "failure", plan)
    assert np.isnan(rec["overlap_samples"]) and rec["reason"] == "empty_bonito_sequence"


@torch.no_grad()
def test_six_stages(tmp_path, monkeypatch):
    """Run an actual tiny v5 forward with synthetic cached signal and mocked moves."""
    rows, _, _, plan = examples(tmp_path)
    plan = dict(
        plan,
        primary_ms=5,
        batch=2,
        settings=dict(plan["settings"], rules=dict(move_gap_ms=20, move_gap_factor=8)),
    )
    rows = rows.assign(
        label_source="toy",
        label_status=["poly_present", "zero_nt"],
        quality_tier="toy",
        internal_interruption=[1, np.nan],
        move_anomaly=[0, np.nan],
        move_anomaly_spans=["[]", np.nan],
        uncertain_boundary=1,
        right_edge_unknown=1,
    )
    rows.loc["two", NT] = 0
    rows.loc["two", ["chunk_start_sample", "chunk_end_sample"]] += 4800
    cache = tmp_path / "cache"
    cache.mkdir()
    path = cache / "synthetic.npz"
    signals = np.random.default_rng(8).normal(size=8889).astype(np.float32)
    np.savez(path, read_ids=["one", "two"], signal=signals, offsets=[0, 1989, 8889])
    entries = [dict(name=path.name, sha256=sha(path), path="fake.pod5", count=2)]
    x, h, heads = transfer.gather(tmp_path, entries, rows, rows, plan, transfer.ALL)
    assert np.array_equal(x[0, :989], signals[1000:1989])
    assert np.array_equal(h[0, -400:], signals[600:1000])
    assert np.array_equal(h[1], signals[2889:7689])
    start = int(rows.head_start_sample.iloc[0])
    assert np.array_equal(heads[0], signals[start : start + 576])
    torch.manual_seed(3)
    model = HolypolyModel(tiny_v5_basecaller(), **HEAD).eval().requires_grad_(False)
    output = forward(model, x, np.array([989, 1200]), torch.tensor([11.0, 12.0]))
    native = streams(output.length, rows.valid_frames.to_numpy())
    ref = rows.assign(
        shared_status=status(output),
        predicted_nt=output.length.length_nt.numpy(),
        gate_sum=[g.sum() for g, _ in native],
    )
    with pytest.raises(ValueError, match="Gate sum drift"):
        native_forward(model, rows, x, ref.assign(gate_sum=0), "cpu")
    frames = pd.concat(
        [
            pd.DataFrame(dict(read_id=uid, gate_0=g, rate_0=r))
            for uid, (g, r) in zip(rows.index, native, strict=True)
        ]
    )
    events = pd.DataFrame(
        [
            dict(
                read_id="one",
                kind="unstable",
                start_sample=1100,
                end_sample=1110,
                meets_min_duration=True,
            )
        ]
    )
    monkeypatch.setattr(transfer, "restore", lambda *args: model)
    monkeypatch.setattr("review.decode", lambda caller, x: np.full(x.shape[1], "A"))
    inputs = (
        tmp_path,
        None,
        tmp_path,
        None,
        plan,
        entries,
        ref,
        rows,
        rows,
        frames,
        events,
    )
    transfer.replay(inputs, transfer.ALL, "cpu")
    for stage in transfer.ALL:
        assert (tmp_path / f"{stage}_summary.tsv").exists()

    def load(name):
        """Open synthetic results only."""
        return pd.read_csv(tmp_path / f"{name}.tsv", sep="\t")

    assert load("p0_paired").paired_n.sum() == 6
    paired = load("p0_paired")
    assert paired.query("paired_n==0").block_gate_contrast_change.isna().all()
    assert (
        paired.query("extra_frames==0 and paired_n>0")
        .block_gate_contrast_change.eq(0)
        .all()
    )
    assert load("p1_reads").paired_events.tolist() == [1, 0]
    assert len(load("p2_reads")) == 20
    assert load("p3_frames").end_sample.iloc[-1] == 1989
    assert (tmp_path / "p3_review.html").is_file()
    assert load("p4_reads")[NT].tolist() == [150, 0]
    assert (
        load("p5_reads")
        .query("kind=='padding' and width_samples==2400")
        .delta_nt.eq(0)
        .all()
    )
    cropped = load("p5_reads").query("kind=='history_crop'")
    assert cropped.query("read_id=='two'").valid_samples.tolist() == [1200, 1200]
    assert cropped.query("read_id=='one'").reason.eq("insufficient_history").all()
    full = load("p5_reads").query("kind=='history_full' and read_id=='two'")
    assert full.valid_samples.tolist() == [3600, 6000]


def test_cli(monkeypatch):
    """Only an explicit run may create a result."""
    argv = ["transfer.py", "all", "--source", "context", "--name", "test"]
    monkeypatch.setattr(sys, "argv", argv)
    args, stages = transfer.options()
    assert not args.run and stages == transfer.ALL
    for extra in [["--run", "--dry-run"], ["--name", "../bad"]]:
        monkeypatch.setattr(sys, "argv", argv + extra)
        with pytest.raises(SystemExit):
            transfer.options()

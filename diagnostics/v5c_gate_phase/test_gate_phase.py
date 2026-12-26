"""CPU-only synthetic fixtures for the independent V5-C phase diagnostics."""

import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import phase
import phase_replay
import pytest
import torch
from cohort import NT, read_json, sha
from perturb import forward
from phase_metrics import changes, duration_controls, periodicity, split_gate
from phase_replay import paired_features
from replay import status
from test_limits import HEAD
from tracking import TAGS

from holypoly.models.model import HolypolyModel
from tests.isolated.helpers import tiny_v5_basecaller


def test_cli(monkeypatch):
    """Reject traversal and conflicting run modes, and default to preflight."""
    args = ["phase.py", "P0", "--source", "prev", "--name", "probe"]
    monkeypatch.setattr(sys, "argv", args)
    assert not phase.options().run and phase.options().stage == "p0"
    for extra in (
        ["--name", "../x"],
        ["--source", "."],
        ["--run", "--dry-run"],
        ["--train"],
    ):
        monkeypatch.setattr(sys, "argv", args + extra)
        with pytest.raises(SystemExit):
            phase.options()


def test_panel():
    """Keep native batches and reject an original panel with no prefix support."""
    values = np.repeat([0, 20, 40, 60, 80, 100, 150], 6)
    full = pd.DataFrame(
        {
            NT: values,
            "valid_frames": 5,
            "chunk_start_sample": 25,
            "chunk_end_sample": 54,
            "s_local": 15.0,
        }
    )
    plan = dict(
        model_config=HEAD,
        batch=2,
        settings=dict(chunk_size_samples=60),
        training_seed=5,
    )
    full.loc[0, "chunk_start_sample"] = 1
    panel = full[full[NT] >= 60]
    a = phase.select_panel(full, panel, plan, False)
    assert 1 not in a.index and len(a) == 36
    assert a.equals(phase.select_panel(full, panel, plan, False))
    assert phase.select_panel(full, panel, plan, True)[NT].tolist() == [0, 0, 150, 150]
    full.loc[18, "chunk_start_sample"] = 1
    with pytest.raises(ValueError, match="unsupported"):
        phase.select_panel(full, panel, plan, False)


def test_half_and_tail():
    """Differentiate equal sums with different phase patterns and keep odd tails."""
    odd = np.array([0.0, 1.0, 0.0, 1.0])
    flat = np.full(4, 0.5)
    contiguous = np.array([0.0, 0.0, 1.0, 1.0])
    for x in (odd, flat, contiguous):
        assert split_gate(x, np.ones(4), 1)["half_match"]
    assert (
        periodicity(flat)["near_half"] == 1 and periodicity(flat)["flip_fraction"] == 0
    )
    assert periodicity(odd)["flip_fraction"] == 1 and periodicity(odd)["lag2_abs"] == 0
    assert periodicity(contiguous)["longest_open"] == 2
    assert (
        changes(odd, 1 - odd)["strong_reversal"]
        and not changes(flat, flat)["strong_reversal"]
    )
    part = split_gate(np.r_[odd, 0.0], np.ones(5), 0.5)
    assert part["odd_minus_even"] == 1 and part["all_0101"] and part["half_match"]
    part = split_gate(np.r_[1 - odd, 1.0], np.arange(1, 6), 0.5)
    assert part["all_1010"] and not part["half_match"] and part["even_nt"] == 4.5


def test_features_ignore_tail():
    """Exclude a lone tail and extreme suffix padding from paired statistics."""
    feats = torch.tensor([[[1.0, 0], [0, 1], [1, 0], [0, 1], [50, 50], [80, 80]]])
    out = paired_features(feats, np.array([5])).iloc[0]
    assert out.even_norm == out.odd_norm == 1
    assert out.lag2_l2 == out.cosine == 0
    assert out.centroid_l2 == pytest.approx(2**0.5)


def test_duration():
    """Recover clipped speeds and the Rate residual, fail on a changed prediction."""
    scores = pd.DataFrame(
        dict(
            model="c5",
            nominal_length_nt=[0, 150],
            alpha=2.0,
            s_local=[3.0, 61.0],
            valid_frames=[5, 6],
            chunk_start_sample=0,
            chunk_end_sample=[28, 36],
            gate_sum=[2.0, 3.0],
            rate_correction_nt=[0.0, 0.1],
            predicted_nt=[6.0, 0.7],
            zero=[True, False],
            failure=[False, True],
        )
    )
    out = duration_controls(scores, HEAD)
    assert out["p5_summary"].half_matches.item() == 2
    assert out["p5_summary"].failures.item() == 1
    assert out["p5_summary"].floor_abs_nt.item() == pytest.approx(0.05)
    assert out["p5_summary"].floor_r2.item() == pytest.approx(1 - 0.01 / (2 * 2.65**2))
    assert out["p5_by_length"].floor_r2.isna().all()
    assert out["p5_reads"].half_nt.tolist() == pytest.approx([7.5, 0.6])
    with pytest.raises(ValueError, match="integral"):
        duration_controls(scores.assign(predicted_nt=0), HEAD)


@torch.no_grad()
def test_frozen_endpoints(tmp_path, monkeypatch):
    """Check four synthetic checkpoint stand-ins, all treatments and output receipts."""
    torch.manual_seed(16)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(phase, "setup", lambda *args: "cpu")
    (tmp_path / "cache").mkdir()
    path = tmp_path / "cache" / "data.npz"
    ids = ["abc", "xyz"]
    data = np.random.default_rng(19).normal(size=145).astype("float32")
    np.savez(path, read_ids=ids, signal=data, offsets=[0, 71, 145])
    entries = [dict(name=path.name, path="synthetic", count=2, sha256=sha(path))]
    rows = pd.DataFrame(
        dict(
            nominal_length_nt=[0, 150],
            pod5_file_id="synthetic",
            chunk_start_sample=24,
            chunk_end_sample=[71, 74],
            valid_frames=[8, 9],
            nt_per_unit=0.5,
            s_local=12.0,
        ),
        index=pd.Index(ids, name="read_id"),
    )
    raw = np.zeros((2, 96), dtype="float32")
    raw[0, :47], raw[1, :50] = data[24:71], data[95:]
    scores = []
    models = {}
    for tag in TAGS:
        head = dict(HEAD, rate_beta=0 if tag in ("c2", "c5") else 0.25)
        model = HolypolyModel(tiny_v5_basecaller(), **head).eval().requires_grad_(False)
        models[tag] = model
        out = forward(model, raw, np.array([47, 50]), torch.tensor([12.0, 12.0]))
        pred = out.length.length_nt.numpy()
        gate = (out.length.frame_poly_prob * out.length.valid_mask).sum(1).numpy()
        calls = status(out)
        scores.append(
            rows.reset_index().assign(
                model=tag,
                shared_status=calls,
                predicted_nt=pred,
                gate_sum=gate,
                zero=calls == "zero_nt",
                failure=calls == "failure",
                alpha=0.83,
                rate_correction_nt=pred - 0.83 * gate * 0.5,
            )
        )
    monkeypatch.setattr(phase_replay, "restore", lambda job, tag, device: models[tag])
    (tmp_path / "complete.json").write_text("{}")
    job = SimpleNamespace(
        plan=dict(
            model_config=HEAD,
            training_seed=1,
            batch=2,
            settings=dict(chunk_size_samples=96),
        ),
        stages=phase.PRIORITIES,
        full=rows,
        panel=rows,
        scores=pd.concat(scores, ignore_index=True),
        src=tmp_path,
        entries=entries,
        tags=TAGS,
        source=tmp_path,
        out=tmp_path / "result",
        smoke=True,
        steps=2048,
        old=dict(sources={}, controls={}),
    )
    job.controls = duration_controls(job.scores, HEAD)
    config = tmp_path / "test.yaml"
    config.write_text("{}")
    args = SimpleNamespace(config=config)
    phase.execute(args, job)
    receipt = read_json(job.out / "complete.json")
    assert receipt["status"] == "complete" and not receipt["test_evaluated"]
    for name, digest in receipt["sha256"].items():
        assert sha(job.out / name) == digest

    def read(name):
        """Load one synthetic result table."""
        return pd.read_csv(job.out / (name + ".tsv"), sep="\t")

    for stage, count in zip(phase.PRIORITIES, [8, 8, 16, 64, 40, 8], strict=True):
        assert len(read(stage + "_reads")) == count
    frames = read("p1_frames")
    assert len(frames) == 68 and frames.end_sample.max() == 74
    assert frames[frames.read_id == "xyz"].groupby("model").phase.sum().eq(4).all()
    assert "__FRAME_DATA__" not in (job.out / "p1_gate.html").read_text()
    assert set(read("p3_reads").prefix) == {"real", "zero"}
    assert set(read("p3_reads").shift_frames) == {1, 2, 3, 4}
    p4 = read("p4_reads")
    assert np.allclose(
        p4[p4.layer == "block4"].gate_gap, read("p0_reads").odd_minus_even, atol=1e-6
    )
    with pytest.raises(FileExistsError):
        phase.execute(args, job)

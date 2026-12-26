"""Read-free CPU tests of phase-aware coordinates, dose curves and reports."""

import sys
from types import SimpleNamespace

import closure
import frozen
import numpy as np
import pandas as pd
import pytest
import torch
from closure_scores import benefits
from cohort import LABEL, read_json, sha
from interventions import streams
from odd_regions import boundary, platform_mask, profile, support
from perturb import forward
from phase_replay import frame_table
from repeat_probe import COPIES, decompose, repeat_plan
from replay import status
from test_limits import HEAD
from tracking import TAGS

from holypoly.models.model import HolypolyModel
from tests.isolated.helpers import tiny_v5_basecaller


def test_cli_and_paths(tmp_path, monkeypatch):
    """Opt in explicitly, refuse symlinks, existing results and raw roots."""
    cmd = ["closure.py", "P3", "--source", "prior", "--name", "next"]
    monkeypatch.setattr(sys, "argv", cmd)
    assert not closure.options().run
    for extra in (["--run", "--dry-run"], ["--source", "../old"], ["--train"]):
        monkeypatch.setattr(sys, "argv", cmd + extra)
        with pytest.raises(SystemExit):
            closure.options()
    raw = tmp_path / "data"
    raw.mkdir()
    link = tmp_path / "link"
    link.symlink_to(raw)

    def dest(path):
        """Request a synthetic output."""
        return closure.output_path(path, tmp_path, raw, None, raw, "next")

    target = dest(tmp_path / "results")
    target.mkdir(parents=True)
    for path in (link, raw, tmp_path / "results"):
        with pytest.raises(ValueError):
            dest(path)


def test_regions():
    """Measure only odd raw bins, even when the final odd bin is partial."""
    row = SimpleNamespace(
        Index="toy",
        chunk_start_sample=100,
        chunk_end_sample=144,
        nominal_length_nt=150,
        valid_frames=8,
        alpha=2.0,
        nt_per_unit=0.5,
        matching_spans="[[109,130],[142,144]]",
        sample_rate_hz=5000,
        cross_head_platform=False,
        uncertain_boundary=True,
        right_edge_unknown=True,
        multiple_platforms=True,
    )
    g = np.array([0.0, 1.0, 0.2, 1.0])
    mask = platform_mask(row)
    stats, events = profile(row, g, 6)
    assert (
        stats["closed_n"] == 2
        and stats["internal"]
        and stats["deficit_nt"] == pytest.approx(1.8)
    )
    assert [(v["start_sample"], v["end_sample"], v["region"]) for v in events] == [
        (106, 112, "left"),
        (130, 136, "internal"),
    ]
    stats, bins = support(row, g, 6, mask, np.arange(44))
    assert bins.mean_pa.tolist() == [8.5, 20.5, 32.5, 42.5]
    assert bins.platform_fraction.tolist() == [0.5, 1.0, 0.0, 1.0]
    assert stats["inside_deficit_nt"] == 0.5 and stats[
        "outside_deficit_nt"
    ] == pytest.approx(1.3)
    edges = boundary(row, g, 6, mask)
    assert (
        edges["left_inside_ms"] == pytest.approx(2.4) and edges["right_inside_ms"] == 0
    )
    assert boundary(row, g * 0, 6, mask)["reason"] == "all_closed"
    assert boundary(row, g, 6, ~np.ones(44, dtype=bool))["reason"] == "no_platform"
    row.matching_spans = "[[100,120],[118,140]]"
    with pytest.raises(ValueError):
        platform_mask(row)


def test_alignment():
    """Reconstruction detects loss on unchanged original frames separately."""
    base = (np.array([0.0, 1.0, 0.0, 1.0, 0.0]), np.full(5, 2.0))
    after = (np.array([0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0]), np.full(7, 2.0))
    x = decompose(base, after, 2, 2, 0.5)
    assert x["inserted_nt"] == 1 and x["retained_delta_nt"] == -1
    assert x["odd_original_drop"] == 0.5 and x["suffix_delta_nt"] == 0
    with pytest.raises(ValueError):
        decompose(base, after, 1, 2, 0.5)


def test_weak_comparison():
    """Separate a tolerance rescue, a loss, and an excluded regression failure."""
    df = pd.DataFrame(
        dict(
            read_id=["a", "b", "c"],
            nominal_length_nt=150,
            label_source=LABEL,
            valid_frames=300,
            s_local=10.0,
            quality_tier="tier_2",
            half_match=False,
            model="c5",
            predicted_nt=[150.0, 110.0, 0.0],
            floor_nt=[200.0, 150.0, 150.0],
            label_status="poly_present",
            shared_status=["poly_present", "poly_present", "failure"],
            failure_reason=["", "", "failed"],
            failure=[False, False, True],
            zero=False,
            rate_correction_nt=0.0,
        )
    )
    summary = benefits(df)["p4_summary"].iloc[0]
    assert summary.rescued10 == summary.lost10 == summary.failures == 1
    assert summary.model_abs_nt == 20 and summary.gain_nt == 5


@torch.no_grad()
def test_end_to_end(tmp_path, monkeypatch):
    """Run synthetic source frames and all six analyses through the real CPU heads."""
    torch.manual_seed(14)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(closure, "setup", lambda *args: "cpu")
    width = 3600
    plan = dict(
        batch=2,
        model_config=HEAD,
        training_seed=1,
        settings=dict(chunk_size_samples=width),
        standardisation=dict(mean=90.0, stdev=20.0),
    )
    rows = pd.DataFrame(
        dict(
            nominal_length_nt=[0, 150],
            label_source=LABEL,
            pod5_file_id="toy",
            quality_tier="tier_3",
            speed_reliability="stable",
            label_status=["zero_nt", "poly_present"],
            chunk_start_sample=0,
            chunk_end_sample=[72, 903],
            valid_frames=[12, 151],
            nt_per_unit=0.5,
            s_local=12.0,
            sample_rate_hz=5000,
            matching_spans=["[]", "[[0,903]]"],
            cross_head_platform=False,
            multiple_platforms=False,
            right_edge_unknown=True,
            uncertain_boundary=True,
        ),
        index=pd.Index(["a", "b"], name="read_id"),
    )
    spec = repeat_plan(rows, plan)
    assert spec.supported.tolist() == [False, True]
    raw = np.zeros((2, width), dtype="float32")
    y = np.random.default_rng(1).normal(size=975).astype("float32")
    raw[0, :72], raw[1, :903] = y[:72], y[72:]
    (tmp_path / "cache").mkdir()
    cache = tmp_path / "cache" / "toy.npz"
    np.savez(cache, read_ids=["a", "b"], offsets=[0, 72, 975], signal=y)
    entries = [dict(path="toy", name=cache.name, count=2, sha256=sha(cache))]
    models = {}
    frame_parts = []
    score_parts = []
    for tag in TAGS:
        head = dict(HEAD, rate_beta=0 if tag in ("c2", "c5") else 0.25)
        model = HolypolyModel(tiny_v5_basecaller(), **head).eval().requires_grad_(False)
        models[tag] = model
        output = forward(model, raw, np.array([72, 903]), torch.tensor([12.0, 12.0]))
        obs = streams(output.length, np.array([12, 151]))
        frame_parts.append(frame_table(tag, rows, obs, 6))
        calls = status(output)
        pred = output.length.length_nt.numpy()
        gate = np.array([g.sum() for g, _ in obs])
        scores = rows.reset_index().assign(
            model=tag,
            shared_status=calls,
            zero=calls == "zero_nt",
            failure=calls == "failure",
            failure_reason="",
            predicted_nt=pred,
            gate_sum=gate,
            alpha=0.83,
            half_match=False,
            floor_nt=np.array([6, 75]) * 0.83 * 0.5,
            rate_correction_nt=np.zeros(2),
            raw_duration_nt=np.array([72, 903]) / 12,
        )
        score_parts.append(scores)
    frames = pd.concat(frame_parts, ignore_index=True)
    scores = pd.concat(score_parts, ignore_index=True)
    closure.validate_frames(frames, rows, scores)
    with pytest.raises(ValueError):
        closure.validate_frames(frames.assign(phase=0), rows, scores)
    monkeypatch.setattr(frozen, "restore", lambda job, tag, device: models[tag])
    cfg = tmp_path / "toy.yaml"
    cfg.write_text("{}")
    (tmp_path / "complete.json").write_text("{}")
    job = SimpleNamespace(
        out=tmp_path / "result",
        root=tmp_path,
        src=tmp_path,
        steps=2048,
        tags=TAGS,
        stages=closure.PRIORITIES,
        scores=scores,
        frames=frames,
        smoke=True,
        panel=rows.assign(alpha=0.83, shared_status=status(output), half_match=False),
        entries=entries,
        plan=plan,
        spec=spec,
        phase=dict(controls={}, sources={}, validation_order="test", validation_n=2),
    )
    closure.execute(SimpleNamespace(config=cfg), job)
    done = read_json(job.out / "complete.json")
    assert done["status"] == "complete" and not done["test_evaluated"]
    for k, digest in done["sha256"].items():
        assert sha(job.out / k) == digest
    doses = pd.read_csv(job.out / "p3_reads.tsv", sep="\t")
    assert len(doses) == len(COPIES) * 2 * len(TAGS)
    assert doses[~doses.supported].predicted_nt.isna().all()
    assert (
        doses[doses.supported]
        .groupby("model")
        .added_samples.sum()
        .eq(288 * sum(COPIES))
        .all()
    )
    assert len(pd.read_csv(job.out / "p4_panel.tsv", sep="\t")) == 2
    assert len(pd.read_csv(job.out / "p5_summary.tsv", sep="\t")) == 12

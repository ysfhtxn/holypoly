"""CPU-only fixtures for the six diagnostics. No training or external files."""

import sys

import numpy as np
import pandas as pd
import pytest
import torch
from archives import decompose, rates
from cohort import NT
from context import options
from paired import MODELS, paired_batch
from platforms import select
from probes import (
    EXTENSIONS,
    GAPS,
    GPU,
    POSITIONS,
    alter,
    batch,
    measure,
    summarize,
    treatments,
)
from replay import status
from test_limits import HEAD
from test_physics import synthetic

from holypoly.models.model import HolypolyModel
from tests.isolated.helpers import tiny_v5_basecaller


def examples(tmp_path):
    """Use a native partial frame and one excluded read in the same batch."""
    panel, path, plan = synthetic(tmp_path)
    rows = select(panel, plan, path)
    rng = np.random.default_rng(7)
    raw = np.zeros((2, 3600), dtype=np.float32)
    raw[0, :989] = rng.normal(size=989)
    raw[1, :1200] = rng.normal(size=1200)
    heads = rng.normal(size=(2, 576)).astype(np.float32)
    return rows, raw, heads, plan


def test_splice(tmp_path):
    """Place the same background at three positions while preserving both sides."""
    rows, x, h, _ = examples(tmp_path)
    old = x.copy()
    indices = []
    for pos in POSITIONS:
        new, lengths, cuts, reasons = alter(x, h, rows, ("background", pos, 8), 6)
        assert lengths.tolist() == [989 + 48, 1200]
        assert reasons == ["", "no_matched_platform"]
        at = cuts[0] * 6
        assert np.array_equal(new[0, at : at + 48], h[0, 264:312])
        assert np.array_equal(np.r_[new[0, :at], new[0, at + 48 : 1037]], x[0, :989])
        assert np.array_equal(new[1], x[1])
        indices.append(at)
    assert indices[0] < indices[1] < indices[2]
    new, lengths, _, _ = alter(x, h, rows, ("zero", "after", 96), 6)
    assert np.array_equal(new, x) and lengths[0] == 990 + 576
    new, lengths, _, reasons = alter(
        x[:, :1200], h, rows, ("repeat", "previous", 96), 6
    )
    assert reasons[0] == "insufficient_padding" and np.array_equal(new, x[:, :1200])
    assert np.array_equal(old, x)


def test_alignment():
    """Check direction, insertion mass and handling of sides without valid frames."""
    old = (np.ones(90), np.ones(90))
    new = (np.r_[np.ones(36), np.zeros(4), np.full(54, 0.2)], np.ones(94))
    obs = measure(old, new, 36, 4, 0.5)
    assert obs["left_delta"] == 0 and obs["block_nt"] == 0
    assert np.isclose(obs["far_right_delta"], -0.8) and np.isclose(
        obs["delta_nt"], -21.6
    )
    shifted = measure(old, old, 0, 0, 0.5)
    assert np.isnan(shifted["block_gate"]) and shifted["delta_nt"] == 0
    with pytest.raises(ValueError, match="unpaired"):
        measure(old, old, 30, 2, 1.0)


@torch.no_grad()
def test_all_gpu_probes(tmp_path):
    """Use synthetic v5 models and require exact equality of replayed anchors."""
    rows, raw, heads, plan = examples(tmp_path)
    torch.manual_seed(7)
    models = [
        HolypolyModel(tiny_v5_basecaller(), **HEAD).eval().requires_grad_(False)
        for _ in MODELS
    ]
    refs = {}
    for tag, model in zip(MODELS, models, strict=True):
        mask = torch.arange(raw.shape[1])[None, :] >= torch.tensor([989, 1200])[:, None]
        native = model.forward_poly(
            torch.from_numpy(raw[:, None, :]), mask, s_local=torch.tensor([11.0, 12.0])
        )
        y = native.length
        refs[tag] = rows.assign(
            predicted_nt=y.length_nt.numpy(),
            gate_sum=(y.frame_poly_prob * y.valid_mask).sum(1).numpy(),
            alpha=float(y.alpha),
            shared_status=status(native),
        )
    frames, _, _ = paired_batch(models, rows, raw, refs, HEAD, "cpu")
    args = (
        models[0],
        "original",
        rows,
        raw,
        heads,
        frames.groupby("read_id"),
        refs["original"],
        plan,
        GPU,
        "cpu",
    )
    df = pd.DataFrame(batch(*args))
    assert len(treatments(GPU)) == 40
    assert len(df) == len(rows) * (
        2 * len(GAPS) + 4 * len(POSITIONS) + len(EXTENSIONS) + 5
    )
    for stage, part in df.groupby("stage"):
        summarize(part, stage, tmp_path)
    good = df[df.reason.eq("")]
    assert np.allclose(good.delta_nt, good.block_nt + good.retained_delta_nt)
    assert good[good.kind.eq("shift_only")].added_frames.eq(0).all()
    pair = pd.read_csv(tmp_path / "p0_paired.tsv", sep="\t")
    assert pair.paired_n.eq(1).all()
    curve = pd.read_csv(tmp_path / "p2_reads.tsv", sep="\t")
    supported = curve[curve.supported]
    assert np.allclose(
        supported.marginal_gate * np.diff(np.r_[0, supported.frames]),
        np.diff(np.r_[0, supported.gate_mass_delta]),
    )
    refs["original"]["predicted_nt"] += 2
    with pytest.raises(ValueError, match="prediction drift"):
        batch(*args)


def test_duration():
    """Isolate timing and duration effects and avoid imputing a missing platform."""
    df = pd.DataFrame(
        {
            NT: [100] * 4,
            "platform_samples": [1200, 1440, 0, 1800],
            "s_local": [10, 12, 12, 1],
            "s_train_median": 12,
            "s_nearest2": 11,
            "s_head_median": 10,
            "s_whole_read": 12,
        }
    )
    obs = decompose(df, [4, 60])
    assert np.allclose(obs.duration_effect_nt[:2], [0, 20])
    assert np.allclose(obs.speed_effect_nt[:2], [20, 0])
    assert obs.reason[2] == "no_matched_platform" and np.isnan(obs.physical_nt[2])
    assert obs.physical_nt[3] == 450
    assert np.isclose(obs.speed_effect_nt[3] + obs.duration_effect_nt[3], 350)


def test_rate_comparison(tmp_path):
    """Report zero, failure and paired differences at their actual denominators."""
    df = pd.DataFrame(
        {
            NT: [0, 100, 150],
            "pod5_file_id": "toy",
            "quality_tier": "a",
            "speed_reliability": "stable",
            "label_status": ["zero_nt", "poly_present", "poly_present"],
            "target_nt": [0, 100, 150],
            "predicted_nt": [1.0, 80.0, 140.0],
            "gate_sum": 10.0,
            "alpha": 0.8,
            "rate_correction_nt": 0.0,
        }
    )
    orig = df.assign(shared_status=df.label_status)
    fixed = df.assign(
        predicted_nt=[1.0, 95.0, 153.0],
        shared_status=["zero_nt", "poly_present", "failure"],
    )
    rates(dict(original=(orig, 0.1), fixed=(fixed, 0.12)), orig.iloc[1:], tmp_path)
    summary = pd.read_csv(tmp_path / "p5_summary.tsv", sep="\t")
    obs = summary.query(
        "model=='fixed' and scope=='validation' and stratum=='all'"
    ).iloc[0]
    assert (
        obs.n == 3 and obs.zero_calls == 1 and obs.failures == 1 and obs.paired_n == 2
    )
    assert np.isclose(obs.within_10_pct, 200 / 3) and obs.paired_delta_abs_nt == -7.5


def test_options(monkeypatch):
    """Require explicit opt-in, prevent traversal and keep smoke GPU-only."""
    base = ["context.py", "all", "--source", "example", "--name", "isolated"]
    monkeypatch.setattr(sys, "argv", base)
    args, stages = options()
    assert not args.run and len(stages) == 6
    for command in [
        base + ["--smoke"],
        base[:-1] + ["../outside"],
        base + ["--dry-run", "--run"],
    ]:
        monkeypatch.setattr(sys, "argv", command)
        with pytest.raises(SystemExit):
            options()

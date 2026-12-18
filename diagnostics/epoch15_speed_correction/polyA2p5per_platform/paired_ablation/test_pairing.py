"""Synthetic schedules, pairing, shifts, fractions and crossed seed effects."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from evaluate import FIELDS, describe
from intervention import schedule, speeds, translate
from paired_data import CFG
from paired_stats import (
    NBOOT,
    NT,
    VARIANTS,
    arrange,
    bootstrap,
    comparisons,
    individual,
    read_weights,
    summaries,
)
from train_paired import verify


@pytest.mark.parametrize("length", [1, 11, 12, 13, 600, 11988, 11989, 12000])
def test_schedule(length):
    """A given ID has one anchored and one shifted visit if it can be moved."""
    room = (12000 - length) // 12
    for key in range(10):
        moves = [schedule(str(key), length, CFG["seeds"][0], epoch) for epoch in [1, 2]]
        assert sum(delta > 0 for delta, _ in moves) == int(room > 0)
        for delta, mode in moves:
            assert 0 <= delta <= room
            assert mode != "near" or delta <= 40
    with pytest.raises(ValueError):
        schedule("test", 12001, 3, 1)


def test_full_signal():
    """Partial frames and leading padding round-trip exactly in raw samples."""
    n = torch.tensor([13, 47, 21])
    source = torch.zeros(3, 1, 60)
    pad = torch.arange(60)[None] >= n[:, None]
    source[:, 0][~pad] = torch.arange(81, dtype=torch.float32) + 1
    b = SimpleNamespace(signal=source, raw_padding_mask=pad, raw_lengths_samples=n)
    moved = translate(b, [3, 1, 2])
    for i, start in enumerate((36, 12, 24)):
        assert torch.equal(moved[i, 0, start : start + n[i]], source[i, 0, : n[i]])
        assert torch.count_nonzero(moved[i]) == n[i]
    with pytest.raises(ValueError):
        translate(b, [4, 1, 1])


def test_speed():
    """Only the geometric-mean denominator changes; never silently impute failures."""
    assert speeds(CFG["s0"]) == [CFG["s0"]] * 2
    assert speeds(16) == pytest.approx([16, np.sqrt(16 * CFG["s0"])])
    assert speeds(100)[1] == pytest.approx(np.sqrt(100 * CFG["s0"]))
    for bad in [0, -1, float("nan")]:
        with pytest.raises(ValueError):
            speeds(bad)


def test_matched():
    """Swapping a single denominator hash breaks the factorial pairing."""
    records = []
    for key, (move, half) in CFG["arms"].items():
        records.append(
            dict(
                seed=CFG["seeds"][0],
                arm=key,
                epoch=2,
                positions=move,
                speed=half,
                order="a",
                seq_order="b",
                length="c",
                valid_frames=100,
            )
        )
    verify(records)
    records[-1]["speed"] = False
    with pytest.raises(AssertionError):
        verify(records)


def test_frame_accounting():
    """Shifting the same physical frames produces no frame-level differences."""
    torch.manual_seed(91)
    g = torch.rand(2, 11)
    r = torch.rand(2, 11)
    t = torch.zeros(2, 3)
    counts = torch.tensor([4, 8])
    raw = torch.tensor([12.0, 8.0])
    first, cache = describe(
        [(t, g, r)], torch.zeros(2, dtype=torch.long), counts, None, raw
    )
    alt, _ = describe(
        [(t, g.roll(3, 1), r.roll(3, 1))], torch.full((2,), 3), counts, cache, raw
    )
    assert torch.equal(first, alt)
    assert not alt[0, :, -4:].any()
    assert alt[0, 0, FIELDS.index("g0")] == g[0, :2].mean()
    assert alt[0, 1, FIELDS.index("r2")] == r[1, 6:8].mean()


def test_contrast_and_resampling():
    """Known interaction survives resampling; group weights remain balanced."""
    z = np.zeros((21, 12, 7, len(FIELDS)))
    z[:, :, :, 0] = np.arange(21)[:, None, None]
    z[:, :, :, 1] = 2 * z[:, :, :, 0]
    y, status = arrange(z)
    assert y.shape == (10, 5, 12, 7)
    assert np.all(y[VARIANTS.index("D"), 0] == 8)
    assert np.all(y[VARIANTS.index("C_raw"), 2] == 11)
    assert np.all(y[VARIANTS.index("A_half"), 1] == 10)
    part = pd.DataFrame({NT: [40] * 4 + [60] * 8, "file": [1, 2] * 6})
    rng = np.random.default_rng(438)
    weights = read_weights(part, rng, True)
    assert np.allclose(weights[:, :4].sum(1), 0.5)
    seed_weights = np.full((NBOOT, 5), 0.2)
    y.fill(50)
    y[VARIANTS.index("D")] += 3
    part[NT] = 40
    est = summaries(y, status, part[NT].to_numpy())
    draws = bootstrap(y, status, part, rng, seed_weights)
    assert np.allclose(draws["position_rms"], 0)
    result = next(
        row
        for row in comparisons(est, draws, "40")
        if row["metric"] == "mae" and row["contrast"] == "interaction"
    )
    assert np.allclose([result["delta"], result["lo"], result["hi"]], 3)


def test_failure_retained():
    """Every model must keep the failure row separate from a valid zero."""
    frame = pd.DataFrame(
        {
            "read_id": ["a", "b"],
            "file": 13,
            "start": 0,
            "end": 20,
            NT: [0, 20],
            "label_source": "synthetic",
            "s_local": [10, np.nan],
            "timing": ["ok", "missing"],
            "is_long": False,
            "mean_q": 29,
        }
    )
    result = individual(frame, frame.iloc[:1], np.zeros((21, 1, 7, len(FIELDS))))
    assert len(result) == 42
    missing = result[result.status.eq("failure")]
    assert len(missing) == 21 and missing.predicted_length_nt.isna().all()
    assert result[result.status.eq("ok")].predicted_length_nt.eq(0).all()


def test_end_to_end_guardrails(monkeypatch):
    """Check all comparisons with synthetic errors, failures and a risk signal."""
    from pathlib import Path
    from unittest.mock import MagicMock

    import paired_stats as stats
    from audit import assess

    labels = np.repeat(CFG["nt"], 3)
    all_reads = pd.DataFrame(
        {
            "read_id": [f"mock_{i}" for i in range(len(labels))],
            "file": 13,
            "start": 0,
            "end": 48,
            NT: labels,
            "label_source": "synthetic",
            "s_local": 12.0,
            "timing": "ok",
            "is_long": labels >= 100,
            "mean_q": 33,
        }
    )
    all_reads.loc[3, "timing"] = "missing"
    ok = all_reads.loc[all_reads.timing == "ok"].reset_index(drop=True)
    target = ok[NT].to_numpy()
    data = np.zeros((21, len(ok), 7, len(FIELDS)))
    for i, run in enumerate(stats.RUNS):
        bad = run == "zero" or run.endswith(("A", "B"))
        data[i, :, :, :2] = (target + np.where(target > 0, 15 if bad else 3, 0))[
            :, None, None
        ]
        data[i, :, :, 2] = (target == 0)[:, None]
        if bad:
            data[i, :, 1, :2] += 8
        if run.endswith("D"):
            data[i, 0, :, :2] = 14
    dest = MagicMock()
    dest.exists.return_value = False
    tables = {}
    monkeypatch.setattr(stats, "predictions", lambda *args: (all_reads, ok, data))
    monkeypatch.setattr(stats, "NBOOT", 15)
    monkeypatch.setattr(stats, "check_output", lambda _: dest)
    monkeypatch.setattr(stats, "digest", lambda _: "synthetic")
    monkeypatch.setattr(
        stats, "write", lambda p, rows: tables.update({p.name: pd.DataFrame(rows)})
    )
    dest.__truediv__.side_effect = lambda name: (
        MagicMock() if name == "stats.json" else Path(name)
    )
    stats.run(Path("synthetic"), "final", None)
    metrics = tables["metrics.tsv"]
    assert metrics.loc[metrics.group.eq("macro"), "missing"].eq(1).all()
    checks = pd.DataFrame(assess(metrics, tables["contrasts.tsv"])).set_index(
        "contrast"
    )
    assert checks.loc["speed_left", "macro_mae_delta"] == pytest.approx(-12)
    assert checks.loc["speed_left", "macro_both_improved"] == 5
    assert checks.loc["speed_left", "mechanism"]
    assert checks.loc["D_vs_A", "zero_gt10_flag"] == "alert"
    assert checks.loc["speed_left", "zero_gt10_flag"] == "within_sample_limit"
    assert not checks.loc["position_original", "macro_pass"]
    contrasts = tables["contrasts.tsv"].copy()
    idx = contrasts.contrast.eq("speed_left") & contrasts.metric.eq("within10")
    contrasts.loc[idx, [str(i) for i in CFG["seeds"]]] = 1e-16
    check = next(
        row for row in assess(metrics, contrasts) if row["contrast"] == "speed_left"
    )
    assert check["macro_both_improved"] == 0


def test_replay_alignment_and_mismatch():
    """Reordered historical IDs must match at every layout before acceptance."""
    from audit import GRID, verify_replay

    original = pd.DataFrame(
        {
            "read_id": ["test_a", "test_b"],
            "file": 7,
            NT: [20, 60],
            **{name: [20.0, 58.5] for name in GRID},
        }
    )
    current = original.iloc[::-1].rename(columns={name: name + "_nt" for name in GRID})
    current["run"] = "zero"
    current["status"] = "ok"
    assert all(x == 0 for x in verify_replay(current, original).values())
    current.loc[1, "right_nt"] += 1.0
    with pytest.raises(AssertionError):
        verify_replay(current, original)


def test_shifted_status_and_gate():
    """A status flip can correct an error or introduce one independently of gate."""
    from evaluate import POSITIONS
    from position_checks import responses

    x = np.zeros((21, 2, 7, len(FIELDS)))
    x[2, :, POSITIONS.index("center"), FIELDS.index("status")] = 1
    x[2, :, POSITIONS.index("left"), FIELDS.index("g0")] = 0.5
    res = responses(x, np.array([0, 20]), "center")
    index = VARIANTS.index("B")
    assert res["flip"][index, 0].all()
    assert res["wrong_shifted"][index, 0].tolist() == [False, True]
    assert (res["gate_first"][index, 0] == -0.5).all()
    assert not res["flip"][index, 1:].any()


def test_independent_batch_replay(monkeypatch):
    """Retain a cross-batch discrepancy while rejecting a matched-batch mismatch."""
    from pathlib import Path

    import audit
    from audit import GRID

    sample = pd.DataFrame({"read_id": ["toy"], "file": [11], NT: [20]})
    before = sample.assign(**{k: [30.01] for k in GRID})
    now = sample.assign(
        **{k + "_nt": [29.99] for k in GRID}, run="zero", status="ok", shared_status=0
    )

    def make_batch(value):
        """Represent one synthetic row in the native batch-check schema."""
        return pd.DataFrame(
            {
                "read_id": ["toy"],
                **{k: [value] for k in GRID},
                **{k + "_status": [0] for k in GRID},
            }
        )

    data = {
        "batch_4.tsv": make_batch(30.01),
        "batch_8.tsv": make_batch(29.99),
        "paired.tsv": pd.DataFrame(
            {"read_id": "toy", "arm": list(GRID), "shared_status": 0}
        ),
    }
    info = {
        "files": {},
        "script": "hash",
        "old": "hash",
        "current": "hash",
        "tables": {"paired": "hash"},
    }
    monkeypatch.setattr(audit, "read", lambda _: info)
    monkeypatch.setattr(audit, "digest", lambda _: "hash")
    monkeypatch.setattr(audit.pd, "read_csv", lambda p, **kw: data[p.name])
    path = Path("synthetic/review/tables")
    check = audit.verify_batches(path, now, path, before)
    diff = check["between_batch_sizes"]["left"]
    assert diff["outside_bound"] == diff["high10_changes"] == 1
    assert diff["within_changes"]["10"] == 1
    data["batch_8.tsv"].loc[0, "center"] = 32.0
    with pytest.raises(AssertionError):
        audit.verify_batches(path, now, path, before)

"""CPU-only synthetic archive tests for the six offline contrasts."""

import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from boundaries import context
from cohort import NT
from counterfactual import components, denominator, intervention, policies
from diagnose import ALL, evaluate, options

PLAN = dict(
    model_config=dict(poly_stride=6, rate_beta=0.25, s_local_clamp=[4, 60]),
    settings=dict(
        calibration=dict(sample_rate_hz=5000), rules=dict(speed_log_sd_limit=0.15)
    ),
    train_median=12.0,
)
ARGS = SimpleNamespace(ramp_ms=(300, 500), gate_mix=0.1, rate_mix=0.25)


def examples():
    """Four distinct shortfall cases, a zero and a nominal in-band candidate."""
    frames = np.array([200, 280, 300, 400, 120, 40])
    speed = np.array([12, 12, 12, 12, 18, 12])
    rate = np.array([1.0, 0.9, 1.0, 1.0, 1.0, 1.0])
    gate = np.array([1.0, 1.0, 0.8, 0.6, 1.0, 0.0])
    length = frames * 6 / speed
    df = pd.DataFrame(
        {
            NT: [150, 150, 150, 150, 40, 0],
            "alpha": 1.0,
            "s_local": speed,
            "chunk_start_sample": 600,
            "chunk_end_sample": 600 + frames * 6 - 1,
            "valid_frames": frames,
            "gate_sum": frames * gate,
            "gate_all_open_nt": rate * length,
            "predicted_nt": rate * length * gate,
            "prediction_nt": rate * length * gate,
            "rate_correction_nt": (rate - 1) * length * gate,
            "speed_log_sd": 0.15,
            "speed_reliability": ["variable", "stable"] * 3,
            "reliability_weight": 0.5,
            "quality_tier": "toy",
            "shared_status": ["poly_present"] * 4 + ["failure", "zero_nt"],
            "label_status": ["poly_present"] * 5 + ["zero_nt"],
            "label_source": "toy",
        },
        index=pd.Index(list("abcdef"), name="read_id"),
    )
    return components(df, PLAN)


def probes():
    """Use a partially filled last frame and controlled head and encoder effects."""

    def obs(value, gate, n):
        """Original candidate a has 200 frames at 12 samples per nt."""
        return dict(
            read_id="a",
            nominal_length_nt=150,
            original_nt=100,
            original_status="poly_present",
            shared_status="poly_present",
            reason="",
            prediction_nt=value,
            delta_nt=value - 100,
            abs_delta_nt=abs(value - 100),
            gt10=int(abs(value - 100) > 10),
            status_changed=0,
            valid_samples=n,
            gate=gate,
            gate_change=gate - 1,
        )

    shifted = pd.DataFrame(
        [dict(obs(90, 0.9, 1224), stage="p2", shift_ms=-5, shift_samples=-25)]
    )
    rows = []
    for width, prefix, kind, val in [
        (2400, 0, "padding", 100),
        (2400, 576, "zero_crop", 101),
        (3600, 0, "padding", 101),
        (3600, 576, "zero_crop", 102),
        (3600, 1200, "zero_crop", 105),
        (3600, 1200, "history_crop", 85),
        (3600, 1200, "history_full", 86),
    ]:
        full = kind == "history_full"
        data = obs(val, 1, 1199 + (prefix if full else 0))
        if full:
            data["shared_status"] = "zero_nt"
        rows.append(
            dict(
                data, stage="p5", kind=kind, width_samples=width, prefix_samples=prefix
            )
        )
    return {"p3": shifted, "p4": pd.DataFrame(rows)}


def test_six(tmp_path):
    """Check full result schema, weak-reference transitions and exact decompositions."""
    df = examples()
    prior = dict(shift_ms=[-5], widths_samples=[2400, 3600])
    evaluate(ALL, df, df.iloc[:1], probes(), prior, PLAN, ARGS, tmp_path)

    def read(stage, suffix="summary"):
        """Read only the newly written toy outputs."""
        return pd.read_csv(tmp_path / f"{stage}_{suffix}.tsv", sep="\t")

    for name, n in (("p0", 11), ("p1", 7), ("p5", 16)):
        summary = read(name)
        all_rows = summary[summary.group == "all"]
        assert len(all_rows) == n and all_rows.n.eq(6).all()
        assert all_rows.failure.eq(1).all() and all_rows.status_zero.eq(1).all()
        assert np.allclose(
            6 * (all_rows.within10 - all_rows.within10.iloc[0]),
            all_rows.gained10 - all_rows.lost10,
        )
    assert read("p0", "reads").nt_median_100.iloc[4] == 60
    cap = read("p2").iloc[0]
    assert (
        cap.under10 == 4
        and cap.below_even_at_cap == 1
        and cap.below_at_current_rate == 1
    )
    assert cap.in_band_if_open == cap.overshoot_if_open == 1
    row = read("p3", "reads").iloc[0]
    assert row.frames == 204 and row.duration_delta_nt == 2
    assert np.isclose(row.gate_delta_nt, -10.2) and np.isclose(row.rate_delta_nt, -1.8)
    pairs = read("p4", "reads").query("width_samples==3600").set_index("contrast")
    assert pairs.loc["encoder_content", "delta_nt"] == -20
    assert pairs.loc["head_support", "status_changed"] == 1
    assert pairs.loc["total", "delta_nt"] == -14


def test_integral_and_no_label_use():
    """Verify the interaction term against a direct per-frame calculation."""
    gate = np.array([0.4, 0.8, 0.3])
    rate = np.array([0.9, 0.85, 1.2])
    data = pd.DataFrame(
        dict(
            prediction_nt=[gate @ rate],
            gate_all_open_nt=[rate.sum()],
            gated_nt=[gate.sum()],
            duration_nt=[len(gate)],
            s_used=[6],
        )
    )
    observed = intervention(data, 9, 0.1, 0.25)
    assert np.isclose(
        observed.iloc[0], (0.9 * gate + 0.1) @ (0.75 * rate + 0.25) * 6 / 9
    )
    df = examples()
    orig = policies(df, PLAN, ARGS.ramp_ms)
    for key, value in policies(
        df.drop(columns=[NT, "label_status"]), PLAN, ARGS.ramp_ms
    ).items():
        assert value.equals(orig[key])
    assert np.allclose(denominator(df.s_local, 0.5, PLAN), np.sqrt(df.s_local * 12))
    assert orig["duration"].iloc[0] == 0 and orig["duration"].iloc[3] > 0.8


def test_reject_invalid_inputs(tmp_path):
    """Never drop corrupted or unpaired rows silently."""
    df = examples()
    with pytest.raises(ValueError, match="integral"):
        components(df.assign(gate_all_open_nt=1e5), PLAN)
    with pytest.raises(ValueError, match="missing history_full"):
        context(probes()["p4"].iloc[:-1], df.iloc[:1], PLAN, [2400, 3600], tmp_path)
    with pytest.raises(ValueError, match="weights"):
        policies(df.assign(reliability_weight=1), PLAN, ARGS.ramp_ms)


def test_cli(monkeypatch):
    """Keep runs opt-in and use a single safe output path component."""
    cmd = ["diagnose.py", "all", "--source", "example", "--name", "demo"]
    monkeypatch.setattr(sys, "argv", cmd)
    args, stages = options()
    assert stages == ALL and not args.run
    for extra in [
        ["--name", "../escape"],
        ["--dry-run", "--run"],
        ["--ramp-ms", "400", "200"],
        ["--rate-mix", "2"],
    ]:
        monkeypatch.setattr(sys, "argv", cmd + extra)
        with pytest.raises(SystemExit):
            options()

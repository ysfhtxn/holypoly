"""Synthetic tests for archived-frame alignment, held-file selection and reporting."""

import sys
from types import SimpleNamespace

import experiment_q as cli
import numpy as np
import p_metrics as m
import pandas as pd
import pytest
import q_adapt as adaptive
import q_bounds as limits
from cohort import FILE, LABEL, NT, read_json, sha


def inputs():
    """Synthetic alternating pairs, an unpaired tail, zero and failure."""
    names = pd.Index(list("abcdefgh"), name="read_id")
    counts = np.array([21, 22, 123, 241, 81, 195, 201, 81])
    gate = np.concatenate([np.resize([1.0, 0.0], n) for n in counts])
    offsets = np.r_[0, counts.cumsum()]
    mass = np.add.reduceat(gate, offsets[:-1])
    ref = pd.DataFrame(
        dict(
            nominal_length_nt=[20, 0, 60, 150, 40, 100, 150, 40],
            model="d10",
            pod5_file_id=["one"] * 4 + ["two"] * 4,
            label_source=LABEL,
            label_status=["poly_present", "zero_nt"] + ["poly_present"] * 6,
            chunk_start_sample=0,
            chunk_end_sample=counts * 6,
            quality_tier="tier_2",
            speed_reliability="stable",
            focus=[False] * 6 + [True, False],
            status=["poly_present", "zero_nt"] + ["poly_present"] * 5 + ["failure"],
            shared_status=["poly_present"] * 7 + ["failure"],
            failure_reason=[""] * 7 + ["toy"],
            alpha=1.0,
            gate_sum=mass,
            gate_coverage=mass / counts,
            valid_frames=counts,
            s_used=6.0,
            predicted_nt=mass,
        ),
        index=names,
    )
    ref["combined_nt"] = ref.predicted_nt.mask(ref.status.eq("zero_nt"), 0).mask(
        ref.status.eq("failure")
    )
    near = np.array([0.95, 1.0, 1.05, 0.95, 1.05, 1.05, 0.95, 1.05])
    rate = np.repeat(near, counts)
    arms = {"d10": ref}
    corrected = mass + 0.5 * (counts // 2)
    for tag, factor in [(m.GLOBAL, 1.05), (m.NEAREST, near)]:
        arms[tag] = ref.assign(predicted_nt=mass * factor)
        arms["gate_" + tag] = ref.assign(
            predicted_nt=corrected * factor, gate_sum=corrected, fraction=0.5
        )
    arms["gate"] = ref.assign(predicted_nt=corrected, gate_sum=corrected, fraction=0.5)
    return ref, gate, rate, arms


def panel(tmp_path):
    """Prepare one mock V5-P source in memory."""
    frame = cli.responses(*inputs(), 6, 0.5)
    audit = frame[frame[NT].eq(150)].assign(
        cohort=["other_150", "short_at_both_speeds"],
        open_max_used_nt=[160.0, 120.0],
        open_max_original_nt=[140.0, 120.0],
        open_max_median_nt=[160.0, 120.0],
        open_max_nearest_nt=[132.0, 120.0],
        short_count=[1, 4],
        available_right_samples=0,
        right_room_short=[False, True],
        candidate_ms=230.0,
        right_edge_unknown=[1.0, np.nan],
        uncertain_boundary=True,
        internal_interruption=False,
        move_anomaly=False,
        multiple_platforms=False,
        cross_head_platform=False,
    )
    return SimpleNamespace(
        frame=frame,
        audit=audit,
        smoke=True,
        stride=6,
        stages=cli.PRIORITIES,
        source=tmp_path,
        source_hash="toy",
        origin=tmp_path,
        neighbors=2,
        out=tmp_path / "out",
        meta=dict(source_sha256="o", seed=4, p4_steps=512, input_plan={}),
    )


def test_options(monkeypatch):
    """Preflight is default. Prevent path traversal and ambiguous mode flags."""
    base = ["diag", "all", "--source", "previous", "--name", "new"]
    for stage in ("all", *cli.PRIORITIES):
        monkeypatch.setattr(sys, "argv", ["diag", stage, *base[2:]])
        args, stages = cli.options()
        assert not args.run and stages == (
            cli.PRIORITIES if stage == "all" else (stage,)
        )
    for extra in (
        ["--neighbors", "0"],
        ["--name", ".."],
        ["--source", "a/dir"],
        ["--dry-run", "--run"],
    ):
        monkeypatch.setattr(sys, "argv", base + extra)
        with pytest.raises(SystemExit):
            cli.options()


def test_alignment(tmp_path):
    """Check offsets, phase restart, tail conservation and replay drift rejection."""
    ref, gate, rate, arms = inputs()
    path = tmp_path / "frames.npz"
    np.savez(
        path,
        read_ids=np.asarray(ref.index, dtype=str),
        offsets=np.r_[0, ref.valid_frames.cumsum()],
        rate=rate.astype(np.float32),
    )
    with pytest.raises(ValueError, match="unaligned"):
        cli.aligned_vector(path, ref.iloc[::-1], "rate")
    frame = cli.responses(ref, gate, rate, arms, 6, 0.5)
    assert (
        frame.at["a", "constant_gain_nt"] == 10 and frame.at["a", "constant_nt"] == 11
    )
    assert frame.at["b", "constant_gain_nt"] == 11
    assert frame.at["a", "nearest_gain_nt"] == pytest.approx(9.5)
    rate[1] = 1.0
    with pytest.raises(ValueError, match="unexpected"):
        cli.responses(ref, gate, rate, arms, 6, 0.5)
    rate[1] = rate[0]
    arms["gate_" + m.NEAREST].loc["a", "predicted_nt"] += 2
    with pytest.raises(ValueError, match="response"):
        cli.responses(ref, gate, rate, arms, 6, 0.5)


def test_boundaries(tmp_path):
    """Check closed intervals, both endpoints, zero slope, failure and early calls."""
    df = panel(tmp_path).frame
    base = pd.Series([20.0, 12.0, 30.0, 160.0, 51.0, 89.0, 120.0, 40.0], index=df.index)
    slope = pd.Series([0.0, 3.0, 20.0, 30.0, 0.0, 0.0, 40.0, 0.0], index=df.index)
    result = limits.bounds(df, base, slope)
    assert result.at["a", "k_min"] == 0 and result.at["a", "k_max"] == 1
    assert result.at["c", "k_min"] == 1 and result.at["d", "k_max"] == 0
    assert (
        result.at["b", "early_reachable"] and result.at["b", "category"] == "above_min"
    )
    assert (
        result.at["f", "category"] == "below_max"
        and result.at["h", "category"] == "failure"
    )
    assert result.at["g", "k_min"] == 0.5 and result.at["g", "k_max"] == 1
    assert limits.peak_count(result) == 3
    assert limits.peak_count(result.loc[["b", "e", "h"]]) == 0
    crossing = pd.DataFrame({"k_min": [0, 0.5, 0.5], "k_max": [0.5, 0.5, 1]})
    assert limits.peak_count(crossing) == 3


@pytest.mark.parametrize("method", list(adaptive.INPUTS))
def test_no_leakage(tmp_path, method):
    """Unseen lengths and held-file labels never determine a local choice."""
    rows = panel(tmp_path).frame
    choices = adaptive.choose_local(rows, method, 128)
    assert choices.fit_max_nt.le(100).all() and choices.neighbors.eq(2).all()
    assert choices.fraction.isin(m.GRID).all()
    changed = rows.copy()
    changed.loc[changed[NT].eq(150), NT] = 500
    changed.loc[["b", "d", "g", "h"], "predicted_nt"] = 500
    changed["focus"] = ~rows.focus
    pd.testing.assert_frame_equal(choices, adaptive.choose_local(changed, method, 128))
    changed.loc[changed[FILE].eq("one"), NT] = 20
    held = adaptive.choose_local(changed, method, 128)
    pd.testing.assert_frame_equal(choices.iloc[:4], held.iloc[:4])
    with pytest.raises(ValueError, match="eligible"):
        adaptive.choose_local(rows.assign(nominal_length_nt=150), method, 128)


def test_calibration_is_local_and_deterministic(tmp_path):
    """Neighbors with opposite residuals need different fractions on a held file."""
    frame = panel(tmp_path).frame
    frame["signed_gap"] = [0, 0.1, 1, 1, 0, 1, 1, 0.1]
    frame["gate_coverage"] = 0.5
    frame.loc[["e", "f"], "predicted_nt"] = [40.0, 60.0]
    frame.loc[["e", "f"], "constant_gain_nt"] = 40.0
    out = adaptive.choose_local(frame, "phase", 1)
    assert out.at["a", "fraction"] == 0 and out.at["c", "fraction"] == 1
    pd.testing.assert_frame_equal(out, adaptive.choose_local(frame, "phase", 1))


def test_all_writers(tmp_path):
    """Verify all six reports, sign controls, missing evidence and output safety."""
    j = panel(tmp_path)
    args = SimpleNamespace(config=cli.HERE / "run.sh")
    cli.execute(j, args)
    done = read_json(j.out / "complete.json")
    assert not done["training"] and not done["test_evaluated"]
    assert all(sha(j.out / k) == v for k, v in done["sha256"].items())
    for stage in cli.PRIORITIES:
        assert (j.out / f"{stage}_summary.tsv").is_file()
    changes = pd.read_csv(j.out / "p4_changes.tsv", sep="\t")
    half = changes[changes.model.eq("half_negative")]
    assert np.allclose(
        half.applied_nt, half.rate_delta_nt * np.where(half.negative, 0.5, 1.0)
    )
    assert changes[changes.model.eq("no_negative")].applied_nt.ge(0).all()
    calls = pd.read_csv(j.out / "p4_reads.tsv", sep="\t")
    assert calls[calls.read_id.eq("b")].combined_nt.eq(0).all()
    assert calls[calls.read_id.eq("h")].combined_nt.isna().all()
    stats = pd.read_csv(j.out / "p5_summary.tsv", sep="\t")
    focus = stats[stats.cohort.eq("short_at_both_speeds")].iloc[0]
    assert focus.right_edge_unknown_missing == focus.d4_all_short == 1
    assert focus.right_edge_unknown_yes == 0
    with pytest.raises(FileExistsError):
        cli.execute(j, args)

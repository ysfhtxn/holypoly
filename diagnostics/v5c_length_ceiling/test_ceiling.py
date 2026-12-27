"""CPU-only checks of the stage IX equations, folds and file contracts."""

import json
import sys
from types import SimpleNamespace

import alpha_audit as alpha
import ceiling_metrics as metrics
import ceiling_study as cli
import numpy as np
import pandas as pd
import pytest
from cohort import FILE, LABEL, NT
from window_metrics import ID

CONFIG = {"poly_stride": 6, "s_local_clamp": [4.0, 60.0]}
LOSS = dict(
    length_loss="huber", huber_delta_nt=10, lambda_length=1.0, zero_nt_length_weight=1.0
)
CONTROLS = {"c2": dict(cap_nt=150), "c5": dict(cap_nt=100)}


def fixture():
    """Create both roles and both endpoints in three synthetic files."""
    target = np.tile([0, 20, 100, 150], 12)
    size = len(target)
    frames = np.tile([10, 20, 140, 170], 12)
    samples = frames * 6 - 2
    raw = pd.DataFrame(
        dict(
            read_id=[f"toy{i}" for i in range(size)],
            nominal_length_nt=target,
            pod5_file_id=np.repeat(["f1", "f2", "f3"], 16),
            label_source=LABEL,
            label_status=np.where(target == 0, "zero_nt", "poly_present"),
            role=np.tile(np.repeat(["calibration", "evaluation"], 4), 6),
            quality_tier="tier_3",
            speed_reliability="stable",
            valid_frames=frames,
            samples=samples,
            chunk_start_sample=20,
            chunk_end_sample=20 + samples,
            raw_signal_length=20 + samples,
            sample_rate_hz=5000.0,
            platform_samples=np.where(target == 0, 0, samples - 6),
            platform_coverage=np.where(target == 0, 0, (samples - 6) / samples),
            has_platform=target != 0,
            head_fallback=False,
            selected_after_head=0,
            matching_spans=[
                json.dumps([[22, 24], [26, int(18 + s)]]) if n else "[]"
                for s, n in zip(samples, target, strict=True)
            ],
            endpoint="edge_unknown",
            internal_interruption=1.0,
            multiple_platforms=1.0,
            right_edge_unknown=np.where(target == 0, np.nan, 1.0),
            cross_head_platform=0.0,
            move_anomaly=0.0,
            uncertain_boundary=1.0,
            s_local=6.0,
            speed_log_sd=np.linspace(0, 0.3, size),
            **{"s_" + key: 6.0 for key in metrics.SPEEDS},
        )
    )
    parts = []
    for model, gain in (("c2", 1.0), ("c5", 2.0)):
        template = frames if model == "c2" else frames // 2
        gate = template * np.tile([0.9, 1.0, 0.8, 0.6], 12)
        part = raw.assign(
            model=model,
            alpha=gain,
            status="poly_present",
            gate_frames=gate,
            predicted_nt=gain * gate,
            template_nt=gain * template,
        )
        part.loc[0, "status"] = "failure"
        part.loc[1, "status"] = "zero_nt"
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def test_cli(monkeypatch, tmp_path):
    """Require explicit execution and refuse overwriting or escaping directories."""
    command = ["ceiling_study.py", "all", "--name", "toy", "--source", "validation"]
    for stage in (*cli.PRIORITIES, "all"):
        monkeypatch.setattr(sys, "argv", [command[0], stage, *command[2:]])
        assert not cli.options().run
    for invalid in (
        ["--name", ".."],
        ["--source", "/other"],
        ["--dry-run", "--run"],
        ["--min-cell", "0"],
        ["--ru"],
    ):
        monkeypatch.setattr(sys, "argv", command + invalid)
        with pytest.raises(SystemExit):
            cli.options()
    data = tmp_path / "inputs"
    with pytest.raises(ValueError, match="unsafe"):
        cli.destination(tmp_path, data, [data], "new")
    out = cli.destination(tmp_path, tmp_path / "results", [data], "new")
    out.mkdir(parents=True)
    with pytest.raises(ValueError, match="existing"):
        cli.destination(tmp_path, tmp_path / "results", [data], "new")


def test_ceiling_and_gaps():
    """True all-open C5 differs from its odd-frame template. Test partial tails."""
    raw = fixture()
    df = metrics.decompose(raw, CONFIG)
    assert df.loc[0, "band"] == "failure" and df.loc[1, "band"] == "within"
    assert df.loc[3, "gate_under"] and df.loc[3, "open_band"] == "over"
    c5 = df[df.model == "c5"]
    assert c5.maximum_nt.eq(2 * c5.template_nt).all()
    assert df.rounding_samples.eq(2).all()
    panel = metrics.duration_table(df, CONFIG)
    assert np.isnan(panel.loc[0, "left_gap_samples"])
    assert panel.loc[
        1, ["left_gap_samples", "internal_gap_samples", "right_gap_samples"]
    ].tolist() == [2.0, 2.0, 2.0]
    raw.loc[3, "nominal_length_nt"] = 181
    limited = metrics.duration_table(metrics.decompose(raw, CONFIG), CONFIG)
    assert limited.loc[3, "required_extra_frames"] == 1
    assert limited.loc[3, "required_extra_samples"] == 3
    assert limited.loc[3, "deficit_group"] == "ceiling_short"
    assert limited.loc[3, "still_short_at_train_median"]
    raw["s_train_median"] = 5.0
    rescued = metrics.duration_table(metrics.decompose(raw, CONFIG), CONFIG)
    assert not rescued.loc[3, "still_short_at_train_median"]
    raw.loc[1, "matching_spans"] = "[[22,27],[25,34]]"
    with pytest.raises(ValueError, match="coordinates"):
        metrics.duration_table(metrics.decompose(raw, CONFIG), CONFIG)
    raw.loc[0, "gate_frames"] += 2
    with pytest.raises(ValueError, match="drift"):
        metrics.decompose(raw, CONFIG)


def test_clamp_and_timing(tmp_path):
    """Hold Gate fixed, clamp the denominator and handle failed calls separately."""
    df = metrics.decompose(fixture(), CONFIG)
    df["s_nearest2"] = 1.0
    metrics.timing(df, CONFIG, tmp_path)
    result = pd.read_csv(tmp_path / "p1_reads.tsv", sep="\t")
    method = result[result.method == "nearest2"]
    assert np.allclose(method.output_nt, 1.5 * method.reference_nt)
    assert method.alternative_speed.eq(4).all()
    assert method.output_band.eq("failure").sum() == 2
    assert result[result.method == "local"].output_nt.equals(
        result[result.method == "local"].reference_nt
    )


def test_no_held_label_leakage():
    """Check held-out labels and the calibration cap under both split protocols."""
    df = metrics.decompose(fixture(), CONFIG).query("model=='c5'").copy()
    before, _ = alpha.calibrate(df, 100, 1)
    for protocol, mask in (
        ("fixed_roles", df.role.eq("evaluation")),
        ("leave_file_out", df[FILE].eq("f1")),
    ):
        modified = df.copy()
        modified.loc[mask, NT] = 80
        modified.loc[~mask & df[NT].eq(150), NT] = 500
        after, _ = alpha.calibrate(modified, 100, 1)
        selected = before.protocol.eq(protocol) & before[ID].isin(df.loc[mask, ID])
        assert selected.any()
        for method in alpha.METHODS:
            assert np.array_equal(
                before.loc[selected, method + "_nt"],
                after.loc[selected, method + "_nt"],
            )
    fallback, _ = alpha.calibrate(df, 100, 999)
    assert fallback.speed_signal_duration_alpha.equals(fallback.global_alpha)


def test_signed_gradients():
    """Check zero weight, linear Huber tail, singleton derivatives and drift guards."""
    df = metrics.decompose(fixture(), CONFIG)
    grad = alpha.derivatives(
        df, dict(LOSS, lambda_length=2.0, zero_nt_length_weight=0.5)
    )
    assert grad.loc[0, "d_loss_d_log_alpha"] == 81
    assert grad.loc[3, "d_loss_d_log_alpha"] == -20 * grad.loc[3, "predicted_nt"]
    zero_positive = grad.iloc[[0, 3]]
    assert alpha.gradient_balance(zero_positive)["opposing"]
    cols = [
        "model",
        ID,
        NT,
        "status",
        "predicted_nt",
        "d_loss_d_nt",
        "d_loss_d_log_alpha",
    ]
    check = grad[cols].copy()
    assert alpha.gradient_check(grad, check).abs_delta.eq(0).all()
    check.iloc[0, -1] += 1
    with pytest.raises(ValueError, match="gradient drift"):
        alpha.gradient_check(grad, check)


def test_all_priorities(tmp_path):
    """Check the actual output writer, summaries, paired transitions and receipt."""
    df = alpha.derivatives(metrics.decompose(fixture(), CONFIG), LOSS)
    out = tmp_path / "example"
    args = SimpleNamespace(smoke=True, min_cell=2, config=cli.HERE / "run.sh")
    job = SimpleNamespace(
        rows=df,
        plan={"model_config": CONFIG, "loss": LOSS},
        out=out,
        root=tmp_path,
        seed=42,
        controls=CONTROLS,
        stages=cli.PRIORITIES,
        audit=pd.DataFrame({"abs_delta": [0.0]}),
        sources={"v5c_gate_validation": "toy"},
    )
    cli.execute(job, args)
    receipt = cli.read_json(out / "complete.json")
    assert receipt["status"] == "complete" and receipt["smoke"]
    for name, digest in receipt["sha256"].items():
        assert cli.sha(out / name) == digest

    def read(name):
        """Reload one synthetic table."""
        return pd.read_csv(out / (name + ".tsv"), sep="\t")

    assert read("p0_summary").n.sum() == len(df)
    assert read("p1_summary").n.sum() == len(df) * 6
    assert read("p2_summary").n.sum() == len(df)
    assert len(read("p3_reads")) == len(df) * 1.5
    assert len(read("p4_summary")) == 4
    assert read("p5_transitions").n.sum() == len(df) * 1.5
    effects = read("p5_by_length").query("model=='c2' and nominal_length_nt==150")
    assert effects.over_to_under.iloc[0] == 12
    assert read("p5_summary").failures.sum() == 3
    with pytest.raises(FileExistsError):
        cli.execute(job, args)

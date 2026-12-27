"""Synthetic stage VIII tests. No real archives, cached signals or CUDA needed."""

import sys
from types import SimpleNamespace

import integration_window as window
import loss_replay as replay
import numpy as np
import pandas as pd
import pytest
import torch
import validation_study as cli
import zero_probes as probes
from cohort import FILE, NT
from insertions import observe
from test_gate_window import tiny
from window_metrics import ID


def test_options(monkeypatch):
    """Reject traversal and conflicting modes before opening any inputs."""
    base = ["validation_study.py", "all", "--name", "abc", "--source", "old"]
    for stage in (*cli.PRIORITIES, "cpu", "gpu", "all"):
        monkeypatch.setattr(sys, "argv", [base[0], stage, *base[2:]])
        assert not cli.options().run
    for bad in (
        ["--source", "../d"],
        ["--name", "/tmp"],
        ["--smoke", "--full-validation"],
        ["--run", "--dry-run"],
        ["--ru"],
    ):
        monkeypatch.setattr(sys, "argv", base + bad)
        with pytest.raises(SystemExit):
            cli.options()


def example_rows():
    """Two synthetic files with both classes in both split roles."""
    return pd.DataFrame(
        dict(
            nominal_length_nt=[0, 20, 0, 150] * 2,
            pod5_file_id=["a"] * 4 + ["b"] * 4,
            quality_tier="tier_3",
            zero_control=["hard_negative", None, "review", None] * 2,
            signal_mad_pa=[6, 1, 5, 2, 7, 3, 8, 4],
            platform_coverage=[0.1, 0.8, 0.2, 0.9] * 2,
            role=["calibration"] * 2
            + ["evaluation"] * 2
            + ["evaluation"] * 2
            + ["calibration"] * 2,
            samples=[109, 109, 90, 78] * 2,
            valid_frames=[19, 19, 15, 13] * 2,
            s_local=12.0,
            sample_rate_hz=5000.0,
        ),
        index=pd.Index(list("abcdefgh"), name=ID),
    )


def test_fold_isolation():
    """Changing an entire held file's labels cannot affect any fitted decision."""
    rows = example_rows()
    vectors = {k: np.arange(16).reshape(8, 2).astype(float) for k in probes.EARLY}
    fold, train, held = next(probes.file_splits(rows))

    def scores():
        """Return the threshold and score, excluding labels in the output."""
        obs = pd.concat(
            probes.fit_fold(
                rows, vectors, fold, train, held, (*probes.SINGLE, *probes.JOINT)
            )
        )
        assert obs[FILE].eq(fold).all()
        return obs[["threshold", "score", "status"]]

    before = scores()
    rows.loc[held, NT] = 0
    assert scores().equals(before)
    vectors["conv"][held] *= 1000
    assert scores().threshold.equals(before.threshold)
    with pytest.raises(ValueError, match="distinct files"):
        list(probes.file_splits(rows.loc[train]))


def test_status_failure():
    """An endpoint failure cannot be rescued by a zero override."""
    rows = (
        example_rows()
        .iloc[:4]
        .assign(
            c2_predicted_nt=[11, 20, 40, 130],
            c2_status=["poly_present"] * 2 + ["failure", "zero_nt"],
        )
    )
    out = probes.combine(
        rows, "c2", "conv", np.array(["zero_nt"] * 3 + ["poly_present"])
    )
    assert out.failure.tolist() == [False, False, True, False]
    assert np.isnan(out.output_nt.iloc[2])
    assert out.output_nt.iloc[3] == 130
    metrics = probes.length_metrics(out)
    assert metrics["zero_hit_gain"] == 1 and metrics["positive_hit_gain"] == -1
    assert metrics["within_10"] == 0.25 and metrics["failures"] == 1


def make_sweep():
    """Use a known 350-frame response with 399/499-frame retained maps."""
    blocks, frames = [], []
    for model, period in (("c2", 1), ("c5", 2)):
        for target in window.TARGETS:
            size = target - 1
            x = period * (size // period)
            y = min(x, 350)
            blocks.append(
                dict(
                    model=model,
                    read_id="x",
                    nominal_length_nt=100,
                    target=target,
                    valid_frames=size,
                    gate_mean=y / period / size,
                    template_nt=x * 0.5,
                    prediction_nt=y * 0.5,
                )
            )
        j = np.arange(399)
        k = np.where(j < 200, j, j + 100)
        frames.append(
            pd.DataFrame(
                dict(
                    model=model,
                    read_id="x",
                    nominal_length_nt=100,
                    frame=j,
                    long_frame=k,
                    from_long_end=498 - k,
                    phase=j % 2,
                    cut_frame=200,
                    short_gate=350 / period / 399,
                    long_gate=350 / period / 499,
                    gate_drop=0.1,
                    delta_nt=-0.05,
                    abs_start_gap=0.1,
                    abs_end_gap=0.05,
                )
            )
        )
    return pd.DataFrame(blocks), pd.concat(frames, ignore_index=True)


def test_window(tmp_path):
    """Recover the known clip and detect a corrupted insertion coordinate."""
    sweep, frames = make_sweep()
    job = SimpleNamespace(out=tmp_path, grid=sweep, frames=frames)
    window.analyze(job)
    summary = pd.read_csv(tmp_path / "p4_summary.tsv", sep="\t")
    assert summary.common_width_frames.eq(350).all()
    assert summary.common_held_abs_nt.lt(1e-10).all()
    assert summary.end_better_n.eq(1).all()
    sweep.loc[sweep.target.eq(210), "gate_mean"] = 0.1
    sweep.loc[sweep.target.eq(210), "prediction_nt"] = [10.45, 20.9]
    _, fit = window.fit_windows(sweep)
    assert fit.common_width_frames.eq(350).all()
    frames.loc[0, "long_frame"] += 1
    with pytest.raises(ValueError, match="unaligned"):
        window.alignment(frames, sweep)


def test_panel():
    """Preserve matched sampling and disallow controls of unequal duration."""
    rows = example_rows()
    pairs = rows.iloc[:2]
    panel = cli.gradient_panel(rows, pairs, 1, 5)
    assert panel.index.is_unique and len(panel) == 4
    assert panel.group.tolist() == [
        "matched_zero",
        "matched_positive",
        "natural_20",
        "natural_150",
    ]
    rows.loc["b", "samples"] += 1
    with pytest.raises(ValueError, match="unmatched"):
        cli.gradient_panel(rows, rows.iloc[:2], 1, 5)


def synthetic(tmp_path):
    """Generate small padded inputs and their direct model anchors."""
    rows = example_rows()
    model = tiny(19)
    data = np.random.default_rng(13).normal(size=(len(rows), 144)).astype(np.float32)
    data[np.arange(data.shape[1])[None, :] >= rows.samples.to_numpy()[:, None]] = 0
    with torch.no_grad():
        obs = observe(
            model, data, rows.samples.to_numpy(), torch.full((len(rows),), 12.0)
        )
    for m in ("c2", "c5"):
        rows[m + "_predicted_nt"] = obs.values
        rows[m + "_status"] = obs.calls
        rows[m + "_gate_frames"] = [g.sum() for g, _ in obs.frames]
    job = SimpleNamespace(
        out=tmp_path,
        stages=cli.PRIORITIES,
        full=rows,
        natural=rows,
        selected=rows,
        arms=(("c2", "tuned"), ("c5", "tuned")),
        entries=[],
        src=tmp_path,
        controls={"c2": {"cap_nt": 150}, "c5": {"cap_nt": 100}},
        plan=dict(
            batch=4,
            settings={"chunk_size_samples": data.shape[1]},
            loss=dict(length_loss="huber", huber_delta_nt=10.0, lambda_location=0.0),
        ),
        gradients=cli.gradient_panel(rows, rows.iloc[:2], 1, 5),
    )
    return job, model, data


def test_gradient_state(tmp_path):
    """Compare the loss derivative to Huber and check the model even on failure."""
    job, model, data = synthetic(tmp_path)
    saved = {k: v.clone() for k, v in model.state_dict().items()}
    df = replay.gradients(job, model, "c2", data, "cpu")
    expected = (df.predicted_nt - df[NT]).clip(-10, 10)
    assert np.allclose(df.d_loss_d_nt, expected)
    assert np.allclose(df.d_loss_d_log_alpha, expected * df.predicted_nt)
    assert df.gate_grad_l2.gt(0).all() and df.transformer_param_l2.gt(0).all()
    assert df.tcn_param_l2.gt(0).all()
    assert all(torch.equal(saved[k], v) for k, v in model.state_dict().items())
    job.gradients["c2_predicted_nt"] += 1
    with pytest.raises(ValueError, match="native drift"):
        replay.gradients(job, model, "c2", data, "cpu")
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    assert not model.length_head.gate_proj._forward_hooks


def test_preserved_batch_per_read(tmp_path):
    """Check original batch width, partial batches and isolated parameter gradients."""
    job, model, data = synthetic(tmp_path)
    job.gradients = job.gradients.iloc[[3, 1, 0, 2]]
    job.plan["batch"] = 1
    single = replay.gradients(job, model, "c2", data, "cpu")
    job.plan["batch"] = 3
    shapes = []

    def record(_module, inputs):
        """Record the actual native encoder batch size."""
        shapes.append(inputs[0].shape[0])

    with model.basecaller.encoder.conv.register_forward_pre_hook(record):
        grouped = replay.gradients(job, model, "c2", data, "cpu")
    assert shapes == [3, 3]
    assert grouped[ID].equals(single[ID])
    assert grouped.batch_slot.tolist() == [0, 1, 2, 0]
    assert grouped.forward_batch.eq(3).all()
    for name in (
        "weighted_loss",
        "d_loss_d_nt",
        "gate_grad_l2",
        "tcn_grad_l2",
        "transformer_grad_l2",
        "gate_param_l2",
        "tcn_param_l2",
        "transformer_param_l2",
        "d_loss_d_log_alpha",
    ):
        np.testing.assert_allclose(
            grouped[name], single[name], atol=1e-6, rtol=1e-4, err_msg=name
        )


def test_pipeline(monkeypatch, tmp_path):
    """Exercise the entire analysis and the completion receipt with CPU fixtures."""
    job, model, data = synthetic(tmp_path / "out")
    rows = job.natural
    vectors = replay.early_batch(model, data, rows, "cpu")
    train = rows.role.eq("calibration").to_numpy()
    fixed = pd.concat(
        probes.fit_fold(rows, vectors, "calibration", train, ~train, probes.SINGLE)
    )
    job.calls = pd.concat([fixed.assign(model=k) for k in ("c2", "c5")])
    job.grid, job.frames = make_sweep()
    job.root = tmp_path
    job.source_hash = job.trace_hash = "synthetic"
    job.seed = 19
    job.early = job.gpu = True
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(cli, "setup", lambda *_: "cpu")
    monkeypatch.setattr(replay, "restore", lambda *_: model)
    monkeypatch.setattr(replay, "cached_chunks", lambda *_: data)
    args = SimpleNamespace(smoke=True, config=cli.HERE / "run.sh")
    cli.execute(job, args)
    receipt = cli.read_json(job.out / "complete.json")
    assert receipt["status"] == "complete" and receipt["smoke"]
    for key, expected in receipt["sha256"].items():
        assert cli.sha(job.out / key) == expected

    def read(name):
        """Read a synthetic output."""
        return pd.read_csv(job.out / (name + ".tsv"), sep="\t")

    assert read("p0_summary").n.eq(4).all()
    assert read("p1_summary").n.eq(8).all()
    assert read("p1_by_file").n.eq(4).all()
    assert read("p2_summary").subgroup.eq("hard_negative").any()
    assert len(read("p3_summary")) == 2 * (len(probes.SINGLE) + len(probes.JOINT))
    assert len(read("p5_summary")) == 8
    assert read("p5_reads").above_training_cap.sum() == 1
    assert read("projection_check").calls_changed.eq(0).all()
    assert np.load(job.out / "early_features.npz", allow_pickle=False)[
        "conv"
    ].shape == (8, 8)
    with pytest.raises(FileExistsError):
        cli.execute(job, args)


def test_saturated_gate(tmp_path):
    """A fully saturated Gate can silence its path while log-alpha remains active."""
    job, model, data = synthetic(tmp_path)
    with torch.no_grad():
        model.length_head.gate_proj.weight.zero_()
        model.length_head.gate_proj.bias.fill_(100.0)
        rows = job.gradients.iloc[:1].copy()
        obs = observe(model, data[:1], rows.samples.to_numpy(), torch.tensor([12.0]))
        rows["c2_gate_frames"] = rows.valid_frames
        rows["c2_predicted_nt"] = obs.values
        rows["c2_status"] = obs.calls
        job.gradients = rows
    df = replay.gradients(job, model, "c2", data, "cpu")
    assert df.d_loss_d_nt.gt(0).all() and df.log_alpha_param_l2.gt(0).all()
    assert df.gate_grad_zero_fraction.eq(1).all()
    assert (
        df[["gate_param_l2", "tcn_param_l2", "transformer_param_l2"]].eq(0).all().all()
    )


def test_shared_extract(tmp_path):
    """Reject different early weights before sharing any pooled feature."""
    job, model, data = synthetic(tmp_path)
    with pytest.raises(ValueError, match="cannot share"):
        replay.extract(job, {"c2": model, "c5": tiny(20)}, data, "cpu")
    assert not (tmp_path / "early_features.npz").exists()

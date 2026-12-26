"""Synthetic CPU regression checks for both V5-C command groups."""

import sys
from types import SimpleNamespace

import controls
import experiment
import numpy as np
import pandas as pd
import pytest
import torch
from backgrounds import PREFIX, TARGETS
from cap_effects import ablations, components, evidence, integrate, split_tables
from cohort import LABEL, NT
from controls import ARMS, PAIRS, compare, sampling
from experiment import CONTROLS, PRIORITIES
from responses import contexts, extensions
from test_limits import HEAD, toy_records

from holypoly.models import model as base
from tests.isolated.helpers import tiny_v5_basecaller

PLAN = dict(
    model_config=HEAD,
    settings=dict(calibration=dict(sample_rate_hz=5000)),
    batch=2,
    loss=dict(length_loss="huber", lambda_location=0, lambda_length=1, lambda_status=1),
)


def test_cli(monkeypatch):
    """Check both groups, single arms and explicit authorization of execution."""
    argv = ["experiment.py", "diagnose", "--source", "cap", "--name", "demo"]
    monkeypatch.setattr(sys, "argv", argv)
    args, stages = experiment.options()
    assert not args.run and stages == PRIORITIES
    for tag in ("train", "C4"):
        monkeypatch.setattr(sys, "argv", [argv[0], tag, *argv[2:], "--trace", "trace"])
        args, stages = experiment.options()
        assert not args.run and args.steps == 512
        assert stages == (CONTROLS if tag == "train" else ("c4",))
    for more in (["--trace", "trace"], ["--name", "../old"], ["--run", "--dry-run"]):
        monkeypatch.setattr(sys, "argv", argv + more)
        with pytest.raises(SystemExit):
            experiment.options()
    monkeypatch.setattr(sys, "argv", [argv[0], "train", *argv[2:]])
    with pytest.raises(SystemExit):
        experiment.options()


def test_frame_product():
    """Check exact products and partial frame coordinates, including failure flags."""
    panel = pd.DataFrame(
        {
            NT: [150],
            "label_source": LABEL,
            "duration_band": "short",
            "duration_ms": 3.2,
            "valid_frames": 3,
            "chunk_start_sample": 10,
            "chunk_end_sample": 26,
            "s_local": 12.0,
        },
        index=pd.Index(["toy"], name="read_id"),
    )
    frames = pd.DataFrame(
        dict(
            read_id=["toy"] * 3,
            frame=[0, 1, 2],
            third=[0, 1, 2],
            start_sample=[10, 16, 22],
            end_sample=[16, 22, 26],
            gate_0=1.0,
            gate_1=0.5,
            rate_0=1.0,
            rate_1=1.2,
        )
    )
    refs = [
        panel.assign(alpha=1.0, gate_sum=3, predicted_nt=1.5, shared_status="failure"),
        panel.assign(
            alpha=1.0, gate_sum=1.5, predicted_nt=0.9, shared_status="zero_nt"
        ),
    ]
    swaps = panel.assign(nt_000=1.5, nt_011=1.8, nt_100=0.75, nt_111=0.90)
    parts, totals, unit = integrate(panel, frames, refs, HEAD, swaps)
    assert np.isclose(totals.iloc[0].gate_delta_nt, -0.825)
    assert np.isclose(totals.iloc[0].rate_delta_nt, 0.225)
    assert totals.opposed.all()
    assert len(split_tables(panel, parts, totals)["p0_thirds"]) == 3
    rows = ablations(panel, frames, refs, unit, HEAD)["p1_reads"]
    assert len(rows) == 12 and rows.loc[rows.failure, "abs_nt"].isna().all()
    assert rows.loc[rows.failure, "within10_pct"].eq(0).all()
    assert np.isclose(
        rows.loc[rows.zero & rows.variant.eq("clip_10"), "nt"].item(), 0.825
    )
    frames.loc[2, "end_sample"] += 1
    with pytest.raises(ValueError, match="alignment"):
        integrate(panel, frames, refs, HEAD, swaps)


def test_context():
    """Do not double count shared controls. Use same-position zeros as reference."""
    position = pd.DataFrame(
        dict(
            read_id="x",
            nominal_length_nt=100,
            duration_band="short",
            s_local=10,
            left_samples=PREFIX,
            background=["zero", "real"],
            nt=[80, 60],
            effective_ms=[160, 120],
            status=["poly_present", "zero_nt"],
            native_nt=100,
            native_effective_ms=200,
            native_status="poly_present",
            delta_vs_zero_nt=[0, -20],
        )
    )
    content = pd.concat([position, position.iloc[:1].assign(background="shuffled")])
    rows = contexts(position, content, PLAN)["p2_reads"]
    assert len(rows) == 6 and np.allclose(rows.mean_rate_component_nt, 0)
    assert (
        rows.loc[rows.zero & rows.reference.eq("zero"), "gate_component_nt"].item()
        == -20
    )
    assert rows.loc[rows.zero & rows.reference.eq("native"), "change_nt"].item() == -40
    with pytest.raises(ValueError, match="prefix controls"):
        contexts(position, content.assign(nt=0), PLAN)


def test_marginal_response():
    """Use actual dose increments. Never bridge a missing synthetic dose."""
    common = pd.DataFrame(
        dict(
            read_id="a",
            nominal_length_nt=100,
            target_equiv_nt=TARGETS,
            supported=True,
            reason="",
            common=True,
            s_local=10.0,
            actual_equiv_nt=np.array(TARGETS) + 0.2,
            original_equiv_nt=100,
            native_nt=90,
            native_effective_ms=180,
            native_status="poly_present",
            status="poly_present",
            nt=[140, 160, 170, 170, 169, 168],
            effective_ms=[280, 320, 340, 340, 338, 336],
        )
    )
    other = common.assign(read_id="b", common=False)
    other.loc[2, ["supported", "reason"]] = [False, "unsupported"]
    result = extensions(pd.concat([common, other], ignore_index=True), PLAN)
    rows = result["p3_reads"]
    assert len(rows) == 12 and rows.paired.sum() == 10
    assert np.isclose(rows.iloc[1].marginal_response, 0.4)
    assert rows.iloc[0].from_target == "native"
    assert np.isnan(rows.iloc[9].marginal_response)
    assert rows.iloc[4].declined
    assert result["p3_summary"].query("cohort=='common'").n.eq(1).all()


def test_components_and_evidence():
    """Check Gate components and preserve zero and missing evidence."""
    panel = pd.DataFrame(
        dict(
            nominal_length_nt=[0, 150],
            valid_frames=10,
            s_local=10,
            label_source=LABEL,
            duration_band="short",
            duration_ms=12,
            right_edge_unknown=[False, True],
            original_gate=0.8,
            holdout_gate=0.5,
            delta_ms=-3.6,
            original_ms=9.6,
            holdout_ms=6,
            original_zero=False,
            holdout_zero=True,
            original_failure=False,
            holdout_failure=False,
        ),
        index=pd.Index(["x", "y"], name="read_id"),
    )
    values = {f"gate_{i:03b}": 0.8 - i.bit_count() * 0.1 for i in range(8)}
    crossed = panel.assign(
        encoder_delta=-0.1, tcn_delta=-0.1, projection_delta=-0.1, **values
    )
    parts = components(panel, crossed, panel, PLAN)["p4_reads"]
    assert np.allclose(parts.encoder_ms + parts.tcn_ms + parts.projection_ms, -3.6)
    rows = panel.assign(
        label_status=["zero_nt", "poly_present"],
        quality_tier=3,
        matching_spans="[]",
        platform_samples=[6, 0],
        platform_coverage=0,
        platform_stability=0,
        signal_mad_pa=1,
        head_gap_ms=0,
        tail_gap_ms=0,
        internal_interruption=False,
        uncertain_boundary=True,
        move_anomaly=np.nan,
        move_anomaly_fraction=np.nan,
        move_anomaly_spans="[]",
    )
    extra = rows[[]].assign(
        has_platform=[True, False],
        endpoint=["two_sided", None],
        evidence_reason=["weak", None],
    )
    result = evidence(rows, extra, panel, PLAN)
    assert result["p5_combinations"].n.sum() == 2
    assert result["p5_reads"].zero_with_platform.sum() == 1
    assert result["p5_reads"].positive_no_platform.sum() == 1
    assert result["p5_reads"].move_missing.all()


def test_sampling():
    """Reject a single leaked length in the sequence stream and any split mismatch."""
    study = SimpleNamespace(
        members={"x": SimpleNamespace(nt=100), "y": SimpleNamespace(nt=150)}
    )
    x = SimpleNamespace(read_id="x", split="train")
    y = SimpleNamespace(read_id="y", split="train")
    rows = dict(length_train=[x], sequence_train=[x, y])
    assert sampling(study, rows, 150)["sequence_train"]["n"] == 2
    with pytest.raises(ValueError, match="sequence_train"):
        sampling(study, rows, 100)
    x.split = "validation"
    with pytest.raises(ValueError, match="length_train"):
        sampling(study, rows, 150)


def test_six_arms(tmp_path, monkeypatch):
    """Check six configurations with tiny CPU forwards and a stub update."""

    def load(*args, **kwargs):
        """Build a synthetic single-block basecaller."""
        net = tiny_v5_basecaller()
        net.encoder.transformer_encoder = torch.nn.Sequential(torch.nn.Linear(8, 8))
        return net

    def update(model, optim, reader, part, start, cfg, epoch, weights, device, tag):
        """Verify trainable alpha, optimizer membership, loss and matching draws."""
        params = set(optim.param_groups[0]["params"])
        head = model.length_head
        beta = ARMS[tag]["rate_beta"]
        assert head.integral_config.rate_beta == beta
        assert head.log_alpha in params
        assert (head.rate_proj.weight in params) == (beta > 0)
        assert cfg["lambda_basecall"] == 0.1 and weights.lambda_location == 0
        assert part["sequence_train"][0].read_id == ARMS[tag]["stream"]
        assert len(part["length_train"]) == 2 * len(part["sequence_train"])
        return SimpleNamespace(
            global_step=start + len(part["sequence_train"]), losses={}
        ), {}

    def reader(path, uid):
        """Create only the synthetic examples."""
        return torch.zeros(989 if uid == "toy_0" else 1200)

    valid = toy_records(tmp_path)
    panel = pd.DataFrame(
        dict(
            nominal_length_nt=[200, 300],
            valid_frames=[165, 200],
            s_local=12.0,
            label_source=LABEL,
            label_status="poly_present",
        ),
        index=pd.Index(["toy_0", "toy_1"], name="read_id"),
    )
    records = {
        k: SimpleNamespace(read_id=k, split="train") for k in ("original", "holdout100")
    }
    schedules = {
        k: dict(length_train=[v] * 4, sequence_train=[v] * 2)
        for k, v in records.items()
    }
    study = SimpleNamespace(
        seed=7,
        batch=2,
        source=SimpleNamespace(model=None),
        initialize=lambda m: "init",
        verify_weights=lambda: None,
        members={
            "original": SimpleNamespace(nt=150),
            "holdout100": SimpleNamespace(nt=100),
        },
    )
    cfg = dict(
        head_learning_rate=0.001,
        encoder_learning_rate=1e-5,
        weight_decay=0.0,
        lambda_basecall=0.1,
    )
    monkeypatch.setattr(base, "load_bonito_v5_model", load)
    monkeypatch.setattr(controls, "update", update)
    monkeypatch.setattr(controls, "replay_inputs", lambda *args: study)
    monkeypatch.setattr(
        controls, "schedule_and_cache", lambda *args: (schedules, valid, reader)
    )
    training = (None, None, None, None, dict(joint_config=cfg), "init", {})
    controls.train(tmp_path, training, panel, PLAN, None, "cpu", CONTROLS, 2)
    summary = pd.read_csv(tmp_path / "comparison.tsv", sep="\t")
    assert summary.query("stratum=='all'").rate_beta.tolist() == [0.25, 0.1, 0] * 2
    assert summary.query("stratum=='all'").cap_nt.tolist() == [150] * 3 + [100] * 3
    paired = pd.read_csv(tmp_path / "paired_summary.tsv", sep="\t")
    assert len(paired) == 2 * len(PAIRS)
    assert paired[paired.model.eq("c3")].delta_nt.eq(0).all()


def test_comparison_failures():
    """Failures miss the tolerance and are excluded from paired absolute differences."""
    df = pd.DataFrame(
        dict(
            read_id=["x", "y"],
            step=2,
            nominal_length_nt=150,
            label_source=LABEL,
            valid_frames=50,
            predicted_nt=150,
            shared_status="poly_present",
            gate=0.5,
            effective_ms=30.0,
            rate_correction_nt=1.0,
        )
    )
    other = df.assign(shared_status=["failure", "zero_nt"])
    _, summary = compare(dict(c0=df, c1=other))
    assert summary.paired_n.item() == 1 and summary.delta_within10_pp.item() == -50
    with pytest.raises(ValueError, match="unpaired"):
        compare(dict(c0=df, c1=other.iloc[::-1]))


def test_interaction():
    """Check the cap contrast sign and the four-way valid count."""
    df = pd.DataFrame(
        dict(
            read_id=["x", "y"],
            step=128,
            nominal_length_nt=150,
            label_source=LABEL,
            valid_frames=50,
            shared_status="poly_present",
            gate=0.5,
            effective_ms=30.0,
            rate_correction_nt=1.0,
        )
    )
    values = (150, 145, 140, 100, 110, 120)
    arms = {tag: df.assign(predicted_nt=p) for tag, p in zip(ARMS, values, strict=True)}
    arms["c1"].loc[0, "shared_status"] = "failure"
    paired, _ = compare(arms)
    rows, summary = controls.interactions(paired)
    assert len(rows) == 4
    assert summary.delta_nt.tolist() == [15, 30]
    assert summary.four_valid_n.tolist() == [1, 2]


def test_outputs(tmp_path, monkeypatch):
    """Check external receipts, exclusive names and the single-GPU guard."""
    from cohort import read_json, sha

    cfg = tmp_path / "mock.yaml"
    cfg.touch()
    args = SimpleNamespace(config=cfg, smoke_steps=None)
    panel = pd.DataFrame(index=["toy"])
    out = tmp_path / "output"
    sample = {"p0_summary": pd.DataFrame(dict(n=[1]))}
    inputs = (out, {}, panel, {}, sample, None, None)
    experiment.execute(args, ("p0",), inputs)
    receipt = read_json(out / "complete.json")
    assert receipt["sha256"]["p0_summary.tsv"] == sha(out / "p0_summary.tsv")
    with pytest.raises(FileExistsError):
        experiment.execute(args, ("p0",), inputs)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    other = tmp_path / "gpu"
    with pytest.raises(ValueError, match="one physical"):
        experiment.execute(args, CONTROLS, (other, {}, panel, {}, None, ("toy",), None))
    assert not other.exists()

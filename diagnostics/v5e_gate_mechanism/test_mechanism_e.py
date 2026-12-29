"""CPU checks for V5-E using synthetic signals and miniature endpoint weights."""

import sys
from types import SimpleNamespace

import bonito.util
import e_audit
import e_replay
import experiment_e as cli
import numpy as np
import pandas as pd
import pytest
import torch
from cohort import LABEL, read_json, sha
from d_metrics import ARMS
from frames import serializable
from perturb import forward
from repeat_probe import COPIES, repeat_plan
from replay import status
from test_limits import HEAD
from timing import METHODS

from holypoly.models.model import HolypolyModel
from tests.isolated.helpers import tiny_v5_basecaller


def test_cli(monkeypatch):
    """Reject path traversal, unbounded sizes and ambiguous execution requests."""
    argv = ["run", "all", "--source", "prev", "--name", "new"]
    for stage in ("all", *cli.PRIORITIES):
        monkeypatch.setattr(sys, "argv", ["run", stage, *argv[2:]])
        args, stages = cli.options()
        assert not args.run and (stage == "all" or stages == (stage,))
    for more in (
        ["--name", "../oops"],
        ["--source", ".."],
        ["--blocks", "3"],
        ["--run", "--dry-run"],
        ["--smoke", "--blocks", "1"],
    ):
        monkeypatch.setattr(sys, "argv", argv + more)
        with pytest.raises(SystemExit):
            cli.options()


def test_phase():
    """A flat half-open Gate and alternating Gate share mass but differ in phase."""
    rows = pd.DataFrame(
        dict(
            model="d6",
            nominal_length_nt=150,
            focus=False,
            shared_status="poly_present",
            s_local=12,
            alpha=1.8,
            nt_per_unit=0.5,
            predicted_nt=2.7,
            valid_frames=6,
        ),
        index=["a", "b"],
    )
    obs = [
        (np.array([0.0, 1.0] * 3), np.full(6, 1.8)),
        (np.full(6, 0.5), np.full(6, 1.8)),
    ]
    phase = e_replay.phase(rows, obs)
    assert phase.half_match.all() and phase.all_0101.tolist() == [True, False]
    assert phase.flip_fraction.tolist() == [1.0, 0.0]
    assert np.allclose(phase.effective_alpha, 0.9)


def test_slopes():
    """Report sparse cells explicitly and recover a flat upper interval."""
    x = np.arange(160, 243)
    frame = pd.DataFrame(
        dict(
            model="d4",
            nominal_length_nt=150,
            valid_frames=x,
            window_start_frame=x // 100 * 100,
            gate_sum=np.minimum(x, 200),
        )
    )
    assert e_audit.slopes(frame).gate_slope.tolist() == [1.0, 0.0]
    assert not e_audit.slopes(frame.head(4)).supported.any()


def fixture(tmp_path, monkeypatch):
    """Create D4, D10 and D6 endpoint payloads, including their different speeds."""
    monkeypatch.setattr(
        bonito.util, "load_symbol", lambda *args: lambda cfg: tiny_v5_basecaller()
    )
    monkeypatch.setattr(bonito.util, "set_config_defaults", lambda cfg: cfg)
    ids = pd.Index(["x", "y"], name="read_id")
    sizes = np.array([1199, 1200])
    width = 3600
    samples = np.random.default_rng(17).normal(size=sizes.sum()).astype(np.float32)
    (tmp_path / "cache").mkdir()
    path = tmp_path / "cache" / "cache.npz"
    np.savez(
        path, read_ids=["x", "y"], offsets=np.r_[0, sizes.cumsum()], signal=samples
    )
    entry = dict(name=path.name, sha256=sha(path), path="toy", count=2)
    raw = np.zeros((2, width), dtype=np.float32)
    raw[0, :1199] = samples[:1199]
    raw[1, :1200] = samples[1199:]
    rows = pd.DataFrame(
        dict(
            pod5_file_id="toy",
            nominal_length_nt=150,
            chunk_start_sample=0,
            chunk_end_sample=sizes,
            valid_frames=200,
            matching_spans=["[[0,1199]]", "[]"],
            quality_tier="tier_2",
            label_source=LABEL,
            label_status="poly_present",
            failure_reason="",
            speed_reliability="stable",
            focus=[True, False],
        ),
        index=ids,
    )
    evidence = pd.DataFrame({k: 0.0 for k in e_audit.RISK}, index=ids).assign(
        sample_rate_hz=5000,
        raw_signal_length=sizes,
        raw_duration_ms=sizes / 5,
        head_fallback=[False, True],
        right_edge_unknown=True,
        uncertain_boundary=True,
        move_anomaly=False,
        internal_interruption=False,
        **{"s_" + k: 12.0 for k in METHODS},
    )
    evidence["s_nearest2"] = [8.0, 12.0]
    refs, endpoints, hashes = {}, {}, {}
    for i, tag in enumerate(cli.TAGS):
        torch.manual_seed(7 + i)
        model = (
            HolypolyModel(tiny_v5_basecaller(), **dict(HEAD, rate_beta=0.0))
            .requires_grad_(False)
            .eval()
        )
        model.length_head.log_alpha.fill_(np.log([0.91, 0.9, 1.8][i]))
        speed = 10.0 if tag == "d6" else 12.0
        output = forward(model, raw, sizes, torch.full((2,), speed))
        y = output.length
        refs[tag] = rows.assign(
            model=tag,
            alpha=float(y.alpha),
            s_local=speed,
            nt_per_unit=6 / speed,
            predicted_nt=y.length_nt.numpy(),
            gate_sum=(y.frame_poly_prob * y.valid_mask).sum(1).numpy(),
            shared_status=status(output),
        )
        spec = ARMS[tag]
        timing = dict(tag=tag, **spec)
        loss = dict(zero_nt_length_weight=spec["zero_nt_length_weight"])
        endpoints[tag] = dict(timing=timing, steps=2048, loss=loss)
        joint = dict(
            v5d=timing,
            trajectory=dict(
                arm=spec["baseline"], steps=2048, source_sha256="old", **spec
            ),
        )
        key = f"{tag}/final.pt"
        (tmp_path / tag).mkdir()
        torch.save(
            dict(
                model_state_dict=model.state_dict(),
                joint_config=joint,
                global_step=2048,
                manifest_schema_version="test",
                random_seed=1,
                loss_config=loss,
                model_config=dict(standardisation={}),
                head_config=model.head_config,
            ),
            tmp_path / key,
        )
        hashes[key] = sha(tmp_path / key)
    head = serializable(model.head_config)
    plan = dict(
        batch=2,
        settings=dict(chunk_size_samples=width),
        gate_cut=0.5,
        model_config=head,
        training_seed=1,
        manifest_schema="test",
        standardisation={},
    )
    return SimpleNamespace(
        cache=tmp_path,
        root=tmp_path,
        out=tmp_path / "new",
        entries=[entry],
        models=cli.TAGS,
        refs=refs,
        head=head,
        plan=plan,
        receipt=dict(sha256=hashes),
        old=dict(source_sha256="old", seed=1),
        endpoints=endpoints,
        stages=cli.PRIORITIES,
        panel=refs["d4"],
        spec=repeat_plan(refs["d4"], plan),
        evidence=evidence,
        history=pd.DataFrame(dict(step=[2048], model=["d6"], alpha=[1.8])),
        source_hash="toy",
        sources={},
        focus=["x"],
    )


def test_all(tmp_path, monkeypatch):
    """Exercise receipts, all outputs, aligned padding and a missing donor on CPU."""
    job = fixture(tmp_path, monkeypatch)
    args = SimpleNamespace(config=tmp_path / "cache" / "cache.npz", smoke=True)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(cli, "setup", lambda *args: torch.device("cpu"))
    cli.execute(job, args)
    done = read_json(job.out / "complete.json")
    for key, digest in done["sha256"].items():
        assert sha(job.out / key) == digest

    def read(name):
        """Read the synthetic result file."""
        return pd.read_csv(job.out / (name + ".tsv"), sep="\t")

    assert set(done["stages"]) == set(cli.PRIORITIES)
    assert read("p0_frames").groupby("read_id").end_sample.max().tolist() == [
        1199,
        1200,
    ]
    assert len(read("p1_reads")) == 6 and len(read("p4_reads")) == 6
    assert read("p4_reads").groupby("model").s_local.mean()["d6"] == 10
    swap = read("p3_reads")
    assert swap.residual_nt.abs().max() < 0.01
    assert np.allclose(swap.gate_nt, read("p0_reads").delta_gate_nt, atol=0.001)
    ext = read("p2_reads")
    assert len(ext) == 4 * len(COPIES)
    assert ext.loc[~ext.supported, "reason"].eq("no_interior_donor").all()
    assert ext.loc[~ext.supported, "delta_nt"].isna().all()
    assert len(read("p2_paired")) == len(COPIES)
    assert read("p5_consensus").usable_methods.tolist() == [6, 4]
    assert not (job.out / "failure.json").exists()
    with pytest.raises(FileExistsError):
        cli.execute(job, args)


def test_guards(tmp_path, monkeypatch):
    """Reject changed weights, stage identity or a misaligned native Gate sum."""
    job = fixture(tmp_path, monkeypatch)
    cpu = torch.device("cpu")
    job.endpoints["d4"]["timing"]["tag"] = "d10"
    with pytest.raises(ValueError, match="endpoint"):
        e_replay.restore(job, "d4", cpu)
    job.endpoints["d4"]["timing"]["tag"] = "d4"
    job.refs["d4"]["gate_sum"] += 1
    with pytest.raises(ValueError, match="Gate sum drift"):
        e_replay.replay(job, cpu)
    job.receipt["sha256"]["d4/final.pt"] = "bad"
    with pytest.raises(ValueError, match="changed result"):
        e_replay.restore(job, "d4", cpu)


def test_failure(tmp_path, monkeypatch):
    """Failure is never a tolerance hit, even when the latent length is 150."""
    job = fixture(tmp_path, monkeypatch)
    ref = job.refs["d4"]
    ref.loc["x", ["alpha", "gate_sum", "shared_status", "predicted_nt"]] = [
        1.5,
        200,
        "failure",
        150.0,
    ]
    out = e_audit.timing_audit(job)["p5_reads"]
    assert not out[out.read_id.eq("x")].within10.any()
    assert not out[out.read_id.eq("x")].usable.any()

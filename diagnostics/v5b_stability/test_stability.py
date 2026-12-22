"""CPU-only checks of the paired driver and validation simulations."""

from contextlib import nullcontext
from types import SimpleNamespace

import continuation as train
import control
import pandas as pd
import pytest
import torch
from cohort import FILE, NT, read_json, sha
from gating import report
from stability import add_entries

from holypoly.training.engine import ResumeState
from holypoly.training.v5b_sampling import fingerprint


def predictions(tag):
    """Include an exact tolerance boundary, zero false positive and failure."""
    rows = pd.DataFrame(
        {
            NT: [0, 20, 20, 40],
            FILE: ["a", "b", "a", "b"],
            "model": tag,
            "split": "validation",
            "label_source": "mock",
            "quality_tier": ["a", "a", "b", "c"],
            "speed_reliability": "stable",
            "predicted_nt": [17.0, 10.0, 20.0, 40.0],
            "label_status": ["zero_nt"] + ["poly_present"] * 3,
            "active_status": ["zero_nt", "zero_nt", "poly_present", "failure"],
            "active_prob_zero_nt": [0.8, 0.6, 0.2, 0.1],
            "bias_only": 0,
            "gelu_zero": 0,
        },
        index=pd.Index(["a", "b", "c", "d"], name="read_id"),
    )
    return rows.assign(
        shared_status=rows.active_status,
        prob_zero_nt=rows.active_prob_zero_nt,
        saved_nt=rows.predicted_nt,
    )


def test_gate_metrics_and_pairing(tmp_path):
    """Report both gain and cost. Never remove a failed read or change predictions."""
    rows = predictions("toy")
    path = tmp_path / "reads.tsv"
    rows.to_csv(path, sep="\t")
    digest = sha(path)
    meta = dict(label_source="mock", order=fingerprint(rows.index))
    entries = {}
    add_entries(entries, tmp_path, dict(toy=dict(path=path.name, sha256=digest)))
    data = report(entries, meta, [0.8], tmp_path).set_index("policy")
    assert sha(path) == digest
    assert data.failure.tolist() == [1, 1, 1]
    assert data.within_10_pct.tolist() == [50, 50, 75]
    assert data.positive_within_10_pct.tolist() == [50, 25, 50]
    assert data.zero_gained.tolist() == [0, 1, 1]
    assert data.positive_lost.tolist() == [0, 1, 0]
    by = pd.read_csv(tmp_path / "strata.tsv", sep="\t")
    assert by.groupby(["policy", "stratum"]).n.sum().eq(4).all()
    rows.iloc[::-1].to_csv(path, sep="\t")
    with pytest.raises(ValueError, match="digest"):
        report(entries, meta, [], None)
    with pytest.raises(ValueError, match="invalid paired"):
        report({"toy": (path, "toy", sha(path))}, meta, [], None)
    with pytest.raises(ValueError, match="unsafe"):
        add_entries({}, tmp_path, dict(toy=dict(path="../reads.tsv", sha256="x")))


def stub(tmp_path):
    """Build a paired two-step schedule with a short last length batch."""
    cfg = dict(
        head_learning_rate=1e-3,
        encoder_learning_rate=1e-5,
        length_batch_size=2,
        v5b=dict(draws_per_epoch=dict(sequence=2)),
    )
    model = tmp_path / "model.toml"
    model.write_text("mock = true")
    c5 = tmp_path / "C5"
    c5.write_bytes(b"base")
    sets = {
        key: [SimpleNamespace(read_id=str(i)) for i in range(n)]
        for key, n in (("length_train", 3), ("sequence_train", 2))
    }
    job = SimpleNamespace(
        cfg=cfg,
        steps=2,
        plan=dict(
            steps=2,
            seed=123,
            loss={},
            checkpoint_sha256=sha(c5),
            manifest_schema="mock",
        ),
        c5=c5,
        meta={},
        device="cpu",
        starts={},
        pilot_orders=[{"index": 1}],
        pilot_epochs=(2, 3),
        pilot_streams={2: sets, 3: sets},
        sixth=sets,
        index_orders={k: {"index": k} for k in (2, 3, 6)},
        reader=None,
        frame=None,
        files={"model_config": model},
        out=tmp_path,
        work=tmp_path,
        data=tmp_path / "raw",
        baseline=pd.DataFrame(dict(model=["sum_0002"])),
        first_stats=pd.DataFrame(
            dict(
                model=["mean_shared_0002", "sum_shared_0002"],
                pooling=["mean", "sum"],
                status_policy=["shared", "shared"],
            )
        ),
    )
    for mode in ("sum", "mean"):
        path = tmp_path / "p4" / (mode + "_shared") / "epoch_0001.pt"
        path.parent.mkdir(parents=True)
        path.write_bytes(mode.encode())
        job.starts[mode] = (path, sha(path), dict(streams={}, pooling=mode))
    return job


def test_first_config_matches_legacy_save(tmp_path, monkeypatch):
    """Check the P4 resume configuration against the original snapshot writer."""
    job = stub(tmp_path)
    path, digest, requested = train.first_config(job, "mean")
    cfg = dict(
        job.cfg,
        v5b=dict(job.cfg["v5b"], schedule_epochs=[1], order_sha256=job.pilot_orders),
        status_ablation=job.starts["mean"][2],
    )
    ctx = train.CheckpointContext(
        123, "test", {}, "mock", train.PolyLossWeights(), "fixture", joint_config=cfg
    )
    folder = tmp_path / "legacy" / "p4" / "mean_shared"
    folder.mkdir(parents=True)

    def fake_checkpoint(path, *, epoch, global_step, context, **kwargs):
        """Only serialize metadata required for checking the saved configuration."""
        torch.save(
            dict(
                epoch=epoch,
                global_step=global_step,
                optimizer_state_dict=dict(state={1: 2}),
                joint_config=context.joint_config,
            ),
            path,
        )

    monkeypatch.setattr(control, "save_checkpoint", fake_checkpoint)
    control.save_control(
        2,
        folder=folder,
        mode="mean",
        plan=dict(steps=2, streams={}),
        state=ResumeState(0, 0, 123),
        model=None,
        optimizer=None,
        context=ctx,
        work=tmp_path,
        data=job.data,
    )
    saved = torch.load(folder / path.name, map_location="cpu", weights_only=True)
    assert digest == sha(path)
    assert requested == saved["joint_config"]
    assert requested["diagnostic_control"]["status_pooling"] == "mean"


@pytest.mark.parametrize("stage", ["p0", "p1"])
def test_continuation_driver(tmp_path, monkeypatch, stage):
    """Keep AdamW age and group rates, check epoch order and pair new tables."""
    job = stub(tmp_path)
    seen = []
    folder = tmp_path / stage
    folder.mkdir()

    def restore(path, meta, cfg, weights, device, epoch):
        """Emulate restoration of named optimizer groups, moments and step."""
        assert cfg["head_learning_rate"] == 1e-3
        model = SimpleNamespace(basecaller=torch.nn.Linear(1, 1))
        opt = SimpleNamespace(
            param_groups=[
                dict(group_name="poly_heads", lr=1e-3),
                dict(group_name="encoder_tail", lr=1e-5),
            ],
            age=epoch * 2,
        )
        return model, opt, ResumeState(epoch, epoch * 2, 123)

    def verify(model, opt, cfg, step):
        """No reset, no encoder LR change."""
        assert opt.age == step
        assert opt.param_groups[0]["lr"] == cfg["head_learning_rate"]
        assert opt.param_groups[1]["lr"] == cfg["encoder_learning_rate"] == 1e-5

    def update(model, opt, sets, frame, mode, plan, state, cfg, *args):
        """Advance a mock optimizer by two steps, without calling a training loop."""
        verify(model, opt, cfg, state.global_step)
        seen.append((mode, state.epoch + 1, cfg["head_learning_rate"]))
        assert len(sets["length_train"]) == 3
        with torch.no_grad():
            model.basecaller.weight.add_(1)
        opt.age += 2
        return opt.age

    def validate(job, model, sets, mode, policy, tag, dest):
        """Emit a small synthetic validation table for the downstream gate audit."""
        rows = predictions(tag)
        rows.to_csv(dest / "reads.tsv", sep="\t")
        return (
            rows,
            dict(model=tag),
            *(pd.DataFrame(dict(model=[tag])) for _ in range(3)),
        )

    monkeypatch.setattr(train, "restore_control", restore)
    monkeypatch.setattr(train, "verify_optimizer", verify)
    monkeypatch.setattr(train, "controlled_updates", update)
    monkeypatch.setattr(train, "streams", lambda sets, reader: sets)
    monkeypatch.setattr(train, "save_control", lambda *a, **k: None)
    monkeypatch.setattr(train, "validation", validate)
    monkeypatch.setattr(train, "rng_state", lambda device: (torch.get_rng_state(),))
    monkeypatch.setattr(torch.random, "fork_rng", lambda **kw: nullcontext())
    records = train.train_stage(job, dict(git="g", bonito="b"), stage, folder)
    checks = read_json(folder / "checks.json")
    assert checks["matched_rng"]
    assert len(records) == len(seen)
    if stage == "p0":
        assert seen == [("sum", 6, 3e-4), ("sum", 6, 1e-4)]
        assert checks["global_step"] == 12
    else:
        assert seen == [(m, e, 1e-3) for m in ("sum", "mean") for e in (2, 3)]
        assert checks["global_step"] == 6
    assert job.cfg["head_learning_rate"] == 1e-3
    assert train.check_steps("p0", 3500) == [
        256,
        512,
        1024,
        1536,
        2048,
        2560,
        3072,
        3500,
    ]
    assert train.check_steps("p1", 256) == [256]
    assert train.check_steps("p1", 3500) == [2048, 3500]


def test_standalone_gate_with_two_runs(tmp_path, monkeypatch):
    """Exercise the P2 command with independent mock P0 and P1 outputs."""
    import sys

    import stability
    from run import write_json

    root = tmp_path / "results"
    source = root / "v5b_status_ablation" / "previous"
    archive = source / "p1"
    archive.mkdir(parents=True)
    meta = dict(
        settings=dict(name="previous"),
        status="complete",
        test_evaluated=False,
        seed=7,
        stages=["p1"],
        order=fingerprint(predictions("fixture").index),
        label_source="mock",
        source_sha256={},
        model={},
        model_source={},
        manifest_schema="toy",
        checkpoint_sha256="fake",
        loss={},
        lambda_basecall=0.1,
        coordinates="test",
    )
    write_json(source / "complete.json", meta)
    tags = ["C5", "sum_0256", "mean_2048", "sum_3500", "mean_3500"]
    stats = archive / "summary.tsv"
    pd.DataFrame({"model": tags}).to_csv(stats, sep="\t", index=False)
    write_json(
        archive / "complete.json",
        dict(**meta, stage="p1", sha256={"summary.tsv": sha(stats)}),
    )
    for tag in tags:
        (archive / tag).mkdir()
        predictions(tag).to_csv(archive / tag / "reads.tsv", sep="\t")
    for stage in ("p0", "p1"):
        run = root / "v5b_stability" / stage
        run.mkdir(parents=True)
        table = run / "reads.tsv"
        predictions("test").to_csv(table, sep="\t")
        write_json(
            run / "complete.json",
            dict(
                status="complete",
                test_evaluated=False,
                ablation_sha256=sha(source / "complete.json"),
                stages=[stage],
                predictions={stage: {"test": dict(path=table.name, sha256=sha(table))}},
            ),
        )
    paths = SimpleNamespace(results_dir="results", pod5_root=None)
    monkeypatch.setattr(
        stability, "local_roots", lambda config: (paths, tmp_path, tmp_path / "raw")
    )
    monkeypatch.setattr(stability, "git", lambda repo: "toy")
    cmd = [
        "stability.py",
        "p2",
        "--source",
        "previous",
        "--name",
        "gate",
        "--include",
        "p0",
        "p1",
    ]
    result = root / "v5b_stability" / "gate"
    monkeypatch.setattr(sys, "argv", cmd + ["--dry-run"])
    stability.main()
    assert not result.exists()
    monkeypatch.setattr(sys, "argv", cmd + ["--run"])
    stability.main()
    counts = (
        pd.read_csv(result / "p2" / "summary.tsv", sep="\t").groupby("model").size()
    )
    assert counts.eq(5).all() and set(counts.index) == set(
        tags + ["p0/test", "p1/test"]
    )
    assert read_json(result / "complete.json")["status"] == "complete"
    with pytest.raises(ValueError, match="fresh"):
        stability.main()

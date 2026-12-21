"""CPU tests for the isolated follow-up. No POD5, Bonito weights or GPU."""

import numpy as np
import pandas as pd
import pytest
import torch
from analysis_tables import associations, bias_audit, paired, publish, score
from cohort import CLASSES, FILE, NT
from conflict import aggregate, contributions, gradient_metrics
from experiment import safe, snapshots
from operations import LocationOnlyLoss, validate_snapshot
from probe import pooling

from holypoly.models.poly_heads import PolyAuxiliaryOutput, masked_status_loss
from holypoly.models.tcn_heads import TCNLengthHead, TCNLocationHead
from holypoly.training.losses import PolyAuxiliaryLoss, PolyLossWeights


def rows():
    """Four synthetic predictions with one branch disagreement and a failure."""
    frame = pd.DataFrame(
        {
            NT: [0, 20, 20, 40],
            FILE: "fake",
            "model": "test",
            "label_status": ["zero_nt"] + ["poly_present"] * 3,
            "predicted_nt": [5.0, 21.0, 9.0, 40.0],
            "valid_frames": [96, 35, 72, 90],
            "bias_only": [1, 0, 1, 1],
            "gelu_zero": [1, 0, 1, 1],
        }
    )
    loc = np.array([[0.0, 5, 0], [3, 0, 0], [6, 0, 0], [0, 0, 5]])
    length = np.array([[1.0, 0, 0], [0, 6, 0], [1, 0, 0], [1, 0, 0]])
    shared = (loc + length) / 2
    for k, c in enumerate(CLASSES):
        frame["location_logit_" + c] = loc[:, k]
        frame["mean_length_logit_" + c] = length[:, k]
    for key, values in (("location", loc), ("length", length), ("shared", shared)):
        frame[key + "_status"] = np.array(CLASSES)[values.argmax(1)]
    frame["prob_zero_nt"] = np.exp(shared[:, 1]) / np.exp(shared).sum(1)
    frame["saved_nt"] = frame.predicted_nt
    return frame


def test_frame_bins_and_bias():
    """A constant margin has undefined correlation. Frame edges are inclusive."""
    df = rows()
    data = associations(df, "mean", [40, 72])
    bins = data[(data.branch == "length") & (data.stratum == NT + "+frame_bin")]
    assert bins.n.sum() == 4
    assert bins[bins[NT].eq(20)].zero_calls.to_list() == [1, 0]
    assert data.loc[
        data.stratum.eq(NT) & data[NT].eq(20) & data.branch.eq("length"), "spearman"
    ].item() == pytest.approx(-1)
    result = bias_audit(df, "mean")
    assert result["positive_group"] == result["shared_flips_if_bias_only"] == 1
    df["bias_only"] = 0
    assert np.isnan(bias_audit(df, "mean")["shared_flips_if_bias_only"])


def test_active_status_and_pairing(tmp_path):
    """Keep shared predictions, score location separately and count failures."""
    df = rows()
    base = score(df, "baseline", "mean", "shared", 0.02)
    loc = score(df, "candidate", "mean", "location", 0.02)
    assert loc[0].shared_status.equals(df.shared_status)
    assert loc[0].active_status.equals(df.location_status)
    assert loc[1]["status_errors"] == base[1]["status_errors"] - 1
    assert loc[1]["failure"] == 1 and loc[1]["within_10_pct"] == 50
    assert np.array_equal(loc[0].predicted_nt, df.predicted_nt)
    pairs = paired(base[0], loc[0])
    assert pairs[0]["net"] == 0
    publish(tmp_path, [base, loc], pairs)
    assert len(pd.read_csv(tmp_path / "branches.tsv", sep="\t")) == 6
    with pytest.raises(ValueError, match="unpaired"):
        paired(base[0], loc[0].iloc[::-1])


@pytest.mark.parametrize("mode", ["sum", "mean"])
def test_ce_path_and_location_only(mode):
    """Compare the split gradient to direct shared CE and test length isolation."""
    torch.manual_seed(37)
    head = TCNLengthHead(8, length_head_type="gated_rate_integral").eval()
    location = TCNLocationHead(8).eval()
    x = torch.randn(4, 9, 8, requires_grad=True)
    mask = torch.arange(9)[None, :] >= torch.tensor([[9], [8], [3], [7]])
    target = torch.tensor([0, 1, 2, -100])
    labels = torch.tensor([20.0, 0.0, float("nan"), 20.0])
    args = (torch.full((4, 9), -100), labels, target)
    weights = PolyLossWeights(
        lambda_location=0.0, lambda_status=0.75, length_loss="huber"
    )
    with pooling(head, mode):
        output = PolyAuxiliaryOutput(
            x, mask, location(x, mask), head(x, mask, s_local=torch.ones(4) * 8)
        )
    original = PolyAuxiliaryLoss(weights)(output, *args)
    ce = original["weighted_status_loss"]
    a, b = contributions(output, ce)
    direct = torch.autograd.grad(ce, x, retain_graph=True)[0]
    split = torch.autograd.grad(a + b, x, retain_graph=True)[0]
    torch.testing.assert_close(split, direct)
    terms = LocationOnlyLoss(weights)(output, *args)
    torch.testing.assert_close(
        terms["status_loss"], masked_status_loss(output.location.status_logits, target)
    )
    torch.testing.assert_close(terms["length_loss"], original["length_loss"])
    terms["total_loss"].backward()
    assert all(p.grad is None for p in head.status_classifier.parameters())
    assert head.gate_proj.weight.grad.norm() > 0
    assert location.status_classifier[-1].weight.grad.norm() > 0
    assert torch.isfinite(x.grad).all()


def test_conflict_cases():
    """Negative, absent and exactly zero derivatives use distinct denominators."""
    x, y = torch.tensor(1.0, requires_grad=True), torch.tensor(2.0, requires_grad=True)
    records = gradient_metrics(
        {"encoder": [x], "length": [y]},
        dict(
            regression=2 * x + y, via_location=-4 * x, via_length=x + 0 * y, basecall=x
        ),
    )
    frame = pd.DataFrame(records).assign(model="toy", batch_index=0)
    result = aggregate(frame)
    main = result[(result.left == "regression") & (result.right == "status")].set_index(
        "module"
    )
    assert main.loc["encoder", "median_cosine"] == pytest.approx(-1)
    assert main.loc["encoder", "conflict_fraction"] == 1
    assert main.loc["length", "right_paths"] == 1
    assert main.loc["length", "comparable"] == 0
    assert np.isnan(main.loc["length", "conflict_fraction"])
    assert x.grad is y.grad is None


@pytest.mark.parametrize("step", [256, 3500])
def test_checkpoint_identity(tmp_path, step):
    """Reject a swapped pool or pass-through epoch tag even when shapes match."""
    plan = dict(
        steps=3500,
        start_epoch=5,
        checkpoint_sha256="origin",
        streams={},
        save_steps=[256],
    )
    details = dict(
        diagnostic_only=True,
        target_epoch=6,
        epoch_complete=step == 3500,
        streams={},
        completed_steps_in_epoch=step,
        status_pooling="mean",
    )
    saved = dict(
        global_step=17500 + step,
        epoch=5 + int(step == 3500),
        branch_origin=dict(sha256="origin"),
        joint_config=dict(diagnostic_control=details),
    )
    validate_snapshot(saved, "mean", step, plan, {})
    with pytest.raises(ValueError, match="wrong pooling"):
        validate_snapshot(saved, "sum", step, plan, {})
    saved["epoch"] += 1
    with pytest.raises(ValueError):
        validate_snapshot(saved, "mean", step, plan, {})
    train = dict(arms={})
    for mode in ("sum", "mean"):
        path = tmp_path / f"control_{mode}"
        path.mkdir()
        train["arms"][mode] = {"sha256": {}}
        for filename in ("step_0256.pt", "epoch_0006.pt"):
            (path / filename).write_bytes(b"mock")
            train["arms"][mode]["sha256"][filename] = "fake"
    jobs = list(snapshots(plan, train, tmp_path))
    assert [(k, n) for k, n, *_ in jobs] == [
        ("sum", 256),
        ("mean", 256),
        ("sum", 3500),
        ("mean", 3500),
    ]


def test_path_guards(tmp_path):
    """Refuse writes into data or via symlinks."""
    data = tmp_path / "data"
    data.mkdir()
    (tmp_path / "link").symlink_to(data)
    for path in (
        data / "result",
        tmp_path / "link" / "result",
        tmp_path / ".." / "other",
    ):
        with pytest.raises(ValueError, match="unsafe"):
            safe(path, tmp_path, (data,))


def test_pod5_selection():
    """A single-stage POD5 rebuild never needs unrequested train batches."""
    from experiment import required_records

    streams = dict(
        length_train=list(range(22)),
        sequence_train=list(range(3)),
        length_validation=[23],
        sequence_validation=[24],
    )
    val = required_records(streams, ["p1"], 10, 3, [2])
    assert not val["length_train"] and val["length_validation"] == [23]
    grad = required_records(streams, ["p2"], 10, 3, [0, 2])
    assert grad == dict(length_train=[*range(10), 20, 21], sequence_train=[0, 2])
    paired_sets = required_records(streams, ["p3"], 10, 1, [2])
    assert paired_sets["length_train"] == list(range(10))
    assert paired_sets["sequence_train"] == [0]


@pytest.mark.parametrize("stage", ["p3", "p4"])
def test_pair_driver(stage, tmp_path, monkeypatch):
    """Exercise both schedules and reports with fake updates and synthetic rows."""
    from types import SimpleNamespace

    import control
    import operations
    from cohort import read_json, sha

    cfg = dict(
        length_batch_size=2,
        lambda_basecall=0.1,
        gradient_clip_norm=2.0,
        v5b=dict(draws_per_epoch=dict(sequence=2)),
    )
    config = tmp_path / "config.toml"
    config.write_text("fixture = true")
    c5 = tmp_path / "stub"
    c5.write_bytes(b"toy")
    sets = {
        k: [SimpleNamespace(read_id=str(i)) for i in range(n)]
        for k, n in zip(
            [
                "length_train",
                "sequence_train",
                "length_validation",
                "sequence_validation",
            ],
            [3, 2, 4, 1],
            strict=True,
        )
    }
    ctx = SimpleNamespace(
        cfg=cfg,
        steps=2,
        plan=dict(
            seed=42,
            loss={},
            steps=2,
            manifest_schema="fake",
            checkpoint_sha256=sha(c5),
            streams={"sequence_validation": {"n": 1}},
        ),
        sixth=sets,
        index_orders={1: {}, 6: {}},
        first=sets,
        c5=c5,
        reader=None,
        work=tmp_path,
        data=tmp_path / "raw",
        files={"model_config": config},
        device="cpu",
        frame=None,
        out=tmp_path,
    )

    def mock_start(inputs, epoch, weights):
        """Supply a small classifier with a separate, mutable encoder stub."""
        torch.manual_seed(4)
        model = SimpleNamespace(
            basecaller=torch.nn.Linear(1, 1),
            length_head=TCNLengthHead(8, length_head_type="gated_rate_integral"),
        )
        state = SimpleNamespace(epoch=epoch - 1, global_step=(epoch - 1) * 2)
        return model, None, state, dict(epoch=epoch - 1)

    def mock_epoch(model, loader, heads, criterion, opt, **kwargs):
        """Simulate two known hook sequences, including a short last batch."""
        assert len(list(heads)) == 2
        for group in loader.batch_sampler:
            with torch.no_grad():
                model.basecaller.weight.add_(0.1)
            x = torch.ones(len(group), 5, 8)
            out = model.length_head(
                x,
                torch.zeros(len(group), 5, dtype=torch.bool),
                s_local=torch.ones(len(group)) * 8,
            )
            if not isinstance(criterion, LocationOnlyLoss):
                out.status_logits.sum().backward()
        return SimpleNamespace(
            examples=3,
            global_step=kwargs["global_step"] + 2,
            losses={"length_loss": 0.0, "status_loss": 1.0},
        ), dict(sequence_examples=2)

    def mock_checkpoint(path, *, global_step, context, epoch, **kwargs):
        """Save only progress metadata for the diagnostic reader."""
        torch.save(
            dict(
                global_step=global_step,
                joint_config=context.joint_config,
                epoch=epoch,
                optimizer_state_dict=dict(state={1: 1}),
            ),
            path,
        )

    def mock_eval(*args):
        """Supply matching location and length fields for either pooling mode."""
        frame = rows()
        for lab in CLASSES:
            frame["sum_length_logit_" + lab] = frame["mean_length_logit_" + lab]
        return frame

    monkeypatch.setattr(operations, "start_arm", mock_start)
    monkeypatch.setattr(operations, "rng_state", lambda _: (torch.tensor([1]),) * 2)
    monkeypatch.setattr(operations, "streams", lambda data, reader: data)
    monkeypatch.setattr(operations, "verify_optimizer", lambda *args: None)
    monkeypatch.setattr(operations, "train_joint_epoch", mock_epoch)
    monkeypatch.setattr(operations, "evaluate", mock_eval)
    monkeypatch.setattr(
        operations,
        "validate_sequences",
        lambda *args, **kwargs: dict(sequence_examples=1, reference_edit_rate=0.05),
    )
    monkeypatch.setattr(control, "save_checkpoint", mock_checkpoint)
    operations.train_pair(stage, tmp_path, ctx, dict(git="fixture", bonito="fixture"))
    summary = pd.read_csv(tmp_path / "summary.tsv", sep="\t")
    assert summary.status_errors.tolist() == ([2, 1] if stage == "p3" else [2, 2, 1])
    assert read_json(tmp_path / "checks.json")["global_step"] == (
        12 if stage == "p3" else 2
    )
    assert read_json(tmp_path / "sum_location" / "training.json")["frozen_verified"]


def test_replay_driver(tmp_path, monkeypatch):
    """Mock GPU inference and verify paired rows plus all endpoint comparisons."""
    from types import SimpleNamespace

    import operations

    frame = rows()
    frame["C_e5"] = frame.predicted_nt
    frame["C_e5_status"] = frame.shared_status

    def fake_eval(*args):
        """Return synthetic logits and classes for both replay modes."""
        df = frame.copy()
        for name in CLASSES:
            df["sum_length_logit_" + name] = df["mean_length_logit_" + name]
        return df

    inputs = SimpleNamespace(
        plan=dict(
            steps=2, checkpoint_sha256="mock", streams={"sequence_validation": {"n": 1}}
        ),
        sixth={},
        reader=None,
        slots=[1],
        c5="fixture",
        device="cpu",
        jobs=[(mode, i, "fixture", "mock") for i in (1, 2) for mode in ("sum", "mean")],
        cfg=dict(length_batch_size=2),
        frame=frame,
        source=tmp_path,
        train=dict(arms=dict(sum={}, mean={})),
    )
    monkeypatch.setattr(
        operations,
        "streams",
        lambda *args: {"sequence_validation": [0], "length_validation": [0]},
    )
    monkeypatch.setattr(operations, "new_model", lambda *args: object())
    monkeypatch.setattr(operations, "restore_snapshot", lambda *args: None)
    monkeypatch.setattr(operations, "archived", lambda *args: frame)
    monkeypatch.setattr(operations, "evaluate", fake_eval)
    monkeypatch.setattr(
        operations,
        "validate_sequences",
        lambda *args, **kwargs: dict(sequence_examples=1, reference_edit_rate=0.05),
    )
    operations.replay("p1", tmp_path, inputs)
    assert pd.read_csv(tmp_path / "replay.tsv", sep="\t").strict_pass.all()
    summary = pd.read_csv(tmp_path / "summary.tsv", sep="\t")
    assert summary.pooling.tolist() == ["sum", "sum", "mean", "sum", "mean"]
    pairs = pd.read_csv(tmp_path / "paired.tsv", sep="\t")
    assert len(pairs.query("nominal_length_nt=='all'")) == 6
    assert pairs.net.eq(0).all()

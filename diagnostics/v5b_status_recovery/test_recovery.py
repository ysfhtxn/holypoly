"""Synthetic checks for paired pooling and validation drift reporting."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from cohort import NT
from probe import annotate, features, pooling, view
from probes import capture
from study import requests, select

from holypoly.models.tcn_heads import TCNLengthHead


def test_drift_categories():
    """Large precision drift, boundary flips and status flips remain distinct."""
    df = pd.DataFrame(
        {
            NT: [40] * 4,
            "shared_status": ["poly_present"] * 4,
            "predicted_nt": [40.014, 29.999, 40.001, 40.002],
            "prob_zero_nt": 0.1,
        }
    )
    summary, issues = annotate(
        "model",
        df,
        [40, 30, 40, 40],
        ["poly_present"] * 2 + ["zero_nt", "poly_present"],
    )
    assert (
        summary["above_atol"]
        == summary["group_changed"]
        == summary["status_changed"]
        == 1
    )
    assert not summary["strict_pass"] and issues.index.tolist() == [0, 1, 2]
    assert df.saved_nt.to_list() == [40, 30, 40, 40]


@pytest.mark.parametrize("batch", [1, 3])
def test_paired_pooling(batch):
    """Only classifier inputs change. Padded features never enter the mean."""
    torch.manual_seed(389)
    head = TCNLengthHead(7, length_head_type="gated_rate_integral").eval()
    x = torch.randn(batch, 9, 7)
    mask = torch.arange(9)[None, :] >= torch.arange(3, 3 + batch)[:, None]
    x[mask] = float("nan")
    location = SimpleNamespace(status_logits=torch.randn(batch, 3))
    result = {}
    for mode in ("sum", "mean"):
        with pooling(head, mode), capture(head) as obs:
            y = head(x, mask, s_local=torch.full((batch,), 10.0))
            out = SimpleNamespace(
                length=y, location=location, feature_padding_mask=mask
            )
            array, cols = features(head, obs, out, mode)
            tab = view(pd.DataFrame(array, columns=cols), mode)
            assert np.isfinite(array).all()
            assert np.allclose(tab.sum_feature_norm, tab.mean_feature_norm * tab.frames)
            result[mode] = (array, y)
            y.status_logits.sum().backward()
            assert head.status_classifier[0].weight.grad is not None
            head.zero_grad(set_to_none=True)
    np.testing.assert_array_equal(result["sum"][0], result["mean"][0])
    assert torch.equal(result["sum"][1].length_nt, result["mean"][1].length_nt)
    assert not torch.equal(
        result["sum"][1].status_logits, result["mean"][1].status_logits
    )
    assert not head.status_classifier._forward_pre_hooks and not head._forward_pre_hooks


def test_split_guard():
    """Reject a read shared between streams in different splits before any I/O."""
    item = dict(read_id="fake", pod5_path="unused", raw_signal_length=50)
    with pytest.raises(ValueError, match="identity"):
        requests(
            dict(
                length_train=[SimpleNamespace(**item, split="train")],
                sequence_validation=[SimpleNamespace(**item, split="validation")],
            ),
            None,
        )


def test_prefix():
    """Sample only the sixth schedule, preserving precomputed order and split."""
    train = [SimpleNamespace(read_id=f"t{i}", split="train") for i in range(6)]
    validation = [
        SimpleNamespace(
            read_id=f"v{i}",
            split="validation",
            nominal_length_nt=20,
            chunk_start_sample=6,
            chunk_end_sample=12,
            s_local=4,
            label_source="test",
        )
        for i in range(3)
    ]
    frame = pd.DataFrame([vars(i) for i in validation]).set_index("read_id")
    order = []
    study = SimpleNamespace(
        records=train + validation,
        sequences=train + validation,
        _generate=lambda arm, epoch: order.append((arm, epoch)),
        draws={"sequence": 3},
        indices={"length": [4, 3, 1, 2, 0, 5], "sequence": [1, 4, 3]},
        seed=42,
        batch=2,
        members={i.read_id: SimpleNamespace(nt=20) for i in validation},
    )
    streams = select(study, frame, 2, 2)
    assert order == [("C", 6)]
    assert [i.read_id for i in streams["length_train"]] == ["t4", "t3", "t1", "t2"]
    assert [i.read_id for i in streams["sequence_train"]] == ["t1", "t4"]
    assert len(streams["sequence_validation"]) == 2


def test_activation_and_gradient_monitor():
    """Retain the gradient, record its magnitude, and ensure a removable hook."""
    from control import monitor

    torch.manual_seed(5)
    head = TCNLengthHead(7, length_head_type="gated_rate_integral")
    with monitor(head) as log:
        head.status_classifier(torch.randn(4, 128)).square().sum().backward()
    assert len(log) == 1 and log[0][0] == 4
    assert torch.equal(log[0][2], head.status_classifier[0].weight.grad.norm())
    assert torch.isfinite(log[0][2]) and log[0][2] > 0
    assert not head.status_classifier[1]._forward_hooks


def test_trajectory_is_paired():
    """Use two full fixed batches per nominal value and exclude mixed batches."""
    from control import trajectory_ids

    df = pd.DataFrame({NT: [0] * 13 + [20] * 15 + [40] * 12})
    idx = trajectory_ids(df, 4, 42)
    assert idx == trajectory_ids(df, 4, 42)
    assert len(set(idx)) == 24
    assert df.iloc[idx].groupby(NT).size().tolist() == [8, 8, 8]
    assert all(idx[j] % 4 == 0 for j in range(0, 24, 4))


def test_classifier_exception_removes_hooks():
    """An interrupted mean forward must not affect later sum forwards."""
    head = TCNLengthHead(7, length_head_type="gated_rate_integral")
    with (
        pytest.raises(ValueError, match="missing length head input"),
        pooling(head, "mean"),
    ):
        head.status_classifier(torch.ones(1, 128))
    assert not head.status_classifier._forward_pre_hooks and not head._forward_pre_hooks


def test_report_and_advice():
    """Keep failures separate from zero and flag status versus length tradeoffs."""
    from decision import advice, summary

    df = pd.DataFrame(
        {
            NT: [0, 0, 20, 20, 40],
            "shared_status": [
                "zero_nt",
                "failure",
                "poly_present",
                "poly_present",
                "zero_nt",
            ],
            "label_status": ["zero_nt"] * 2 + ["poly_present"] * 3,
            "saved_nt": [0, 0, 20, 60, 40],
            "gelu_zero": 0,
            "bias_only": 0,
            "model": "test",
        }
    )
    baseline = summary(df, "sum")
    assert baseline["failure"] == 1 and baseline["within_10_pct"] == 60
    assert baseline["positive_within_10_pct"] == 75 and baseline["status_errors"] == 2
    control = dict(baseline, edit_pct=5.0, bias_only=4)
    candidate = dict(control, status_errors=1, bias_only=1, failure=0)
    assert "第 6 轮" in advice(True, baseline, control, candidate)[0]
    assert "暂缓" in advice(False, baseline, control, candidate)[0]
    assert "暂缓" in advice(True, baseline, control, dict(candidate, zero_over_10=3))[0]


def test_relocated_paths(tmp_path):
    """Support different work and POD5 mounts without changing the input manifest."""
    from cohort import relocated
    from portable import input_paths, sequence_rows

    from holypoly.datasets.prepare_sequence import (
        BOUNDARY_SOURCE,
        LABEL_SOURCE,
        VERSION,
    )
    from holypoly.training.data import ManifestSplit

    new = tmp_path / "new"
    previous = tmp_path / "old"
    dataset = new / "dataset"
    model = new / "models"
    raw = tmp_path / "current_raw"
    old_raw = tmp_path / "old_raw"
    for directory in [dataset, model, raw]:
        directory.mkdir(parents=True)
    for name in [
        "quality.tsv",
        "read_audit.tsv",
        "v5_a_dataset.json",
        "length.tsv",
        "summary.json",
        "sequence.tsv",
    ]:
        (dataset / name).touch()
    for name in ["weights", "config.toml"]:
        (model / name).touch()
    (raw / "x.pod5").touch()
    args = SimpleNamespace(dataset_dir="dataset")
    meta = {
        "files": dict(
            length_manifest=dataset / "length.tsv",
            model_config=model / "config.toml",
            bonito_weights=model / "weights",
            sequence_manifest=previous / "dataset" / "sequence.tsv",
        )
    }
    files = input_paths(
        args,
        {"result_dir": previous / "results/training_evaluation/C"},
        meta,
        new,
        tmp_path / "data",
        raw,
    )
    assert files["sequence_manifest"] == dataset / "sequence.tsv"
    row = dict(
        manifest_version=VERSION,
        read_id="fake",
        pod5_path=str(old_raw / "x.pod5"),
        split="train",
        orientation="forward",
        raw_signal_length="60",
        chunk_start_sample="0",
        chunk_end_sample="12",
        sequence_target="ACGT",
        reference_start_base="0",
        reference_end_base="4",
        label_source=LABEL_SOURCE,
        boundary_source=BOUNDARY_SOURCE,
        source_manifest_sha256="a" * 64,
        reference_sha256="b" * 64,
    )
    path = files["sequence_manifest"]
    path.write_text("\t".join(row) + "\n" + "\t".join(row.values()) + "\n")
    original = path.read_bytes()
    records = [
        SimpleNamespace(
            read_id="fake",
            pod5_path=raw / "x.pod5",
            split=ManifestSplit.TRAIN,
            orientation="forward",
            raw_signal_length=60,
            chunk_start_sample=12,
        )
    ]
    mapped = sequence_rows(
        path,
        tmp_path,
        old_raw,
        raw,
        lambda x: relocated(x, old_raw, raw),
        records,
        "a" * 64,
        tmp_path / "data",
    )
    assert mapped[0].pod5_path == raw / "x.pod5" and path.read_bytes() == original
    with pytest.raises(ValueError, match="outside"):
        relocated(old_raw / ".." / "x.pod5", old_raw, raw)


def test_checkpoint_receipts(tmp_path, monkeypatch):
    """Write a synthetic probe and exercise P3 on both receipt formats."""
    import json

    import probe
    from cohort import sha
    from control import verify_c5

    path = tmp_path / "run-C" / "heads.epoch_0005.pt"
    path.parent.mkdir()
    path.write_bytes(b"fixture")
    digest = sha(path)
    parent = dict(
        checkpoint_sha256=digest,
        completed_epoch=5,
        global_step=17500,
        joint_config={
            "length_batch_size": 16,
            "v5b": {"draws_per_epoch": {"sequence": 3500}},
        },
    )
    meta = dict(
        files=dict.fromkeys(["bonito_weights", "model_config"], str(path)),
        sha256=dict.fromkeys(["bonito_weights", "model_config"], digest),
    )
    frame = pd.DataFrame({NT: [20], "C_e5": [19.0], "C_e5_status": ["poly_present"]})
    rows = pd.DataFrame(
        {
            NT: [20],
            "predicted_nt": [19.0],
            "prob_zero_nt": [0.1],
            "shared_status": ["poly_present"],
        }
    )

    def fake_restore(*args):
        """Match the original frame loader's weight digest field."""
        return object(), dict(
            checkpoint=str(path), sha256=digest, epoch=5, global_step=17500
        )

    def fake_summary(folder, *args):
        """Make the table artifacts without loading any real weights."""
        for name in ["thresholds.tsv", "by_length.tsv", "activation.tsv"]:
            (folder / name).write_text("fixture")
        return []

    monkeypatch.setattr(probe, "restore", fake_restore)
    monkeypatch.setattr(probe, "PolyTrainingDataset", lambda *_: [])
    monkeypatch.setattr(probe, "evaluate", lambda *_: rows)
    monkeypatch.setattr(probe, "summarize", fake_summary)
    info = dict(status="complete")
    probe.run_probes(
        tmp_path,
        {"length_validation": []},
        None,
        frame,
        {"C_e5": (5, path, parent)},
        meta,
        None,
        {"thresholds": [0.7]},
        info,
    )
    saved = info["models"]["C_e5"]
    receipt = tmp_path / "probe.json"
    receipt.write_text(json.dumps(info))
    assert saved["checkpoint_sha256"] == digest and len(saved["sha256"]) == 5
    assert verify_c5(tmp_path, path, parent) == "training_summary_and_replay"
    saved["checkpoint_sha256"] = "0" * 64
    receipt.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="differs from replay"):
        verify_c5(tmp_path, path, parent)

    del saved["checkpoint_sha256"]
    receipt.write_text(json.dumps(info))
    (tmp_path / "C_e5" / "audit.json").write_text(json.dumps(saved))
    assert verify_c5(tmp_path, path, parent) == "training_summary_and_legacy_audit"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="differs from training summary"):
        verify_c5(tmp_path, path, parent)
    path.write_bytes(b"fixture")
    (tmp_path / "C_e5" / "thresholds.tsv").write_text("changed")
    with pytest.raises(ValueError, match="changed legacy"):
        verify_c5(tmp_path, path, parent)

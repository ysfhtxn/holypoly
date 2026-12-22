"""CPU fixtures for the isolated duration and extrapolation diagnostics."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from cohort import LABEL, NT
from contrasts import LENGTHS, arms, configure_rate, head_for, schedule_for, validation
from independent import external_frame
from interventions import select_panel, streams
from limits import STAGES, choose
from saturation import probe_batch, splice
from scoring import evaluate, hinges, summarize

from holypoly.models.joint_model import JointHolypolyModel, create_joint_optimizer
from holypoly.training.data import (
    ManifestLabelStatus,
    ManifestPolyType,
    ManifestSplit,
    ManifestSupervisionMode,
    PolyTrainingDataset,
    PolyTrainingRecord,
    collate_poly_training_examples,
)
from holypoly.training.v5b_sampling import Member
from tests.isolated.helpers import tiny_v5_basecaller

HEAD = dict(
    head_type="tcn",
    length_head_type="gated_rate_integral",
    length_head_mode="sum",
    init_alpha=0.83,
    rate_beta=0.25,
    poly_stride=6,
    s_local_clamp=[4.0, 60.0],
)
PLAN = dict(
    model_config=HEAD,
    batch=2,
    settings=dict(chunk_size_samples=2400),
    manifest_schema="construct-nominal-head-poly-v4",
)


def toy_model(arm):
    """Instantiate a tiny deterministic model with the production TCN."""
    torch.manual_seed(43)
    model = JointHolypolyModel(
        tiny_v5_basecaller(), unfreeze_last_layers=0, **head_for(HEAD, arm)
    ).eval()
    configure_rate(model, arm)
    return model


def toy_records(tmp_path):
    """Two synthetic v4 examples with a shared dummy input and different end phases."""
    dummy = tmp_path / "synthetic"
    dummy.touch()
    return [
        PolyTrainingRecord(
            read_id=f"toy_{i}",
            pod5_path=dummy,
            pod5_file_id="file",
            split=ManifestSplit.VALIDATION,
            orientation="forward",
            raw_signal_length=size,
            chunk_start_sample=0,
            chunk_end_sample=size,
            poly_start_sample=None,
            poly_end_sample=None,
            poly_type=ManifestPolyType.POLY_A,
            true_length_nt=nt,
            label_status=ManifestLabelStatus.POLY_PRESENT,
            poly_is_complete=None,
            failure_reason="",
            manifest_version=PLAN["manifest_schema"],
            nominal_length_nt=nt,
            label_source=LABEL,
            supervision_mode=ManifestSupervisionMode.LENGTH_ONLY,
            model_input_samples=2400,
            head_excluded=True,
            head_boundary_sample=0,
            s_local=12.0,
        )
        for i, (nt, size) in enumerate([(200, 989), (300, 1200)])
    ]


def test_p4_sources(tmp_path):
    """Reject weak ground-truth claims, short constructs, duplicates and leakage."""
    data = toy_records(tmp_path)
    df = external_frame(data, PLAN, tmp_path, set(), None)
    assert df.evaluation_source.eq(LABEL).all()
    assert df.valid_frames.tolist() == [165, 200]
    with pytest.raises(ValueError, match="overlap"):
        external_frame(data, PLAN, tmp_path, {"toy_0"}, None)
    with pytest.raises(ValueError, match="invalid external"):
        external_frame(
            [replace(data[0], nominal_length_nt=150, true_length_nt=150)],
            PLAN,
            tmp_path,
            set(),
            None,
        )
    with pytest.raises(ValueError, match="duplicate"):
        external_frame(data + data, PLAN, tmp_path, set(), None)
    labels = df[["label_source"]].copy()
    labels["evidence_source"] = "toy independently measured"
    labels["verified_length_nt"] = [198, 305]
    with pytest.raises(ValueError, match="independent"):
        external_frame(data, PLAN, tmp_path, set(), labels)
    labels["label_source"] = "independently_verified_read_length"
    verified = external_frame(data, PLAN, tmp_path, set(), labels.iloc[::-1])
    assert verified.verified_length_nt.tolist() == [198, 305] and verified[
        NT
    ].tolist() == [200, 300]


def probe_inputs(tmp_path):
    """Make a two-read panel and its archived baseline from synthetic signals."""
    model = toy_model("original")
    records = toy_records(tmp_path)
    data = {r.read_id: torch.randn(r.raw_signal_length) for r in records}
    dataset = PolyTrainingDataset(records, lambda path, uid: data[uid])
    frame = external_frame(records, PLAN, tmp_path, set(), None)
    frame[NT] = [100, 150]
    frame["status_failure"] = False
    frame["matching_spans"] = ["[[0,989]]", "[[0,1200]]"]
    batch = collate_poly_training_examples(
        list(dataset), supervise_status=True, require_s_local=True
    )
    y = model.forward_poly(batch.signal, batch.raw_padding_mask, s_local=batch.s_local)
    frame["predicted_nt"] = y.length.length_nt.numpy()
    frame["nt_per_unit"] = 0.5
    panel = select_panel(frame, PLAN, 28, 2)
    original = dict(
        zip(frame.index, streams(y.length, frame.valid_frames.to_numpy()), strict=True)
    )
    return model, batch, panel, original


@torch.no_grad()
def test_probe_levels_and_positions(tmp_path):
    """Exact integral duplication is additive and distant TCN features stay local."""
    model, batch, panel, original = probe_inputs(tmp_path)
    rows, profiles = probe_batch(model, batch, panel, original, 6, "cpu", STAGES)
    assert len(rows) == 66 and profiles
    df = pd.DataFrame(rows)
    assert set(df.position) == {"archive", "left", "middle", "right"}
    assert set(df.method) == {"repeat", "reverse", "stretch"}
    assert set(df.level) == {"integral", "signal", "tcn"}
    assert np.allclose(
        df.new_gate_sum - df.original_gate_sum, df.response * df.added_frames
    )
    assert np.allclose(
        df.loc[df.level.eq("integral"), ["prefix_change", "suffix_change"]], 0
    )
    assert np.allclose(
        df.loc[df.level.eq("tcn"), ["far_prefix", "far_suffix"]], 0, atol=1e-4
    )
    for p in profiles:
        offset = p["added_frames"] if p["side"] == "prefix" else 0
        assert p["new_distance"] == pytest.approx(p["old_distance"] + offset)
    panel["predicted_nt"] += 1
    with pytest.raises(ValueError, match="drift"):
        probe_batch(model, batch, panel, original, 6, "cpu", STAGES)


@torch.no_grad()
def test_smoke_batch_replay(tmp_path, monkeypatch):
    """Simulate short-batch drift and reject discrepancies in the aligned replay."""
    model, batch, panel, original = probe_inputs(tmp_path)
    forward = model.forward_poly
    sizes = []

    def changed_short(x, mask, *, s_local):
        """Inject a single short-batch error without changing the full replay."""
        sizes.append(len(x))
        out = forward(x, mask, s_local=s_local)
        if len(x) == len(panel):
            out.length.frame_rate[0, 7] += 0.01
        return out

    monkeypatch.setattr(model, "forward_poly", changed_short)
    log = tmp_path / "baseline.tsv"
    args = (model, batch, panel, original, 6, "cpu", STAGES)
    rows, _ = probe_batch(*args, width=5, audit_path=log)
    assert sizes[0] == 2 and set(sizes[1:]) == {5}
    assert pd.DataFrame(rows).groupby("read_id").size().tolist() == [33, 33]
    audit = pd.read_csv(log, sep="\t")
    assert len(audit) == 4
    assert audit.loc[audit.role == "probe", "passed"].all()
    assert audit.loc[~audit.passed, "rate_peak_frame"].tolist() == [7]
    original["toy_1"][0][8] += 0.002
    failed = tmp_path / "failed.tsv"
    sizes.clear()
    with pytest.raises(ValueError, match="drift.*batch=5"):
        probe_batch(*args, width=5, audit_path=failed)
    assert sizes == [2, 5]
    audit = pd.read_csv(failed, sep="\t")
    bad = audit[(audit.role == "probe") & ~audit.passed]
    assert bad.gate_above.tolist() == [1] and bad.gate_peak_frame.tolist() == [8]


def test_splice():
    """A distant insertion must preserve the old suffix, odd end and padding."""
    x = torch.arange(400, dtype=torch.float32)[None, :, None]
    mask = torch.arange(400)[None, :] >= 173
    for method in ("repeat", "reverse", "stretch"):
        y, pad = splice(x, mask, [100], [132], 96, 1, method)
        assert (~pad).sum() == 269 and not y[0, 269:].any()
        assert torch.equal(y[0, :132], x[0, :132])
        assert torch.equal(y[0, 228:269], x[0, 132:173])
        assert y[0, 132, 0] == (99 if method == "reverse" else 52)
    with pytest.raises(ValueError, match="padding"):
        splice(x[:, :180], mask[:, :180], [100], [132], 96, 1, "repeat")


@pytest.mark.parametrize("arm", ["original", "fixed", "global", "holdout100"])
def test_rates_and_scoring(tmp_path, arm):
    """Check initial weights, optimizer groups, gradients and the integral."""
    model = toy_model(arm)
    ref = toy_model("original")
    assert all(
        torch.equal(t, ref.state_dict()[k]) for k, t in model.state_dict().items()
    )
    opt = create_joint_optimizer(
        model, head_learning_rate=1e-3, encoder_learning_rate=1e-5, weight_decay=0
    )
    params = set(opt.param_groups[0]["params"])
    head = model.length_head
    assert (head.log_alpha in params) == (arm != "fixed")
    assert (head.rate_proj.weight in params) == (arm in ("original", "holdout100"))
    records = toy_records(tmp_path)
    dataset = PolyTrainingDataset(
        records, lambda path, uid: torch.zeros(989 if uid == "toy_0" else 1200)
    )
    batch = collate_poly_training_examples(
        list(dataset), supervise_status=True, require_s_local=True
    )
    out = model.forward_poly(
        batch.signal, batch.raw_padding_mask, s_local=batch.s_local
    )
    out.length.length_nt.sum().backward()
    assert (head.log_alpha.grad is None) == (arm == "fixed")
    assert (head.rate_proj.weight.grad is None) == (arm in ("global", "fixed"))
    frame = external_frame(records, PLAN, tmp_path, set(), None)
    results = evaluate(model, dataset, frame, PLAN, "cpu", tmp_path, arm)
    assert np.allclose(results.predicted_nt, out.length.length_nt.detach().numpy())
    if arm in ("global", "fixed"):
        assert np.allclose(results.rate_correction_nt, 0, atol=1e-5)


def test_holdout():
    """Both streams must use only original training IDs at or below the ceiling."""
    records = []
    members = {}
    for split in ("train", "validation", "test"):
        for nt in LENGTHS:
            for i in range(6):
                uid = f"{split}_{nt}_{i}"
                records.append(
                    SimpleNamespace(read_id=uid, split=split, nominal_length_nt=nt)
                )
                members[uid] = Member(uid, nt, "tier_2", "stable", "file", False)
    study = SimpleNamespace(
        records=records,
        sequences=records[::-1],
        members=members,
        seed=50,
        batch=2,
        draws={"length": 41, "sequence": 21},
        weight=0.5,
    )
    full = schedule_for(study, 150, [21, 3])
    short = schedule_for(study, 100, [21, 3])
    assert full == schedule_for(study, 150, [21, 3])
    for (old, _), (new, b) in zip(full, short, strict=True):
        for key in ("length_train", "sequence_train"):
            assert len(old[key]) == len(new[key])
            assert all(
                r.split == "train" and r.nominal_length_nt <= 100 for r in new[key]
            )
            assert 150 not in b[key.split("_")[0]]["counts"]
    assert 150 in full[0][1]["sequence"]["counts"]
    df = pd.DataFrame(
        index=[r.read_id for r in records if r.split == "validation"],
        columns=[
            NT,
            "pod5_file_id",
            "label_source",
            "label_status",
            "quality_tier",
            "speed_reliability",
            "s_local",
            "valid_frames",
            "chunk_start_sample",
            "chunk_end_sample",
        ],
    )
    val, frame = validation(study, df, 2)
    assert len(frame) == 14 and len(val["sequence_validation"]) == 7
    assert all(any(r.nominal_length_nt == 150 for r in v) for v in val.values())


def test_failure_and_slope():
    """Treat failures as misses, retain zero and recover a synthetic known break."""
    y = pd.DataFrame(
        dict(
            target_nt=[0, 150],
            predicted_nt=[0, 150],
            shared_status=["zero_nt", "failure"],
            label_status=["zero_nt", "poly_present"],
            gate_sum=[1, 150],
            rate_correction_nt=[0, 0],
            alpha=[1, 1],
        )
    )
    s = summarize(y, "fixed", y).iloc[0]
    assert (
        s.within_10_pct == 50 and s.failures == s.zero_calls == 1 and s.mean_abs_nt == 0
    )
    x = np.arange(130, 501)
    frame = pd.DataFrame({NT: 150, "valid_frames": x, "gate_sum": np.minimum(x, 350)})
    fit = hinges(frame, "test")
    assert set(fit.loc[fit[NT] == 150, "fitted_knot"]) == {350}
    assert fit.loc[fit[NT] == 100, "fitted_knot"].isna().all()


def test_pending_p4():
    """A pending external evaluation must be explicit and never fabricate examples."""
    args = SimpleNamespace(
        stage="all",
        external_manifest=None,
        external_pod5_root=None,
        verified_labels=None,
        smoke_steps=0,
    )
    assert choose(args) == STAGES[:4]
    assert arms(choose(args)) == ["original", "fixed", "global", "holdout100"]
    args.stage = "p4"
    with pytest.raises(ValueError, match="requires"):
        choose(args)
    args.external_manifest = "example.tsv"
    args.external_pod5_root = "example"
    assert choose(args) == ("p4",)


def test_partial_checkpoint_metadata(tmp_path, monkeypatch):
    """Exercise one fixed-arm driver with stub updates, no native CRF or real GPU."""
    from contrasts import train_arm

    from holypoly.models import model as base
    from holypoly.training import joint_engine
    from holypoly.training.sequence_data import SequenceRecord

    def loader(*args, **kwargs):
        """Give the tiny synthetic encoder a trainable last layer."""
        caller = tiny_v5_basecaller()
        caller.encoder.transformer_encoder = torch.nn.Sequential(torch.nn.Linear(8, 8))
        return caller

    def staged(model, lengths, sequences, criterion, optimizer, **kwargs):
        """Test batch pairing, step accounting and saving without GPU training."""
        batches = list(lengths)
        heads = list(sequences)
        count = 2 if kwargs["global_step"] < 10 else 1
        assert len(batches) == len(heads) == count
        assert batches[0].read_ids == ("train0", "train1")
        assert heads[0][0].record.read_id == "train0"
        assert kwargs["lambda_basecall"] == 0.1 and criterion.weights.lambda_status == 1
        assert optimizer.param_groups[0]["lr"] == (
            0.001 if kwargs["global_step"] < 10 else 0.0003
        )
        step = kwargs["global_step"] + count
        with torch.no_grad():
            next(model.basecaller.encoder.transformer_encoder.parameters()).add_(0.1)
        optimizer.state[model.length_head.gate_proj.weight]["step"] = torch.tensor(step)
        return SimpleNamespace(
            global_step=step, examples=2 * count, losses={"total_loss": 1}
        ), dict(sequence_examples=count)

    monkeypatch.setattr(base, "load_bonito_v5_model", loader)
    monkeypatch.setattr(joint_engine, "train_joint_epoch", staged)
    monkeypatch.setattr(
        joint_engine,
        "validate_sequences",
        lambda model, refs, device: dict(
            sequence_examples=len(list(refs)), reference_edit_rate=0.1
        ),
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "synthetic")
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: [])
    valid = toy_records(tmp_path)
    train = [
        replace(
            r,
            read_id=f"train{i}",
            split=ManifestSplit.TRAIN,
            nominal_length_nt=80,
            true_length_nt=80,
        )
        for i, r in enumerate(valid)
    ]

    def sequence(r):
        """Create a synthetic sequence batch descriptor."""
        return SequenceRecord(
            r.read_id,
            r.pod5_path,
            r.split,
            r.raw_signal_length,
            0,
            60,
            "ACTG",
            "length",
            "ref",
        )

    values = {r.read_id: torch.zeros(r.raw_signal_length) for r in train + valid}
    study = SimpleNamespace(
        seed=8,
        source=SimpleNamespace(model=tmp_path),
        initialize=lambda model: "initial",
        draws={"sequence": 2},
    )
    cfg = dict(
        v5b=dict(inputs={}, variable_weight=0.5),
        status_train_counts={},
        random_seed=8,
        weight_decay=0,
        gradient_clip_norm=2.0,
        head_learning_rate=0.001,
        encoder_learning_rate=1e-5,
        lambda_basecall=0.1,
        length_batch_size=2,
    )
    config = tmp_path / "config.toml"
    config.write_text("synthetic=true\n")
    plan = dict(
        PLAN,
        loss=dict(lambda_location=0, length_loss="huber"),
        schedule=dict(head_learning_rate=0.0003),
        files=dict(model_config=str(config)),
        hashes=dict(bonito_weights="synthetic"),
    )
    frame = external_frame(valid, PLAN, tmp_path, set(), None)
    folder = tmp_path / "fixed"
    rows = dict(length_train=train, sequence_train=[sequence(train[0])])
    held = dict(length_validation=valid, sequence_validation=[sequence(valid[0])])
    scores, rate = train_arm(
        folder,
        "fixed",
        study,
        "initial",
        [({key: rs * 2 for key, rs in rows.items()}, {})] * 5 + [(rows, {})],
        held,
        lambda path, uid: values[uid],
        frame,
        dict(git="toy", bonito="b"),
        dict(joint_config=cfg),
        plan,
        torch.device("cpu"),
        tmp_path,
        tmp_path / "raw",
    )
    saved = torch.load(folder / "final.pt", map_location="cpu", weights_only=False)
    assert len(scores) == 2 and rate == 0.1
    assert saved["epoch"] == 5 and saved["global_step"] == 11
    assert saved["joint_config"]["length_limits"]["partial_steps"] == 1
    assert saved["joint_config"]["head_learning_rate"] == 0.0003
    assert not saved["joint_config"]["length_limits"]["alpha_trainable"]
    assert (folder / "complete.json").exists()

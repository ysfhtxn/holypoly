"""Isolated synthetic CPU checks for the small Gate/Rate investigation."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from cohort import FILE, NT, sha
from contrasts import LENGTHS
from frames import serializable
from leaveout import pick, short_runs
from paired import (
    MODELS,
    TARGETS,
    archive_comparison,
    cached_chunks,
    contributions,
    mix,
    paired_batch,
    replay,
    select,
)

from holypoly.models.model import HolypolyModel
from holypoly.training.v5b_sampling import Member, fingerprint
from tests.isolated.helpers import tiny_v5_basecaller


def test_whole_batches():
    """Keep the global 16-read alignment and skip transition and partial batches."""
    df = pd.DataFrame({NT: np.repeat(TARGETS, 129)})
    panel = select(df, 16, 2, 4)
    assert panel.equals(select(df, 16, 2, 4))
    assert panel.groupby(NT).size().tolist() == [32, 32, 32, 96]
    for start in range(0, len(panel), 16):
        block = panel.iloc[start : start + 16]
        assert block[NT].nunique() == 1 and block.index[0] % 16 == 0
        assert np.array_equal(np.diff(block.index), np.ones(15))
    with pytest.raises(ValueError, match="too few"):
        select(df, 16, 3, 4)


def test_decomposition():
    """A pure interaction splits equally. Alpha and local Rate are independent."""
    gates = np.array([[0.5, 0.5], [1.0, 1.0]])
    rates = np.array([[1.0, 1.0], [2.0, 2.0]])
    values = pd.DataFrame([mix(gates, rates, [1, 2], 1)])
    assert values.nt_000[0] == 1 and values.nt_111[0] == 4
    effects = contributions(values, "nt", ["gate", "local", "scale"])
    assert np.allclose(effects.loc[0, ["gate", "local", "scale"]], [1.5, 0, 1.5])
    rates[1] = [4.0, 2.0]
    assert mix(gates, rates, [1, 2], 1)["nt_010"] == 1.5


def signal_cache(tmp_path):
    """Build a tiny uncompressed NPZ, reversing the requested row order."""
    folder = tmp_path / "cache"
    folder.mkdir()
    path = folder / "selected_00.npz"
    np.savez(
        path,
        read_ids=np.array(["b", "unused", "a"]),
        offsets=np.array([0, 100, 105, 215]),
        signal=np.arange(215, dtype=np.float32) / 100,
    )
    entry = dict(count=3, path="toy.pod5", name=path.name, sha256=sha(path))
    panel = pd.DataFrame(
        {
            NT: [100, 150],
            FILE: ["toy.pod5"] * 2,
            "chunk_start_sample": [4, 1],
            "chunk_end_sample": [110, 100],
            "s_local": [12.0, 13.0],
            "valid_frames": [18, 17],
        },
        index=pd.Index(["a", "b"], name="read_id"),
    )
    return [entry], panel


def test_cache(tmp_path):
    """Check the source-order mapping, raw slice, padding and cache integrity."""
    entries, panel = signal_cache(tmp_path)
    data = cached_chunks(tmp_path, entries, panel, 120)
    assert np.allclose(data[0, :106], np.arange(109, 215) / 100)
    assert np.allclose(data[1, :99], np.arange(1, 100) / 100)
    assert not data[0, 106:].any() and not data[1, 99:].any()
    with pytest.raises(ValueError, match="invalid chunk"):
        cached_chunks(tmp_path, entries, panel, 100)
    entries[0]["sha256"] = "corrupt"
    with pytest.raises(ValueError, match="changed signal"):
        cached_chunks(tmp_path, entries, panel, 120)


@torch.no_grad()
def test_frozen_pair(tmp_path, monkeypatch):
    """Round-trip two synthetic states and compare all unmixed outputs to forwards."""
    import bonito.util

    entries, panel = signal_cache(tmp_path)
    x = cached_chunks(tmp_path, entries, panel, 120)
    pad = torch.arange(120)[None, :] >= torch.tensor([106, 99])[:, None]
    refs, models = {}, []
    receipt = dict(sha256={})
    plan = dict(
        batch=2,
        settings=dict(chunk_size_samples=120),
        order="toy",
        global_step=7,
        training_seed=13,
        standardisation={},
        gate_cut=0.5,
    )
    for i, tag in enumerate(MODELS):
        torch.manual_seed(30 + i)
        model = HolypolyModel(
            tiny_v5_basecaller(),
            head_type="tcn",
            length_head_type="gated_rate_integral",
            length_head_mode="sum",
        ).eval()
        models.append(model)
        y = model.forward_poly(
            torch.from_numpy(x).unsqueeze(1), pad, s_local=torch.tensor([12.0, 13.0])
        ).length
        refs[tag] = panel.assign(
            predicted_nt=y.length_nt.numpy(),
            alpha=float(y.alpha),
            gate_sum=(y.frame_poly_prob * y.valid_mask).sum(1).numpy(),
            rate_correction_nt=0.0,
        )
        plan["model_config"] = serializable(model.head_config)
        key = f"training/{tag}/final.pt"
        path = tmp_path / key
        path.parent.mkdir(parents=True)
        torch.save(
            dict(
                model_state_dict=model.state_dict(),
                head_config=model.head_config,
                model_config=dict(standardisation={}),
                random_seed=13,
                global_step=7,
                joint_config=dict(
                    length_limits=dict(
                        variant=tag, validation=dict(length_validation="toy")
                    )
                ),
            ),
            path,
        )
        receipt["sha256"][key] = sha(path)

    monkeypatch.setattr(
        bonito.util, "load_symbol", lambda cfg, key: lambda opts: tiny_v5_basecaller()
    )
    replay(tmp_path, receipt, plan, panel, refs, entries, tmp_path, torch.device("cpu"))
    frames = pd.read_csv(tmp_path / "p0_frames.tsv", sep="\t")
    assert (
        len(frames) == 35
        and (frames.groupby("read_id").end_sample.max() == panel.chunk_end_sample).all()
    )
    assert not (frames.closed & frames.opened).any()
    for tag, prefix in (("p1", "gate"), ("p3", "nt")):
        df = pd.read_csv(tmp_path / f"{tag}_reads.tsv", sep="\t").set_index("read_id")
        for i, key in enumerate(MODELS):
            actual = df[prefix + "_" + str(i) * 3]
            expected = (
                refs[key].predicted_nt
                if tag == "p3"
                else refs[key].gate_sum / panel.valid_frames
            )
            assert np.allclose(actual, expected)
        assert np.allclose(
            df.filter(like="_delta").sum(axis=1),
            df[prefix + "_111"] - df[prefix + "_000"],
        )
    archived = archive_comparison(refs)
    assert archived[archived.held_out][NT].tolist() == [150]
    refs["original"]["gate_sum"] += 1
    with pytest.raises(ValueError, match="Gate sum"):
        paired_batch(models, panel, x, refs, plan["model_config"], torch.device("cpu"))


def synthetic_study():
    """Construct a disjoint training and validation split in each length group."""
    members = {}
    rows = []
    for nt in LENGTHS:
        for i in range(32):
            uid = f"event-{nt}-{i}"
            members[uid] = Member(uid, nt, "tier_2", "stable", "file", False)
            rows.append(
                SimpleNamespace(
                    read_id=uid,
                    split="train" if i else "validation",
                    nominal_length_nt=nt,
                )
            )
    return SimpleNamespace(
        records=rows,
        sequences=rows[::-1],
        members=members,
        batch=16,
        seed=13,
        weight=0.5,
    )


@pytest.mark.parametrize("exclude", [None, *TARGETS])
def test_both_streams(exclude):
    """All arms have the same budget and filter both length and sequence training."""
    study = synthetic_study()
    train, audit = pick(study, exclude, 32)
    assert pick(study, exclude, 32)[1] == audit
    for key, width in (("length", 16), ("sequence", 1)):
        records = train[key + "_train"]
        assert len(records) == width * 32 and all(r.split == "train" for r in records)
        assert {r.nominal_length_nt for r in records} == set(LENGTHS) - {exclude}


def test_early_summary(tmp_path, monkeypatch):
    """Stub input access and optimization to verify the short run's paired scores."""
    import leaveout
    import portable
    import study

    experiment = synthetic_study()
    experiment.verify_weights = lambda: None
    valid = [r for r in experiment.records if r.split == "validation"]
    for row in valid:
        row.true_length_nt = row.nominal_length_nt
        row.label_source = "fixture"
        row.label_status = "poly_present" if row.nominal_length_nt else "zero_nt"
        row.s_local = 10.0
        row.pod5_file_id = "file"
        row.manifest_version = "toy"
        row.input_length_samples = 120
        row.chunk_start_sample = 0
        row.chunk_end_sample = 120
    panel = pd.DataFrame([vars(r) for r in valid]).set_index("read_id")
    panel = panel[panel[NT].isin(TARGETS)]
    plan = dict(
        order=fingerprint([r.read_id for r in valid]),
        manifest_schema="toy",
        settings=dict(chunk_size_samples=120),
        standardisation={},
    )
    monkeypatch.setattr(portable, "replay_inputs", lambda *args: experiment)
    monkeypatch.setattr(study, "collect", lambda *args: [])
    monkeypatch.setattr(study, "load_cache", lambda *args: None)

    def score(
        study, initial, train, reader, valid, frame, parent, plan, device, folder, tag
    ):
        """Return exact synthetic predictions for all four validation strata."""
        assert [r.read_id for r in valid] == list(frame.index)
        assert len(train["length_train"]) == 16 * 32
        return frame.assign(
            predicted_nt=frame[NT],
            target_nt=frame[NT],
            gate_sum=10.0,
            rate_correction_nt=1.0,
            alpha=0.8,
            shared_status="poly_present",
        )

    monkeypatch.setattr(leaveout, "fit", score)
    short_runs(tmp_path, (tmp_path, {}, "toy", {}), plan, tmp_path, panel, 32, "cpu")
    result = pd.read_csv(tmp_path / "p2_early.tsv", sep="\t")
    assert len(result) == 20 and result.within_10_pct.eq(100).all()
    assert result.loc[result.held_out, "group"].tolist() == list(TARGETS)

"""CPU-only stage VI fixtures, independent of external data and checkpoints."""

import sys
from types import SimpleNamespace

import long_replay as replay
import matched_features as features
import numpy as np
import pandas as pd
import pytest
import saturation_study as cli
import torch
from insertions import observe
from test_gate_window import tiny
from test_transition import example
from transition_layers import splice
from transition_replay import readout, resize


def test_arguments(monkeypatch):
    """All entry points default to dry-run and reject unsafe names."""
    cmd = ["saturation_study.py", "all", "--source", "previous", "--name", "new"]
    for stage in (*cli.PRIORITIES, "all", "pairs", "long"):
        monkeypatch.setattr(sys, "argv", [cmd[0], stage, *cmd[2:]])
        assert not cli.options().run
    for bad in (
        ["--source", ".."],
        ["--name", "/invalid"],
        ["--run", "--dry-run"],
        ["--ru"],
    ):
        monkeypatch.setattr(sys, "argv", cmd + bad)
        with pytest.raises(SystemExit):
            cli.options()


def test_regions():
    """Retained subregions match stage V, padding is aligned by the end."""
    before = torch.arange(9).view(1, 9, 1)
    after = before + 10
    cuts = np.array([4])
    sizes = np.array([9])

    def apply(region):
        """Use a partial final token and a two-token insertion."""
        return replay.region_patch(before, after, cuts, sizes, 4, region)

    assert torch.equal(apply("retained"), splice(before, after, cuts, sizes, 4, 2))
    assert apply("prefix").flatten().tolist() == [0, 1, 12, 13, 14, 15, 16, 17, 18]
    assert apply("suffix").flatten().tolist() == [10, 11, 12, 13, 2, 3, 4, 17, 18]
    assert apply("padding").flatten().tolist() == [10, 11, 12, 13, 14, 15, 16, 5, 6]
    assert apply("insert_zero").flatten().tolist() == [10, 11, 0, 0, 14, 15, 16, 17, 18]
    with pytest.raises(ValueError, match="grid"):
        replay.region_patch(before, after, cuts + 1, sizes, 4, "retained")


def test_parameters_and_alignment():
    """Exercise deleted and inserted tails and reject a changed common sample."""
    panel, spec, x, _ = example()
    rows = panel.join(spec)
    low = resize(rows, x, 400)
    high = resize(rows, x, 500)
    assert replay.aligned(low, high)[1] == 100
    high[0][0, 0] += 1
    with pytest.raises(ValueError, match="retained"):
        replay.aligned(low, high)


def test_leave_pair_out():
    """A very large opposite outlier must not help score itself."""
    x = np.array([[0, 0], [10, 0], [0, 0], [-1, 0], [0, 0], [0, 0]])
    assert np.allclose(features.contrast(x), [-1, -1, 0])
    assert np.allclose(features.contrast(np.tile(x[:2], (3, 1))), 1)
    with pytest.raises(ValueError, match="paired"):
        features.contrast(x[:2])


def test_paired_controls():
    """Match only the archived pairs and preserve the same smoke prefix."""
    pair = pd.DataFrame(dict(left_id=list("abc"), right_id=list("def")))
    df = pd.concat([pair.assign(model=m) for m in ("c2", "c5")])
    full = pd.DataFrame(
        dict(
            nominal_length_nt=[0, 0, 0, 40, 40, 60],
            s_local=[10, 10, 10, 11, 12, 10],
            sample_rate_hz=5000,
            samples=[10, 12, 11, 10, 12, 11],
        ),
        index=list("abcdef"),
    )
    selected = cli.select_pairs(full, df, 13, 2)
    assert set(selected.left_id) == {"a", "c"}
    assert cli.select_pairs(full, df, 13, 1).equals(selected.head(1))
    with pytest.raises(ValueError, match="reused"):
        cli.select_pairs(full, pd.concat([df, df]), 13, 2)
    full.loc["a", "samples"] += 1
    with pytest.raises(ValueError, match="exact"):
        cli.select_pairs(full, df, 13, 2)


def test_failure_separate():
    """Neither a failure nor a large raw regression is a zero status."""
    data = {"gate_logit": np.zeros((4, 1)), "gate_probability": np.ones((4, 1))}
    for branch in ("length", "location", "shared"):
        data[branch + "_status_logits"] = np.zeros((4, 3))
    calls = np.array(["failure", "failure", "zero_nt", "poly_present"])
    raw = np.array([0, 0, 42, 42])
    df = next(features.direct(pd.DataFrame(dict(pair=[0, 1])), data, raw, calls))
    assert df.zero_failure.tolist() == [True, False]
    assert df.both_status_agree.tolist() == [False, True]
    assert df.zero_status_gt10.tolist() == [False, True]
    assert df.pair_score.eq(0.5).all()


@torch.no_grad()
def test_six_replays(monkeypatch, tmp_path):
    """End-to-end synthetic publication with one attention and 17 identity blocks."""
    panel, spec, x, _ = example()
    x = np.pad(x, ((0, 0), (0, 3000)))
    model = tiny(11)
    enc = model.basecaller.encoder
    enc.transformer_encoder = torch.nn.Sequential(
        enc.transformer_encoder[0], *(torch.nn.Identity() for _ in range(17))
    ).eval()
    speed = torch.full((len(panel),), 12.0)
    anchors = []
    for target in replay.TARGETS:
        y, n, _ = resize(panel.join(spec), x, target)
        obs = observe(model, y, n, speed)
        anchors.append(
            readout(panel, obs, n, "c2", target, model.length_head_scalars()["alpha"])
        )
    ref = pd.concat(anchors).set_index(["model", "target", "read_id"]).sort_index()
    ids = pd.Index(["z1", "n1", "z2", "n2"], name="read_id")
    controls = panel.iloc[[0, 0, 1, 1]].set_axis(ids).copy()
    controls["nominal_length_nt"] = [0, 40, 0, 60]
    controls["samples"] = controls.original_samples
    raw = x[[0, 0, 1, 1]].copy()
    raw[::2, :100] *= -1
    native = observe(
        model, raw, controls.samples.to_numpy(), torch.full((len(ids),), 12.0)
    )
    controls["c2_predicted_nt"] = native.values
    controls["c2_status"] = native.calls
    controls["c2_gate_frames"] = [g.sum() for g, _ in native.frames]
    pair = pd.DataFrame(dict(left_id=ids[::2], right_id=ids[1::2], pair=[0, 1]))
    job = SimpleNamespace(
        out=tmp_path,
        plan=dict(batch=4, settings=dict(chunk_size_samples=x.shape[1])),
        panel=panel,
        design=spec,
        selected=pd.concat([panel, controls]),
        pair_ids=ids,
        full=controls,
        pairs=pair,
        stages=cli.PRIORITIES,
        src=tmp_path,
        entries=[],
        ref=ref,
        arms=(("c2", "tuned"),),
    )
    monkeypatch.setattr(replay, "restore", lambda *args: model)
    monkeypatch.setattr(replay, "cached_chunks", lambda *args: np.vstack([x, raw]))
    replay.replay(job, "cpu")
    p0, p1, p2, p3, p4, p5 = [
        pd.read_csv(tmp_path / f"p{i}_summary.tsv", sep="\t") for i in range(6)
    ]
    assert np.allclose(
        p0.delta_nt,
        p0.inserted_nt + p0.prefix_delta_nt + p0.suffix_delta_nt,
        atol=0.001,
    )
    assert set(p1.layer) == set(range(1, 19))
    assert set(p2.layer) == {1, 9, 18} and len(p2) == 15
    assert np.allclose(
        p2.restored_nt + p2.inserted_change_nt, p2.length_change_nt, atol=0.001
    )
    assert len(p3) == len(replay.TARGETS) * len(replay.EXTRA)
    assert p3.step_response.isna().sum() == len(replay.EXTRA)
    assert {"transformer_18", "length_block_4", "gate_logit_phase"} <= set(p4.feature)
    assert len(p5) == 6 and p5.n.eq(2).all()
    assert np.array_equal(
        native.values,
        observe(
            model, raw, controls.samples.to_numpy(), torch.full((len(ids),), 12.0)
        ).values,
    )
    controls.loc["z1", "c2_predicted_nt"] += 10
    with pytest.raises(ValueError, match="control drift"):
        features.paired_replay(model, "c2", job, raw, "cpu", {"p5": []})

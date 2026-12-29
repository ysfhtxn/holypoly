"""Synthetic CPU fixtures for the independent V5-F validation diagnostics."""

import sys

import e_audit
import e_replay
import experiment_f as cli
import f_audit
import f_replay
import numpy as np
import pandas as pd
import pytest
import test_mechanism_e as previous
import torch
from cohort import NT, read_json, sha
from insertions import BLOCK, edit
from repeat_probe import repeat_plan

from tests.isolated.helpers import tiny_v5_basecaller


def test_options(monkeypatch):
    """Accept single stages and reject unsafe names or incompatible modes."""
    argv = ["run", "all", "--name", "new", "--source", "old"]
    for stage in ("all", *cli.PRIORITIES):
        monkeypatch.setattr(sys, "argv", ["run", stage, *argv[2:]])
        args, stages = cli.options()
        assert not args.run and (stage == "all" or stages == (stage,))
    for more in (["--name", "../new"], ["--source", ".."], ["--run", "--dry-run"]):
        monkeypatch.setattr(sys, "argv", argv + more)
        with pytest.raises(SystemExit):
            cli.options()


def tiny():
    """Make both an upsampling pair and a hookable Transformer placeholder."""
    model = tiny_v5_basecaller()
    model.encoder.transformer_encoder = torch.nn.Sequential(torch.nn.Identity())
    return model


def tiny_job(tmp_path, monkeypatch):
    """Run the small parent replay to obtain independent native and center controls."""
    monkeypatch.setattr(previous, "tiny_v5_basecaller", tiny)
    job = previous.fixture(tmp_path, monkeypatch)
    job.panel.loc["y", "matching_spans"] = "[[0,1200]]"
    job.spec = repeat_plan(job.panel, job.plan)
    job.cuts = cli.cuts_for(job.panel, job.plan)
    prior = e_replay.replay(job, torch.device("cpu"))
    job.center = prior["p2_reads"].set_index(["model", "copies", "read_id"])
    job.cross = prior["p3_reads"].set_index("read_id")
    job.source = tmp_path
    job.meta = dict(seed=1, source_sha256="prior", focus_n=1)
    job.plan["train_median"] = 12.0
    job.scores = e_audit.curves(job)["p1_reads"]
    low = job.scores[job.scores.model.eq("d4")].copy()
    low[NT] = 100
    low.read_id += "low"
    job.scores = pd.concat([job.scores, low], ignore_index=True)
    audit = e_audit.timing_audit(job)
    cases = audit["p5_consensus"].set_index("read_id")
    # This fixture exercises output handling rather than the fixed real counts.
    job.cases = cases.assign(group=["limited_all", "other_150"])
    job.times = audit["p5_reads"]
    return job


def test_insert_coordinates(tmp_path, monkeypatch):
    """Copy the same donor at three distinct cuts and preserve every original sample."""
    job = previous.fixture(tmp_path, monkeypatch)
    rows = job.panel.iloc[:1]
    spec = cli.cuts_for(rows, job.plan)
    raw = np.arange(3600, dtype=np.float32)[None, :]
    end = spec.center.iloc[0]
    donor = raw[0, end - BLOCK : end]
    observed = []
    for mode in ("early", "center", "late"):
        y, n, c = edit(raw, spec, 8, mode)
        k = c[0]
        observed.append(k)
        assert k % 12 == 0 and np.array_equal(
            y[0, k : k + 8 * BLOCK], np.tile(donor, 8)
        )
        assert np.array_equal(
            np.r_[y[0, :k], y[0, k + 8 * BLOCK : n[0]]], raw[0, :1199]
        )
    assert observed[0] < observed[1] < observed[2]
    with pytest.raises(ValueError, match="matched inserts"):
        cli.cuts_for(job.panel, job.plan)


def test_matched():
    """Pairing requires equal frames, bounded speed, unique IDs and no failures."""
    data = pd.DataFrame(
        dict(
            model="d4",
            nominal_length_nt=[100, 100, 150, 150, 150, 150],
            read_id=list("abcdef"),
            failure=[False] * 5 + [True],
            s_used=[12.0, 12.0, 12.1, 12.0, 13.0, 12.0],
            valid_frames=[20, 20, 20, 21, 20, 20],
            predicted_nt=20.0,
            open_nt=24.0,
            gate_fraction=0.8,
        )
    )
    pairs = f_audit.matched(data)
    assert len(pairs) == 1 and pairs.read_id_high.iloc[0] == "c"
    data["predicted_nt"] = np.arange(len(data))
    assert f_audit.matched(data).read_id_low.equals(pairs.read_id_low)


def test_cohorts():
    """Do not turn missing timing evidence into a difficult case."""
    frame = pd.DataFrame(
        dict(
            model="d4",
            nominal_length_nt=150,
            focus=[True, True, False],
            varies_with_speed=[True, False, True],
            all_usable_limited=[False, True, False],
            usable_methods=6,
            hits=[1, 0, 1],
        )
    )
    assert f_audit.cohorts(frame).group.tolist() == [
        "timing_sensitive",
        "limited_all",
        "other_150",
    ]
    frame.loc[1, "usable_methods"] = 5
    with pytest.raises(ValueError, match="timing strata"):
        f_audit.cohorts(frame)


def test_all(tmp_path, monkeypatch):
    """Exercise every priority using only a synthetic TCN model on CPU."""
    job = tiny_job(tmp_path, monkeypatch)
    args = type(
        "Options", (), dict(smoke=True, config=tmp_path / "cache" / "cache.npz")
    )()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(cli, "setup", lambda *args: torch.device("cpu"))
    cli.execute(job, args)
    done = read_json(job.out / "complete.json")
    for key, digest in done["sha256"].items():
        assert sha(job.out / key) == digest

    def read(name):
        """Read a toy output."""
        return pd.read_csv(job.out / (name + ".tsv"), sep="\t")

    assert len(read("p0_reads")) == 12
    trace = read("p1_reads")
    assert set(trace.layer) == {"conv", "transformer_01", "upsample"}
    assert (
        trace.loc[trace.region.isin(["first24", "last24"]), "relative_l2"].max() < 1e-6
    )
    swaps = read("p2_response")
    assert len(swaps) == 28
    assert swaps[swaps.swap.eq("native")].change_in_response_nt.abs().max() < 0.01
    phase = read("p3_reads")
    assert len(phase) == 24 and set(phase.arm) == {
        "mean",
        "swap",
        "zero_prefix_6",
        "zero_prefix_12",
    }
    assert len(read("p4_reads")) == 2 and len(read("p5_pairs")) == 2
    with pytest.raises(FileExistsError):
        cli.execute(job, args)


def test_drift(tmp_path, monkeypatch):
    """Reject an inconsistent center treatment even if the native model matches."""
    job = tiny_job(tmp_path, monkeypatch)
    job.stages = ("p1",)
    job.models = ("d4",)
    job.center["predicted_nt"] += 1
    with pytest.raises(ValueError, match="center edit drift"):
        f_replay.replay(job, torch.device("cpu"))

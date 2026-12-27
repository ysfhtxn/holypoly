"""CPU regression suite for the duration probes. All signals and IDs are synthetic."""

import sys
from types import SimpleNamespace

import duration_replay as replay
import duration_study as cli
import duration_tables as audit
import numpy as np
import pandas as pd
import pytest
import torch
from cohort import LABEL
from insertions import observe
from test_gate_window import tiny
from test_specificity import example


def test_cli(monkeypatch):
    """Protect source paths and default to preflight only."""
    cmd = ["duration_study.py", "all", "--source", "specificity-test", "--name", "new"]
    monkeypatch.setattr(sys, "argv", cmd)
    assert not cli.options().run
    for extra in (
        ["--source", "../foo"],
        ["--name", "/path"],
        ["--dry-run", "--run"],
        ["--ru"],
    ):
        monkeypatch.setattr(sys, "argv", cmd + extra)
        with pytest.raises(SystemExit):
            cli.options()


def fixture_tables():
    """Build a partial tail, legitimate zeros and a status failure."""
    df = pd.DataFrame(
        dict(
            nominal_length_nt=[0, 150, 150, 150, 150, 150],
            label_source=LABEL,
            quality_tier="tier_3",
            chunk_start_sample=5,
            chunk_end_sample=3604,
            valid_frames=600,
            s_local=6.0,
            s_train_median=12.0,
            candidate_equivalent_nt=3599 / 6,
            has_platform=[0, 1, 1, 1, 1, 1],
            platform_coverage=0.9,
            speed_reliability="stable",
            internal_interruption=[0, 1, 0, 0, 0, 0],
            multiple_platforms=0,
            cross_head_platform=0,
            move_anomaly=0,
            uncertain_boundary=1,
            right_edge_unknown=np.nan,
            c5_train_speed_nt=150.0,
        ),
        index=pd.Index(list("abcdef"), name="read_id"),
    )
    parts = []
    for name, alpha in (("c2", 1.0), ("c5", 2.0)):
        df[name + "_status"] = [
            "zero_nt",
            "poly_present",
            "poly_present",
            "poly_present",
            "poly_present",
            "failure",
        ]
        df[name + "_nt"] = [33.0, 415.0, 337.0, 155.0, 141.0, 88.0]
        df[name + "_gate_frames"] = df[name + "_nt"] / alpha
        df[name + "_failure"] = df[name + "_status"].eq("failure")
        df[name + "_zero"] = df[name + "_status"].eq("zero_nt")
        parts.append(
            pd.DataFrame(
                dict(
                    read_id=df.index,
                    model=name,
                    alpha=alpha,
                    predicted_nt=df[name + "_nt"].to_numpy(),
                    shared_status=df[name + "_status"].to_numpy(),
                )
            )
        )
    return (
        df,
        pd.concat(parts),
        dict(poly_stride=6, use_exit_bias=False, s_local_clamp=[4.0, 60.0]),
    )


def test_audits(tmp_path):
    """Check distinct zero, status failure, missing QC, and one-to-one pairing."""
    full, ref, head = fixture_tables()
    scores = audit.scores(full, ref, head)
    job = SimpleNamespace(stages=cli.CPU, full=full, scores=scores, out=tmp_path)
    audit.audits(job)
    values = pd.read_csv(tmp_path / "p0_reads.tsv", sep="\t")
    assert values.loc[values.failure, "nominal_gain_nt"].isna().all()
    assert values.template_nt.eq(600).all()
    assert np.allclose(values.fixed_speed_nt, 3599 / 12)
    pairs = pd.read_csv(tmp_path / "p3_pairs.tsv", sep="\t")
    assert pairs.control_id.tolist() == ["d", "e"]
    report = pd.read_csv(tmp_path / "p3_summary.tsv", sep="\t").set_index("metric")
    assert report.at["right_edge_unknown", "n_paired"] == 0
    assert report.at["internal_interruption", "paired_delta"] == 0.5
    status = pd.read_csv(tmp_path / "p5_by_platform.tsv", sep="\t")
    assert status.n.sum() == 12
    assert status[status.status.eq("zero_nt")].status_zero_gt10.eq(1).all()
    ref.loc[ref.model.eq("c5"), "alpha"] = 1
    with pytest.raises(ValueError, match="integral"):
        audit.scores(full, ref, head)


def test_matching():
    """Do not reuse a control or match across speed quality or length."""
    full, _, _ = fixture_tables()
    full.loc["d", "speed_reliability"] = "variable"
    pairs = audit.matched(full)
    assert pairs.matched.tolist() == [True, False]
    assert pairs.control_id.iloc[0] == "e"
    full.loc["e", "nominal_length_nt"] = 100
    assert not audit.matched(full).matched.any()


def test_windows():
    """Keep the adjacent donor intact and deterministic, with no padding edits."""
    rows, _, x, head = example()
    pos = replay.design(rows, 4800)
    a = replay.donors(x, head, pos.target, 10)
    b = replay.donors(x, head, pos.target, 10)
    assert np.array_equal(a["shuffled"], b["shuffled"])
    assert np.array_equal(np.sort(a["poly"]), np.sort(a["shuffled"]))
    assert not np.array_equal(a["poly"], a["shuffled"])
    for i, row in enumerate(rows.join(pos).itertuples()):
        assert np.array_equal(a["poly"][i], x[i, row.target - replay.SIZE : row.target])
        assert row.windows[0] == 0 and row.windows[-1] % 12 == 0
        assert max(np.diff(row.windows)) <= replay.STEP
        assert 0 <= row.original_samples - row.windows[-1] - replay.SIZE < 12
    with pytest.raises(ValueError, match="margin"):
        replay.design(rows, 1200)


def test_minimum_margin(tmp_path):
    """An apparent early pass cannot hide a later status flip or length jump."""
    df = pd.DataFrame(
        dict(
            model="c2",
            read_id="example",
            nominal_length_nt=150,
            extra_samples=list(replay.EXTRA),
            padding_samples=np.array(replay.EXTRA) + 3,
            batch_abs_delta_nt=0.0,
            batch_status_changed=False,
            abs_gate_change=0.0,
            **dict.fromkeys(replay.COMMON, 0.0),
        )
    )
    df["status_changed"] = False
    df.loc[1, "status_changed"] = True
    df.loc[4, "abs_delta_nt"] = 5.0
    replay.margins(tmp_path, df.sample(frac=1, random_state=0))
    item = pd.read_csv(tmp_path / "p4_minima.tsv", sep="\t").iloc[0]
    assert item.min_padding_1nt == replay.EXTRA[5] + 3
    assert item.min_padding_10nt == replay.EXTRA[2] + 3


@torch.no_grad()
def test_replay(tmp_path, monkeypatch):
    """Run both arms on a tiny native v5, checking all edits and partial frames."""
    rows, plan, x, head = example()
    x = np.pad(x, ((0, 0), (0, 1200)))
    plan["settings"]["chunk_size_samples"] = x.shape[1]
    rows["head_start_sample"] = 0
    rows["chunk_start_sample"] += 600
    rows["chunk_end_sample"] += 600
    rows["matching_spans"] = ["[[630,1589]]", "[[630,1715]]"]
    model = tiny(19)
    base = observe(
        model, x, rows.original_samples.to_numpy(), torch.tensor([12.0, 12.0])
    )
    full = pd.DataFrame(index=rows.index)
    for name in audit.MODELS:
        full[name + "_nt"] = base.values
        full[name + "_status"] = base.calls
        full[name + "_gate_frames"] = [a.sum() for a, _ in base.frames]
    job = SimpleNamespace(
        full=full,
        panel=rows,
        plan=plan,
        design=replay.design(rows, x.shape[1]),
        src=tmp_path,
        entries=[],
        shuffle_seed=5,
        stages=cli.GPU,
        out=tmp_path,
        arms=[(name, "tuned") for name in audit.MODELS],
    )
    monkeypatch.setattr(replay, "inputs", lambda *args: (x, head))
    monkeypatch.setattr(replay, "restore", lambda *args: model)
    replay.replay(job, "cpu")
    assert len(pd.read_csv(tmp_path / "p1_reads.tsv", sep="\t")) == 12
    windows = pd.read_csv(tmp_path / "p2_windows.tsv", sep="\t")
    frames = pd.read_csv(tmp_path / "p2_frames.tsv.gz", sep="\t")
    assert len(windows) == 2 * sum(map(len, job.design.windows))
    assert len(frames) == 2 * (job.design.windows.map(len) * rows.valid_frames).sum()
    assert np.allclose(
        windows.inside_nt + windows.outside_nt, windows.delta_nt, atol=1e-3
    )
    assert frames.groupby("read_id").end_sample.max().equals(rows.chunk_end_sample)
    assert len(pd.read_csv(tmp_path / "p4_reads.tsv", sep="\t")) == 4 * len(
        replay.EXTRA
    )
    assert (
        frames.groupby(["read_id", "model", "edit_start_sample"]).inside.sum() == 48
    ).all()

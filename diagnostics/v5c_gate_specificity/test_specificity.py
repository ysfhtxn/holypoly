"""Synthetic, CPU-only regression tests for stage III. No data mounts required."""

import sys
from types import SimpleNamespace

import background_edits as edits
import numpy as np
import pandas as pd
import pytest
import specificity as cli
import specificity_audit as audit
import torch
from insertions import DOSES, comparison, edit, observe
from test_gate_window import tiny
from test_prefix_study import inputs


def test_options(monkeypatch):
    """Default to dry-run and reject unsafe sources and contradictory flags."""
    cmd = ["specificity.py", "all", "--name", "a", "--source", "b"]
    monkeypatch.setattr(sys, "argv", cmd)
    assert not cli.options().run
    for bad in (["--source", "../bad"], ["--top", "0"], ["--dry-run", "--run"]):
        monkeypatch.setattr(sys, "argv", cmd + bad)
        with pytest.raises(SystemExit):
            cli.options()


def example():
    """Construct one even and one odd read with different partial last frames."""
    plan, panel, spec, x = inputs()
    rows = panel.join(spec).assign(quality_tier="tier_2")
    rows["edit_start"] = [cli.donor_start(row) for row in rows.itertuples()]
    donor = (
        np.random.default_rng(123)
        .normal(size=(len(rows), edits.SIZE))
        .astype("float32")
    )
    return rows, plan, x, donor


def test_preserve_signal():
    """Retain the full native sequence and suffix padding, using the donor once."""
    rows, _, x, head = example()
    n = rows.original_samples.to_numpy()
    for left in edits.LAYOUTS.values():
        edited = edits.flank(x, n, head, left)
        for i, count in enumerate(n):
            assert np.array_equal(edited[i, left : left + count], x[i, :count])
            context = np.r_[
                edited[i, :left], edited[i, left + count : count + edits.SIZE]
            ]
            assert np.array_equal(head[i], context)
            assert not edited[i, count + edits.SIZE :].any()
    for pct in edits.PERCENT:
        for side in ("left", "right"):
            y, cuts, length = edits.substitute(
                x, head, rows.edit_start.to_numpy(), side, pct
            )
            assert (cuts % 12 == 0).all()
            assert length == pct * edits.SIZE // 100
            assert ((x != y).sum(1) == length).all()
    with pytest.raises(ValueError, match="flanking"):
        edits.flank(x, n, head, 1)


@torch.no_grad()
def test_replay(tmp_path, monkeypatch):
    """Validate all background controls and alignment with the native head mask."""
    rows, plan, x, head = example()
    model = tiny(13)
    base = observe(
        model, x, rows.original_samples.to_numpy(), torch.tensor([12.0, 12.0])
    )
    trace = rows.reset_index().assign(
        copies=8,
        step=2048,
        model="c2",
        encoder="tuned",
        native_nt=base.values,
        native_status=base.calls,
        alpha=model.length_head_scalars()["alpha"],
    )
    job = SimpleNamespace(
        plan=plan,
        src=tmp_path,
        entries=[],
        panel=rows,
        trace=trace,
        meta={"steps": 2048},
        arms=(("c2", "tuned"),),
        out=tmp_path,
        stages=cli.GPU,
    )
    monkeypatch.setattr(edits, "inputs", lambda *args: (x, head))
    monkeypatch.setattr(edits, "restore", lambda *args: model)
    edits.replay(job, "cpu")
    pad, flank, replace = [
        pd.read_csv(tmp_path / f"{s}_reads.tsv", sep="\t") for s in cli.GPU
    ]
    assert (len(pad), len(flank), len(replace)) == (10, 6, 20)
    assert pad[pad.condition.eq("masked_head")].abs_delta_nt.eq(0).all()
    assert np.allclose(
        pad[pad.condition.eq("encoder_head")].delta_nt,
        flank[flank.layout.eq("right")].candidate_only_delta_nt,
    )
    assert np.allclose(flank.delta_nt, flank.background_nt + flank.retained_delta_nt)
    assert np.allclose(
        replace.delta_nt, replace.region_change_nt + replace.other_change_nt
    )
    assert replace[replace.replaced_pct.eq(0)].loss_nt.eq(0).all()
    assert (
        replace[replace.replaced_pct.eq(100)]
        .groupby("read_id")
        .loss_nt.nunique()
        .eq(1)
        .all()
    )
    job.trace = trace.assign(native_nt=trace.native_nt + 1)
    with pytest.raises(ValueError, match="drift"):
        edits.replay(job, "cpu")


def test_archive_coverage():
    """Allocate a partial frame by overlap. Missing spans remain unknown."""
    rows = pd.DataFrame(
        dict(
            chunk_start_sample=[120, 120],
            chunk_end_sample=[129, 129],
            nominal_length_nt=[80, 0],
            matching_spans=["[[123,128]]", "[]"],
            nt_per_unit=0.5,
            quality_tier="tier_3",
            label_source="synthetic",
        ),
        index=pd.Index(["one", "zero"], name="read_id"),
    )
    f = pd.DataFrame(
        dict(
            read_id=["one", "one", "zero", "zero"],
            model="c2",
            start_sample=[120, 126] * 2,
            end_sample=[126, 129] * 2,
            gate=[0.0, 1.0, 0.1, 0.1],
            contribution_nt=[0.0, 0.5, 0.05, 0.05],
        )
    )
    good, missing = audit.aligned(rows, f).itertuples()
    assert good.inside_gate == pytest.approx(2 / 5)
    assert good.inside_nt == pytest.approx(1 / 3)
    assert good.outside_gate == pytest.approx(1 / 4)
    assert not missing.supported and np.isnan(missing.outside_gate)


@torch.no_grad()
def test_parity(tmp_path):
    """Recover actual edited odd/even Gate totals without needing mid-step weights."""
    rows, _, x, _ = example()
    model = tiny(12)
    speed = torch.tensor([12.0, 12.0])
    alpha = model.length_head_scalars()["alpha"]
    base = observe(model, x, rows.original_samples.to_numpy(), speed)
    orig = rows.reset_index().assign(
        model="c2",
        predicted_nt=base.values,
        odd_sum=[g[1::2].sum() for g, _ in base.frames],
        even_sum=[g[::2].sum() for g, _ in base.frames],
    )
    tr = []
    expected = []
    for copies in DOSES:
        y, n, cuts = edit(x, rows, copies)
        current = observe(model, y, n, speed)
        expected.extend(g[1::2].sum() for g, _ in current.frames)
        tr.append(
            comparison(rows, base, current, cuts, copies).assign(
                model="c2", encoder="tuned", alpha=alpha
            )
        )
    scores = orig.assign(alpha=alpha, shared_status=base.calls)
    data = audit.phase_inputs(orig, scores, pd.concat(tr, ignore_index=True))
    assert np.allclose(data[data.copies.ne(0)].odd_sum, expected)
    audit.parity(tmp_path, data)
    df = pd.read_csv(tmp_path / "p5_reads.tsv", sep="\t")
    assert (
        df.query("variant=='native' and scale=='learned'").abs_change_nt.max() < 0.001
    )
    assert df.marginal_response.notna().equals(df.copies.eq(8))
    assert np.allclose(
        df.query(
            "variant=='all_open' and scale=='unit' and copies==8"
        ).marginal_response,
        1.0,
    )

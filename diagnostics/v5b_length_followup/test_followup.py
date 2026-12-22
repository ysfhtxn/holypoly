"""Synthetic checks for the offline CLI and isolated v5 feature interventions."""

import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from cohort import NT, read_json, sha
from effects import gate_partition, period, slope, timing_comparison
from followup import STAGES, archive, main, report
from interpret import decompose
from interventions import (
    compare_batch,
    extend,
    select_panel,
    streams,
    summarize,
    transform,
)
from measures import save_table
from run import write_json
from test_mechanism import fixture

from holypoly.models.model import HolypolyModel
from tests.isolated.helpers import tiny_v5_basecaller


def toy():
    """Use the previous replay's three toy reads, including zero and failure."""
    df, arrays, pa, plan = fixture()
    df["reliability_weight"] = 1 / (1 + (df.speed_log_sd / 0.15) ** 2)
    base, _, _ = decompose(df, arrays, pa, plan, 1.0)
    return base, arrays, plan


def test_timing():
    """A failed call cannot become zero. A changed archive must stop the run."""
    frame, _, plan = toy()
    a = timing_comparison(frame, plan, 55, 12)
    b = timing_comparison(frame, plan, 55, 12)
    pd.testing.assert_frame_equal(a["paired"], b["paired"])
    assert a["reads"].reliability_p07_nt.isna().sum() == 1
    assert a["reads"].called_zero_p07.sum() == 1
    frame.loc["long", "s_reliability"] = 7
    with pytest.raises(ValueError, match="drift"):
        timing_comparison(frame, plan, 55, 12)


def test_phase_gate():
    """Never join across inactive frames or count a never-open gate twice."""
    gate = np.array([1, 1, 0, 1, 1, 1, 1])
    rate = np.array([0.75, 1.25, 0.75, 1.25, 0.75, 1.25, 0.75])
    stats = period(gate, rate, 1, 0.5, 1)
    assert stats["pairs"] == stats["flips"] == 2
    assert stats["even_low"] == 1 and stats["odd_high"] == 3
    assert gate_partition(np.zeros(7), 0.5)["never"] == 7
    assert gate_partition(gate, 0.5)["middle"] == 1
    summary = slope(
        pd.DataFrame(
            dict(
                valid_frames=[250, 300, 350, 401, 450, 510],
                gate_sum=[250, 300, 350, 350, 350, 350],
            )
        ),
        350,
    )
    assert summary["slope_left"] == 1 and summary["slope_right"] == 0


def test_pair_and_insert():
    """Keep incomplete pairs and suffix padding intact, with exact matched raw spans."""
    x = torch.arange(7, dtype=torch.float32).reshape(1, 7, 1)
    mask = torch.tensor([[False] * 5 + [True] * 2])
    assert transform(x, mask, "swap").flatten().tolist() == [1, 0, 3, 2, 4, 5, 6]
    assert transform(x, mask, "mean").flatten().tolist() == [
        0.5,
        0.5,
        2.5,
        2.5,
        4,
        5,
        6,
    ]
    assert x.flatten().tolist() == list(range(7))
    signal = torch.arange(1200).reshape(1, 1, -1)
    pad = torch.arange(1200)[None, :] >= 611
    changed, m = extend(signal, pad, [52], 96, 6)
    assert (~m).sum() == 611 + 576
    assert torch.equal(changed[0, 0, 312:888], signal[0, 0, 24:312].repeat(2))
    assert torch.equal(changed[0, 0, 888:1187], signal[0, 0, 312:611])
    assert not changed[0, 0, 1187:].any()
    with pytest.raises(ValueError, match="exceeds"):
        extend(signal, pad, [52], 192, 6)


@torch.no_grad()
def test_frozen_interventions():
    """Use a tiny CPU v5 with real TCN heads for a pair of different signal lengths."""
    torch.manual_seed(7)
    model = (
        HolypolyModel(
            tiny_v5_basecaller(),
            head_type="tcn",
            length_head_mode="sum",
            length_head_type="gated_rate_integral",
        )
        .eval()
        .requires_grad_(False)
    )
    lengths = torch.tensor([989, 1200])
    width = 2400
    data = torch.randn(2, 1, width)
    pad = torch.arange(width)[None, :] >= lengths[:, None]
    data.masked_fill_(pad[:, None, :], 0.0)
    speed = torch.tensor([10.0, 12.0])
    ref = model.forward_poly(data, pad, s_local=speed)
    n = ((lengths + 5) // 6).numpy()
    ids = ("synthetic_a", "synthetic_b")
    df = pd.DataFrame(
        {
            NT: [80, 150],
            "valid_frames": n,
            "chunk_start_sample": 10,
            "chunk_end_sample": lengths.numpy() + 10,
            "status_failure": False,
            "matching_spans": ["[[10,999]]", "[[10,1210]]"],
            "s_local": speed.numpy(),
            "predicted_nt": ref.length.length_nt.numpy(),
            "nt_per_unit": 6 / speed.numpy(),
            "alpha": model.length_head_scalars()["alpha"],
        },
        index=pd.Index(ids, name="read_id"),
    )
    frames = dict(zip(ids, streams(ref.length, n), strict=True))
    plan = dict(
        settings=dict(chunk_size_samples=width),
        model_config=dict(poly_stride=6),
        gate_cut=0.5,
    )
    panel = select_panel(df, plan, 42, 3)
    assert len(panel) == 2 and (panel.cut_frame % 2 == 0).all()
    batch = SimpleNamespace(
        signal=data, raw_padding_mask=pad, s_local=speed, read_ids=ids
    )
    p, g = compare_batch(model, batch, panel, frames, plan, STAGES, "cpu")
    assert (
        len(p) == 6
        and len(g) == 6
        and torch.equal(ref.length.valid_mask.sum(1), torch.as_tensor(n))
    )
    assert all(v["total_delta_nt"] == 0 for v in p if v["arm"] == "original")
    assert all(
        v["new_gate_sum"] - v["original_gate_sum"]
        == pytest.approx(v["response"] * v["added_frames"])
        for v in g
    )
    tables = summarize(p, g)
    assert set(tables) == {"p1", "p2"}
    assert len(tables["p2"]["probe_summary"]) == 6
    tables["p1"]["phase"] = pd.DataFrame()
    tables["p2"]["slopes"] = pd.DataFrame()
    text = report(tables, len(panel), True)
    assert "swap" in text and "中位响应" in text
    panel["predicted_nt"] += 2
    with pytest.raises(ValueError, match="natural replay"):
        compare_batch(model, batch, panel, frames, plan, STAGES, "cpu")


def test_cli(tmp_path, monkeypatch):
    """Create a small validation archive, run all CPU stages, then reject tampering."""
    base, arrays, plan = toy()
    raw = tmp_path / "data"
    raw.mkdir()
    work = tmp_path / "work"
    src = work / "results/v5b_length_mechanism/fixture"
    out = work / "results/v5b_length_followup/inspect"
    for folder in ("00_replay", "08_summary", "07_read_atlas"):
        (src / folder).mkdir(parents=True)
    monkeypatch.setenv("HOLYPOLY_WORK_ROOT", str(work))
    monkeypatch.setenv("HOLYPOLY_DATA_ROOT", str(raw))
    monkeypatch.delenv("HOLYPOLY_POD5_ROOT", raising=False)
    plan.update(
        mode="full",
        test_evaluated=False,
        global_step=19548,
        raw_root=str(raw),
        coordinates="raw sample [start,end)",
        schedule=dict(
            streams=dict(length_validation=dict(n=len(base), order=plan["order"]))
        ),
    )
    plan["model_config"]["length_head_type"] = "gated_rate_integral"
    write_json(src / "plan.json", plan)
    save_table(base.reset_index(), src / "08_summary/read_decomposition.tsv")
    save_table(
        pd.DataFrame(dict(read_id=base.index[:2], page=[1, 2])),
        src / "07_read_atlas/pages.tsv",
    )
    np.savez(src / "00_replay/frames.npz", **arrays)
    receipt = {str(p.relative_to(src)): sha(p) for p in src.rglob("*") if p.is_file()}
    write_json(
        src / "complete.json",
        dict(status="complete", alpha=1.0, b_exit=0.0, sha256=receipt),
    )
    cmd = [
        "followup",
        "all",
        "--source",
        "fixture",
        "--name",
        "inspect",
        "--draws",
        "10",
        "--config",
        "configs/default.yaml",
    ]
    monkeypatch.setattr(sys, "argv", cmd + ["--dry-run"])
    main()
    assert not out.exists()
    monkeypatch.setattr(sys, "argv", cmd + ["--run"])
    main()
    receipt = read_json(out / "complete.json")
    assert all(sha(out / k) == v for k, v in receipt["sha256"].items())
    assert all((out / stage / "reads.tsv").exists() for stage in STAGES)
    assert "P2" in (out / "REPORT.md").read_text()
    with pytest.raises(ValueError, match="choose a new"):
        main()
    (src / "plan.json").write_text("{}")
    with pytest.raises(ValueError, match="corrupt"):
        archive(src)

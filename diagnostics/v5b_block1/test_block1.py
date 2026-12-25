"""Synthetic CPU tests for the frozen interventions and platform alignment."""

import numpy as np
import pandas as pd
import pytest
import torch
from alignment import align, run_alignment
from cohort import NT
from layers import batch as previous_batch
from main import QUICK
from paired import MODELS
from swaps import batch, first_blocks, publish, variants
from test_tcn_probe import PLAN, synthetic

PARAMS = dict(
    PLAN,
    model_config=dict(PLAN["model_config"], poly_stride=6, s_local_clamp=[4.0, 60.0]),
    gate_cut=0.5,
    edge=0.01,
)


@torch.no_grad()
def test_paired_swap(tmp_path):
    """Verify old controls, scaling endpoints and factorial interaction per read."""
    models, panel, x, refs, cross = synthetic()
    prior = previous_batch(models, panel, x, refs, cross, PLAN, "cpu")[0]
    controls = {(m, k): group for (m, k), group in prior.groupby(["model", "swap"])}
    before = [{name: v.clone() for name, v in m.state_dict().items()} for m in models]
    frame = batch(models, panel, x, controls, PARAMS, QUICK, "cpu")
    for state, m in zip(before, models, strict=True):
        assert all(torch.equal(v, state[k]) for k, v in m.state_dict().items())
    data = frame.pivot(
        index=["read_id", "model"], columns="variant", values="prediction_nt"
    )
    assert np.allclose(data.scale_0, data.skip_only)
    assert np.allclose(data.scale_1, data.native)
    assert np.allclose(data.blend_0, data.native)
    assert np.allclose(data.blend_1, data.block1)
    publish(frame, QUICK, tmp_path)
    interaction = pd.read_csv(
        tmp_path / "p1_interaction_reads.tsv", sep="\t"
    ).set_index(["read_id", "model"])
    assert np.allclose(
        interaction.interaction_nt.reindex(data.index),
        data.joint + data.native - data.block1 - data.block4,
    )
    for k, names in variants(QUICK).items():
        saved = pd.read_csv(tmp_path / f"{k}_reads.tsv", sep="\t")
        assert len(saved) == len(names) * len(panel) * len(MODELS)
        assert set(saved.variant) == set(names)
    controls[("holdout100", "block4")]["gate"] += 0.2
    with pytest.raises(ValueError, match="Gate drift"):
        batch(models, panel, x, controls, PARAMS, QUICK, "cpu")


@torch.no_grad()
def test_individual_convs():
    """Intervening on one convolution must not move the other or padding."""
    from copy import deepcopy

    models, *_ = synthetic()
    heads = [m.length_head for m in models]
    valid = torch.arange(12)[None, :] < torch.tensor([11, 7])[:, None]
    x = torch.randn(2, 12, 8)
    x[~valid] = torch.nan
    result = first_blocks(*heads, x, valid, variants(("p0",))["p0"])
    for key in ("conv1", "conv2"):
        replica = deepcopy(heads[0].blocks[0])
        setattr(replica, key, getattr(heads[1].blocks[0], key))
        assert torch.equal(result[key], replica(result["skip_only"], ~valid))
        assert not result[key][~valid].any()


def test_subframe(tmp_path):
    """Weight partial frames by actual raw widths and retain unsupported strata."""
    ids = ["partial", "all", "none"]
    panel = pd.DataFrame(
        {
            NT: [150] * 3,
            "chunk_start_sample": 10,
            "chunk_end_sample": 18,
            "valid_frames": 2,
            "matching_spans": ["[[14,18]]", "[[10,18]]", "[]"],
            "platform_samples": [4, 8, 0],
        },
        index=pd.Index(ids, name="read_id"),
    )
    frames = pd.DataFrame(
        dict(
            read_id=np.repeat(ids, 2),
            frame=[0, 1] * 3,
            start_sample=[10, 16] * 3,
            end_sample=[16, 18] * 3,
            gate_0=[1.0, 0.0] * 3,
            gate_1=[0.5, 0.9] * 3,
        )
    )
    result = align(panel, frames, PARAMS)
    inside = result[result.model.eq("original") & result.region.eq("inside")].set_index(
        "read_id"
    )
    assert inside.loc["partial", "saturated_high"] == 0.5
    assert inside.loc["partial", "saturated_low"] == 0.5
    assert inside.loc["all", "gate"] == 0.75
    assert np.isnan(inside.loc["none", "gate"])
    assert result.reason.eq("no_matched_platform").sum() == 4
    assert result.reason.eq("no_outside_samples").sum() == 2
    run_alignment(panel, frames, PARAMS, tmp_path)
    totals = pd.read_csv(tmp_path / "p3_summary.tsv", sep="\t")
    assert totals.n.eq(3).all() and totals.supported.sum() == 6
    frames.loc[0, "end_sample"] += 1
    with pytest.raises(ValueError, match="coordinates"):
        align(panel, frames, PARAMS)

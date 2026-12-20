"""CPU-only fixtures for the independent network diagnostic."""

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
import torch
from cohort import FILE, NT, cases
from network import select
from probes import capture, cross_heads, gradient_rows, statistics

from holypoly.models.tcn_heads import TCNLengthHead


@torch.no_grad()
def test_activation_and_swap():
    """Detect a silent classifier and count valid frames only."""
    torch.manual_seed(4)
    first = TCNLengthHead(8, length_head_type="gated_rate_integral").eval()
    first.status_classifier[0].weight.zero_()
    first.status_classifier[0].bias.fill_(-100)
    first.gate_proj.weight.zero_()
    first.gate_proj.bias.fill_(-11)
    second = deepcopy(first)
    second.gate_proj.bias.fill_(2)
    a = torch.randn(2, 7, 8)
    b = torch.randn_like(a)
    mask = torch.arange(7)[None, :] >= torch.tensor([[7], [3]])
    a[mask] = float("nan")
    with capture(first) as obs:
        out = first(a, mask, s_local=torch.ones(2) * 8)
    rows = statistics(first, obs, out)
    assert not first.gate_proj._forward_hooks
    assert [r["valid_frames"] for r in rows] == [7, 3]
    for row in rows:
        assert row["gelu_all_zero"] == row["bias_only"] == 1
        assert row["gate_abs_gt10"] == 1
        assert row["gate_abs_gt20"] == 0
    swap = cross_heads(first, second, a, b, mask)
    assert np.isfinite(list(swap.values())).all()
    for tag, gate in swap.items():
        if tag.startswith("gate_"):
            expected = -11.0 if tag.endswith("2") else 2.0
            np.testing.assert_allclose(gate, torch.tensor(expected).sigmoid().item())


def test_gradient_connectivity():
    """Zero gradients and unused parameters have different meanings."""
    x, y = [torch.tensor(3.0, requires_grad=True) for _ in range(2)]
    rows = list(
        gradient_rows(
            dict(length=2 * x, status=-3 * x + 0 * y, basecall=y * y),
            dict(shared=[x], other=[y]),
        )
    )
    assert rows[0]["length_status_cos"] == pytest.approx(-1)
    assert not rows[0]["basecall_connected"]
    assert "basecall_norm" not in rows[0]
    assert rows[1]["status_connected"] and rows[1]["status_norm"] == 0
    assert "status_basecall_cos" not in rows[1]
    assert rows[1]["basecall_norm"] == 6
    assert x.grad is y.grad is None


def test_matches():
    """Keep stable controls disjoint and matched by nominal value and file."""
    df = pd.DataFrame(
        {
            NT: [50, 50, 50, 0, 0] * 2,
            FILE: ["a"] * 5 + ["b"] * 5,
            "s_local": 9.0,
            "valid_frames": 20,
            "C2": [48, 50, 51, 13, 20] * 2,
            "C3": [5, 50, 51, 7, 20] * 2,
            "A3": 20,
            "A3_status": "zero_nt",
        },
        index=list("abcdefghij"),
    )
    masks = cases(df, 10)
    mode = pd.Series([True, True, False, True, False] * 2, index=df.index)
    chosen = select(df, masks, mode, 2, 3)
    pd.testing.assert_frame_equal(chosen, select(df, masks, mode, 2, 3))
    assert chosen.index.is_unique and len(chosen) == 10
    assert chosen.groupby(["match", NT])[FILE].nunique().eq(1).all()
    assert chosen.loc[list("abcde"), "group"].tolist() == ["G1", "G2", "G3", "G4", "G5"]
    with pytest.raises(ValueError, match="complete matches"):
        select(df, masks, mode, 3, 3)

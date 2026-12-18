"""Synthetic tests for alignment, masking radius and mass conservation."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from head_mask import boundary_mask, effects, radius_frames

from holypoly.models.tcn_heads import TCNLengthHead


@pytest.mark.parametrize("side", ["front", "end"])
def test_radius(side):
    """Masking the head cannot influence positions outside its receptive field."""
    torch.manual_seed(39)
    head = TCNLengthHead(8, length_head_type="gated_rate_integral").eval()
    radius = radius_frames(head)
    assert radius == 30
    x = torch.randn(2, 200, 8)
    saved = x.clone()
    speed = torch.tensor([12.0, 14.0])
    count = torch.tensor([160, 200])
    idx = torch.arange(200)[None]
    pad = idx >= count[:, None]
    trimmed = boundary_mask(pad, 40, side)
    assert (trimmed.sum(1) == pad.sum(1) + 40).all()
    with torch.no_grad():
        base = head(x, pad, s_local=speed)
        result = head(x, trimmed, s_local=speed)
    mask = (
        (idx >= 40 + radius)
        if side == "front"
        else (idx < count[:, None] - 40 - radius)
    )
    keep = mask & ~trimmed
    for a, b in [
        (base.frame_poly_prob, result.frame_poly_prob),
        (base.frame_rate, result.frame_rate),
    ]:
        assert torch.equal(a[keep], b[keep])
        assert (a[~trimmed] != b[~trimmed]).any()
    assert torch.equal(x, saved)
    with pytest.raises(ValueError):
        boundary_mask(pad, 160, side)


@pytest.mark.parametrize("side", ["front", "end"])
def test_accounting(side):
    """Compare the same physical frames and conserve original minus lost mass."""
    row = SimpleNamespace(
        start=0,
        end=3000,
        left=0,
        right=3000,
        raw_samples=3000,
        s_local=6,
        read_id="synthetic",
    )
    data = np.column_stack((np.linspace(0.1, 0.9, 500), np.ones(500)))
    target = data[80:] if side == "front" else data[:-80]
    whole, parts = effects(
        row, side, 80, 6, 30, data, data, target, np.zeros(len(target))
    )
    assert whole["net"] == pytest.approx(-whole["removed"])
    assert whole["common_change"] == whole["head_change"] == 0.0
    assert all(r["base_nt"] == r["full_nt"] for r in parts)
    assert [r["frames"] for r in parts if r["zone"].startswith("w")] == [40] * 3

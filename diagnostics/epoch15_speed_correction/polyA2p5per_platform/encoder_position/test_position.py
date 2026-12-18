"""Deterministic, synthetic tests for the position study. No data or checkpoint."""

import numpy as np
import pytest
import torch
from bonito.nn import TransformerEncoderLayer
from dispersion import decomposition, summarize_grid
from padding_probe import key_rule, pad_control, rope_control
from position_probe import (
    GRID,
    align,
    compare_features,
    indices,
    offsets,
    placed,
    record,
    transplant,
)


@pytest.mark.parametrize("n", [27, 36, 61, 119, 120])
def test_grid(n):
    """Every candidate sample, including a partial token, must be preserved."""
    raw = np.arange(n, dtype=np.float32) + 1
    plan = offsets([n], 120)
    for arm in GRID:
        delta = plan[arm]
        layout = placed([raw], delta, 120, "cpu")
        assert np.array_equal(layout[0, 0, 12 * delta[0] : 12 * delta[0] + n], raw)
        assert torch.count_nonzero(layout) == n
        start = torch.tensor(delta * 2)
        amount = torch.tensor([(n + 5) // 6])
        idx, mask = indices(start, 20, amount)
        assert mask.sum() == amount[0]
        assert torch.equal(idx[mask], torch.arange(amount[0]))
    with pytest.raises(ValueError):
        offsets([0, n], 120)
    with pytest.raises(ValueError):
        offsets([n + 120], 120)


def test_transplant():
    """Restore only real rows and align by original token, leaving context alone."""
    torch.manual_seed(58)
    source = torch.randn(2, 20, 6)
    bg = torch.randn_like(source)
    steps = torch.tensor([4, 6])
    counts = torch.tensor([12, 5])
    out = transplant(source, bg, steps, counts)
    _, valid = indices(steps, 20, counts)
    assert torch.equal(out[~valid], bg[~valid])
    back = align(out, steps, 12)
    assert torch.equal(source[0, :12], back[0])
    assert torch.equal(source[1, :5], back[1, :5])
    delta = compare_features(source, out, steps, counts, 12)
    assert torch.isnan(delta[1, -1]) and delta[0].abs().max() < 1e-6


def test_local_mask():
    """A padding key never reaches a valid query, even in a mixed batch."""
    rule = key_rule(torch.tensor([0, 3]), torch.tensor([4, 3]), (1, 2))
    q = torch.arange(8)[:, None]
    keys = torch.arange(8)[None]
    assert torch.equal(rule(1, 0, q, keys)[3], (keys[0] >= 3) & (keys[0] < 6))
    assert rule(0, 0, q, keys)[3].nonzero().flatten().tolist() == [2, 3]
    assert rule(1, 0, q, keys)[0].nonzero().flatten().tolist() == [0]


@torch.no_grad()
def test_isolated_attention():
    """True-padding masking preserves shifted content under native rotary attention."""
    torch.manual_seed(7)
    layer = TransformerEncoderLayer(16, 2, 32, 1.2, 0.5, attn_window=[5, 6]).eval()
    x = torch.randn(2, 24, 16)
    steps = torch.tensor([4, 5])
    n = torch.tensor([16, 10])
    original = layer(x)
    alt = transplant(x, torch.randn_like(x), steps, n)
    rule = layer.self_attn.mask_mod
    with pad_control([layer], torch.zeros_like(n), n):
        a = layer(x)
    with pad_control([layer], steps, n):
        b = align(layer(alt), steps, 16)
    for i, count in enumerate(n):
        torch.testing.assert_close(a[i, :count], b[i, :count], rtol=1e-5, atol=1e-5)
    assert layer.self_attn.mask_mod is rule
    with rope_control([layer], 128):
        torch.testing.assert_close(original, layer(x), rtol=1e-5, atol=1e-5)
    assert torch.equal(original, layer(x))


def test_change_split():
    """Both gate and rate can change, with exact accounting of the interaction."""
    base = np.array([[[0.2, 1], [0.8, 2], [0.4, 1]]])
    alt = np.array([[[0.3, 2], [0.4, 3], [0.6, 0.5]]])

    def output(x):
        return x, [np.prod(x, axis=-1).sum() / 2], [0]

    rec = record("x", "center", 1, 17, 12, output(base), output(alt), 0)
    assert rec["gate_nt"] + rec["rate_nt"] == pytest.approx(rec["delta_nt"])


def test_variance():
    """Check both identities and retain a negative fixed-layout variance change."""
    fixed = np.tile(np.arange(6.0)[:, None], (1, 5))
    assert decomposition(fixed)["share"] == 0
    y = fixed * np.arange(1, 6)
    parts = summarize_grid(y, np.array([[0, 1, 2, 3, 4, 5], [1, 3, 3, 4, 4, 5]]))
    assert parts["W"] + parts["B"] == pytest.approx(y.var())
    assert parts["left_relative_change"] < 0
    assert np.isnan(decomposition(np.ones_like(y))["share"])


def test_left_variance_fraction():
    """Exclude left while defining sensitivity, and recenter at each resample."""
    from fixed_spread import fraction

    x = np.array([1.0, 2.0, 3.0, 6.0])
    flag = np.array([False, True, False, True])
    assert fraction(x, flag) == pytest.approx(10 / 14)
    resampled = fraction(x, flag, np.array([[0, 0, 1, 1], [1, 1, 3, 3]]))
    np.testing.assert_allclose(resampled, [0.5, 1.0])

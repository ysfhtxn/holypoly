"""Integral laws, gradient isolation and compatibility using synthetic frames."""

from copy import deepcopy

import pytest
import torch
import torch.nn.functional as F

from holypoly.models.model import HolypolyModel, head_config_from_checkpoint
from holypoly.models.tcn_heads import TCNLengthHead
from tests.isolated.helpers import tiny_v5_basecaller


def integral_head(**options) -> TCNLengthHead:
    """Make a deterministic head without loading model files or signals."""
    torch.manual_seed(29)
    return TCNLengthHead(8, length_head_type="gated_rate_integral", **options).eval()


@pytest.mark.parametrize("features_mode", ["sum", "sum_mean_duration"])
def test_historical_mlp_forward_and_backward_are_exact(features_mode: str) -> None:
    """Compare with the pre-integral forward formula and every parameter gradient."""
    torch.manual_seed(31)
    head = TCNLengthHead(8, tcn_length_features=features_mode).eval()
    reference = deepcopy(head)
    features = torch.randn(2, 17, 8, requires_grad=True)
    original_features = features.detach().clone().requires_grad_()
    mask = torch.arange(17)[None] >= torch.tensor([17, 9])[:, None]
    actual = head(features, mask)
    hidden = reference.projection(original_features.masked_fill(mask[..., None], 0))
    hidden = hidden.masked_fill(mask[..., None], 0)
    for block in reference.blocks:
        hidden = block(hidden, mask)
    pooled = hidden.sum(1)
    length_features = pooled * reference.tcn_length_sum_scale
    if features_mode == "sum_mean_duration":
        counts = (~mask).sum(1, keepdim=True).to(hidden.dtype)
        length_features = torch.cat(
            (length_features, pooled / counts, torch.log1p(counts)), -1
        )
    length = F.softplus(reference.length_regressor(length_features).squeeze(-1))
    status = reference.status_classifier(pooled)
    torch.testing.assert_close(actual.length_nt, length, rtol=0, atol=0)
    torch.testing.assert_close(actual.status_logits, status, rtol=0, atol=0)
    (actual.length_nt.sum() + actual.status_logits.square().sum()).backward()
    (length.sum() + status.square().sum()).backward()
    torch.testing.assert_close(features.grad, original_features.grad, rtol=0, atol=0)
    assert head.state_dict().keys() == reference.state_dict().keys()
    assert not any("gate_proj" in name for name in head.state_dict())
    for actual_param, expected in zip(
        head.parameters(), reference.parameters(), strict=True
    ):
        torch.testing.assert_close(actual_param.grad, expected.grad, rtol=0, atol=0)


@pytest.mark.parametrize("batch,time", [(1, 1), (2, 13), (3, 27)])
def test_integral_shapes_padding_and_padding_gradients(batch: int, time: int) -> None:
    """NaN padding is excluded at projection, convolutions and final integration."""
    head = integral_head(use_exit_bias=True)
    features = torch.randn(batch, time, 8, requires_grad=True)
    mask = torch.arange(time)[None].expand(batch, -1) >= max(1, time // 2)
    speeds = torch.full((batch,), 12.0)
    location_status = torch.randn(batch, 3, requires_grad=True)
    output = head(
        features, mask, s_local=speeds, location_status_logits=location_status
    )
    changed = features.detach().clone().masked_fill(mask[..., None], torch.nan)
    repeated = head(
        changed, mask, s_local=speeds, location_status_logits=location_status
    )
    assert output.length_nt.shape == output.raw_integral_len.shape == (batch,)
    assert output.frame_poly_prob.shape == output.frame_rate.shape == (batch, time)
    assert output.valid_mask.dtype == torch.bool
    assert torch.equal(output.valid_mask, ~mask)
    assert output.alpha.ndim == output.b_exit.ndim == 0
    assert output.alpha.item() == pytest.approx(0.83)
    assert output.b_exit.item() == pytest.approx(6.0)
    torch.testing.assert_close(output.length_nt, repeated.length_nt, rtol=0, atol=0)
    extended = torch.cat((changed, torch.full((batch, 7, 8), torch.nan)), 1)
    extended_mask = torch.cat((mask, torch.ones(batch, 7, dtype=torch.bool)), 1)
    padded = head(
        extended, extended_mask, s_local=speeds, location_status_logits=location_status
    )
    torch.testing.assert_close(output.length_nt, padded.length_nt, rtol=1e-6, atol=1e-6)
    output.length_nt.sum().backward()
    assert features.grad[mask].count_nonzero() == 0
    assert features.grad[~mask].abs().sum() > 0
    assert location_status.grad is None


def test_constant_frames_extrapolate_and_cancel_speed_scaling_exactly() -> None:
    """The laws apply to identical TCN outputs h, before read-level correction."""
    head = integral_head(rate_beta=0.25)
    with torch.no_grad():
        head.gate_proj.weight.zero_()
        head.gate_proj.bias.zero_()
        head.rate_proj.weight.zero_()
        head.rate_proj.bias.zero_()
    status = torch.zeros(1, 3)

    def predict(frames: int, speed: float) -> torch.Tensor:
        hidden = torch.ones(1, frames, 128)
        return head.integrate_frames(
            hidden,
            torch.ones(1, frames, dtype=torch.bool),
            torch.tensor([speed]),
            status,
        )["length_nt"]

    original = predict(8, 12.0)
    torch.testing.assert_close(predict(16, 12.0), 2 * original, rtol=0, atol=0)
    torch.testing.assert_close(predict(16, 24.0), original, rtol=0, atol=0)
    torch.testing.assert_close(predict(32, 48.0), original, rtol=0, atol=0)


def test_negative_zero_anchor_with_enabled_exit_bias() -> None:
    """Exactly zero frame and fused present probabilities produce exactly zero."""
    head = integral_head(use_exit_bias=True)
    with torch.no_grad():
        head.gate_proj.weight.zero_()
        head.gate_proj.bias.fill_(-1000)
    result = head.integrate_frames(
        torch.ones(2, 8, 128),
        torch.ones(2, 8, dtype=torch.bool),
        torch.full((2,), 12.0),
        torch.tensor([[-1000.0, 0.0, 0.0]] * 2),
    )
    assert result["frame_poly_prob"].count_nonzero() == 0
    assert result["b_exit"].item() > 0
    assert torch.equal(result["length_nt"], torch.zeros(2))


def test_all_integral_parameters_receive_gradients_but_fused_logits_do_not() -> None:
    head = integral_head(use_exit_bias=True)
    status = torch.randn(2, 3, requires_grad=True)
    result = head.integrate_frames(
        torch.full((2, 8, 128), 0.1, requires_grad=True),
        torch.ones(2, 8, dtype=torch.bool),
        torch.tensor([12.0, 18.0]),
        status,
    )
    result["length_nt"].sum().backward()
    for parameter in (
        head.gate_proj.weight,
        head.gate_proj.bias,
        head.rate_proj.weight,
        head.rate_proj.bias,
        head.log_alpha,
        head.raw_b_exit,
    ):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0
    assert status.grad is None


def test_fused_status_exit_bias_and_inference_override() -> None:
    torch.manual_seed(23)
    model = HolypolyModel(
        tiny_v5_basecaller(),
        head_type="tcn",
        length_head_mode="sum",
        length_head_type="gated_rate_integral",
        use_exit_bias=True,
    ).eval()
    signal, speed = torch.randn(2, 1, 72), torch.tensor([12.0, 16.0])
    output = model(signal, s_local=speed)
    without = model.forward_poly(signal, s_local=speed, force_zero_exit_bias=True)
    fused = (output.location.status_logits + output.length.status_logits) / 2
    torch.testing.assert_close(
        output.length.length_nt,
        output["raw_integral_len"]
        + fused.softmax(-1)[:, 0].detach() * output["b_exit"],
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        without.length.length_nt, output["raw_integral_len"], rtol=0, atol=0
    )
    assert without["b_exit"].item() == 0
    assert set(output.length.diagnostics) <= set(dict(output))
    assert output["length"] is output.length
    torch.testing.assert_close(
        output.basecall_scores, model.basecaller(signal), rtol=0, atol=0
    )
    model.zero_grad(set_to_none=True)
    output.length.length_nt.sum().backward()
    assert all(p.grad is None for p in model.location_head.parameters())
    assert all(p.grad is None for p in model.length_head.status_classifier.parameters())
    restored = HolypolyModel(
        tiny_v5_basecaller(),
        **head_config_from_checkpoint({"head_config": model.head_config}),
    ).eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(
        restored(signal, s_local=speed).length.length_nt,
        output.length.length_nt,
        rtol=0,
        atol=0,
    )
    assert model.length_head_scalars() == pytest.approx({"alpha": 0.83, "b_exit": 6.0})


@pytest.mark.parametrize(
    "speed",
    [
        None,
        torch.tensor([float("nan")]),
        torch.tensor([0.0]),
        torch.tensor([-2.0]),
        torch.tensor([float("inf")]),
        torch.ones(1, 1),
        torch.tensor([12]),
    ],
)
def test_missing_or_invalid_local_speed_fails(speed) -> None:
    with pytest.raises(ValueError, match="s_local"):
        integral_head()(torch.randn(1, 8, 8), s_local=speed)


def test_beta_zero_and_speed_clamps() -> None:
    head = integral_head(rate_beta=0)
    features = torch.randn(2, 8, 8)
    output = head(features, s_local=torch.tensor([0.25, 1000.0]))
    clamped = head(features, s_local=torch.tensor([4.0, 60.0]))
    torch.testing.assert_close(output.length_nt, clamped.length_nt, rtol=0, atol=0)
    torch.testing.assert_close(output.frame_rate, output.alpha.expand(2, 8))
    output.length_nt.sum().backward()
    assert all(
        not p.requires_grad and p.grad is None for p in head.rate_proj.parameters()
    )
    assert not head.raw_b_exit.requires_grad and head.raw_b_exit.grad is None
    assert output.b_exit.item() == 0
    assert torch.equal(
        head.alpha_for_direction("polyA"), head.alpha_for_direction("polyT")
    )


@pytest.mark.parametrize(
    "options",
    [
        {"rate_beta": -0.1},
        {"rate_beta": 1.0},
        {"init_alpha": 0.0},
        {"init_alpha": float("nan")},
        {"b_exit_max": 0.0},
        {"poly_stride": 0},
        {"s_local_clamp": (60.0, 4.0)},
        {"s_local_clamp": (0.0, 60.0)},
    ],
)
def test_invalid_integral_configuration_fails(options) -> None:
    with pytest.raises(ValueError):
        integral_head(**options)

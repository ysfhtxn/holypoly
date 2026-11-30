"""Independent residual TCN branches for length and global read status only."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as functional
from torch import Tensor, nn

from holypoly.models.length_head_config import (
    DEFAULT_TCN_LENGTH_FEATURES,
    DEFAULT_TCN_LENGTH_SUM_SCALE,
    RateIntegralConfig,
    validate_length_head_type,
    validate_tcn_length_features,
    validate_tcn_length_sum_scale,
)
from holypoly.models.poly_heads import (
    PolyClass,
    PolyLengthHead,
    PolyLengthOutput,
    PolyLocationHead,
    PolyLocationOutput,
    ReadStatus,
)
from holypoly.models.timing_head import timing_regression_features

CHANNELS = 128
DILATIONS = (1, 2, 4, 8)
TCN_DROPOUT = 0.1


class ResidualTCNBlock(nn.Module):
    """Preserve [B,T,128]; True padding is zeroed before and after convolutions."""

    def __init__(self, dilation: int) -> None:
        super().__init__()
        if dilation not in DILATIONS:
            raise ValueError(f"TCN dilation must be one of {DILATIONS}")
        self.norm1 = nn.LayerNorm(CHANNELS)
        self.conv1 = nn.Conv1d(
            CHANNELS, CHANNELS, kernel_size=3, dilation=dilation, padding=dilation
        )
        self.norm2 = nn.LayerNorm(CHANNELS)
        self.conv2 = nn.Conv1d(
            CHANNELS, CHANNELS, kernel_size=3, dilation=dilation, padding=dilation
        )
        self.dropout1 = nn.Dropout(TCN_DROPOUT)
        self.dropout2 = nn.Dropout(TCN_DROPOUT)

    def forward(self, hidden: Tensor, padding_mask: Tensor) -> Tensor:
        """Apply channel LayerNorm and symmetric convolutions in encoder frame order."""
        mask = padding_mask.unsqueeze(-1)
        residual = hidden.masked_fill(mask, 0.0)
        branch = self.norm1(residual).masked_fill(mask, 0.0)
        branch = self.conv1(branch.transpose(1, 2)).transpose(1, 2)
        branch = branch.masked_fill(mask, 0.0)
        branch = self.dropout1(functional.gelu(branch))
        branch = self.norm2(branch).masked_fill(mask, 0.0)
        branch = self.conv2(branch.transpose(1, 2)).transpose(1, 2)
        branch = self.dropout2(branch.masked_fill(mask, 0.0))
        return (residual + branch).masked_fill(mask, 0.0)


def _projection(input_features: int) -> nn.Sequential:
    """Project each encoder frame independently to the fixed TCN channel count."""
    return nn.Sequential(
        nn.LayerNorm(input_features), nn.Linear(input_features, CHANNELS), nn.GELU()
    )


def _classifier(outputs: int, input_features: int = CHANNELS) -> nn.Sequential:
    """Create one independent input_features -> 64 -> outputs read-level MLP."""
    return nn.Sequential(
        nn.Linear(input_features, 64), nn.GELU(), nn.Linear(64, outputs)
    )


def _encode(
    projection: nn.Module,
    blocks: nn.ModuleList,
    features: Tensor,
    padding_mask: Tensor,
) -> Tensor:
    """Isolate padded frames, including nonfinite sentinels, throughout the TCN."""
    mask = padding_mask.unsqueeze(-1)
    hidden = projection(features.masked_fill(mask, 0.0)).masked_fill(mask, 0.0)
    for block in blocks:
        hidden = block(hidden, padding_mask)
    return hidden


class TCNLengthHead(PolyLengthHead):
    """TCN with an opt-in frame integral or the historical masked-pooling MLP."""

    def __init__(
        self,
        input_features: int,
        *,
        tcn_length_sum_scale: float = DEFAULT_TCN_LENGTH_SUM_SCALE,
        tcn_length_features: str = DEFAULT_TCN_LENGTH_FEATURES,
        use_timing_reference: bool = False,
        length_head_type: str = "sum_mean_duration",
        poly_stride: int = 6,
        rate_beta: float = 0.25,
        init_alpha: float = 0.83,
        use_exit_bias: bool = False,
        b_exit_max: float = 10.0,
        s_local_clamp: tuple[float, float] = (4.0, 60.0),
    ) -> None:
        self.tcn_length_sum_scale = validate_tcn_length_sum_scale(tcn_length_sum_scale)
        self.tcn_length_features = validate_tcn_length_features(tcn_length_features)
        self.length_head_type = validate_length_head_type(length_head_type)
        super().__init__(input_features, CHANNELS)
        self.projection = _projection(input_features)
        self.blocks = nn.ModuleList(ResidualTCNBlock(d) for d in DILATIONS)
        regression_features = (
            2 * CHANNELS + 1
            if self.tcn_length_features == "sum_mean_duration"
            else CHANNELS
        )
        if self.length_head_type == "sum_mean_duration":
            self.length_regressor = _classifier(1, regression_features)
        else:
            if use_timing_reference:
                raise ValueError("gated_rate_integral cannot use the timing residual")
            self.integral_config = RateIntegralConfig(
                poly_stride,
                rate_beta,
                init_alpha,
                use_exit_bias,
                b_exit_max,
                s_local_clamp,
            )
            del self.length_regressor
            self.gate_proj = nn.Linear(CHANNELS, 1)
            self.rate_proj = nn.Linear(CHANNELS, 1)
            self.rate_proj.requires_grad_(rate_beta > 0)
            self.log_alpha = nn.Parameter(torch.tensor(math.log(init_alpha)))
            # 60% of the configured maximum: 6 nt with the default 10-nt cap.
            self.raw_b_exit = nn.Parameter(
                torch.tensor(math.log(0.6 / 0.4)), requires_grad=use_exit_bias
            )
        self.status_classifier = _classifier(len(ReadStatus))
        self.timing_residual = (
            _classifier(1, regression_features + 2) if use_timing_reference else None
        )
        if self.timing_residual is not None:
            nn.init.zeros_(self.timing_residual[-1].weight)
            nn.init.zeros_(self.timing_residual[-1].bias)

    def forward(
        self,
        features: Tensor,
        padding_mask: Tensor | None = None,
        *,
        raw_lengths_samples: Tensor | None = None,
        timing_reference: Tensor | None = None,
        s_local: Tensor | None = None,
        location_status_logits: Tensor | None = None,
        force_zero_exit_bias: bool = False,
    ) -> PolyLengthOutput:
        """Return [B] length with optional timing and independent status logits."""
        batch, checked_mask = self._prepare_inputs(features, padding_mask)
        hidden = _encode(self.projection, self.blocks, batch, checked_mask)
        pooled = hidden.sum(dim=1)
        if self.length_head_type == "gated_rate_integral":
            if timing_reference is not None:
                raise ValueError(
                    "gated_rate_integral requires s_local, not timing residual"
                )
            status = self.status_classifier(pooled)
            shared = (
                status
                if location_status_logits is None
                else (status + location_status_logits) / 2
            )
            diagnostic = self.integrate_frames(
                hidden,
                ~checked_mask,
                s_local,
                shared,
                force_zero_exit_bias=force_zero_exit_bias,
            )
            length_nt = diagnostic.pop("length_nt")
            return PolyLengthOutput(
                length_nt, status, self.decode_lengths(length_nt, status), **diagnostic
            )
        # [B,128] sum stays cumulative. Optional [B,128] mean and [B,1]
        # log1p(valid encoder frames) describe the candidate, not a true Poly span.
        length_features = pooled * self.tcn_length_sum_scale
        if self.tcn_length_features == "sum_mean_duration":
            counts = (~checked_mask).sum(dim=1, keepdim=True).to(hidden.dtype)
            length_features = torch.cat(
                (length_features, pooled / counts, torch.log1p(counts)), dim=-1
            )
        length_logit = self.length_regressor(length_features).squeeze(-1)
        if timing_reference is not None:
            if self.timing_residual is None:
                raise ValueError("TCN timing requires a timing-enabled head")
            timing = timing_regression_features(
                pooled, timing_reference, raw_lengths_samples
            )
            residual_input = torch.cat((length_features, timing[:, [0, 3]]), dim=-1)
            length_logit = (
                length_logit
                + self.timing_residual(residual_input).squeeze(-1) * timing[:, 2]
            )
        length_nt = functional.softplus(length_logit)
        status = self.status_classifier(pooled)
        return PolyLengthOutput(
            length_nt, status, self.decode_lengths(length_nt, status)
        )

    def alpha_for_direction(self, poly_type: str | None = None) -> Tensor:
        """Return the current shared positive alpha; reserve A/T-specific lookup."""
        if poly_type not in (None, "polyA", "polyT"):
            raise ValueError("alpha direction must be polyA or polyT")
        return self.log_alpha.exp()

    def integral_scalars(
        self, *, force_zero_exit_bias: bool = False
    ) -> dict[str, Tensor]:
        """Expose current alpha and effective exit bias for diagnostics and logs."""
        enabled = self.integral_config.use_exit_bias and not force_zero_exit_bias
        return {
            "alpha": self.alpha_for_direction(),
            "b_exit": (
                self.integral_config.b_exit_max * self.raw_b_exit.sigmoid()
                if enabled
                else self.log_alpha.new_zeros(())
            ),
        }

    def integrate_frames(
        self,
        hidden: Tensor,
        valid_mask: Tensor,
        s_local: Tensor | None,
        status_logits: Tensor,
        *,
        force_zero_exit_bias: bool = False,
    ) -> dict[str, Tensor]:
        """Integrate float [B,T,128] TCN frames using samples/nt speeds [B].

        True in the bool [B,T] mask denotes valid frames. This operation has no
        temporal receptive field: repeated identical frames accumulate linearly.
        The fused [B,3] status probability is detached before exit correction.
        """
        if self.length_head_type != "gated_rate_integral":
            raise ValueError("integrate_frames requires gated_rate_integral")
        if hidden.ndim != 3 or hidden.shape[-1] != CHANNELS:
            raise ValueError("hidden must have shape [batch,time,128]")
        if (
            valid_mask.shape != hidden.shape[:2]
            or valid_mask.dtype != torch.bool
            or valid_mask.device != hidden.device
        ):
            raise ValueError("valid_mask must be bool [batch,time] on hidden device")
        if (
            s_local is None
            or s_local.shape != (hidden.shape[0],)
            or not s_local.is_floating_point()
            or s_local.device != hidden.device
            or not torch.isfinite(s_local).all()
            or torch.any(s_local <= 0)
        ):
            raise ValueError(
                "s_local must be finite positive float [batch] in samples/nt"
            )
        if (
            status_logits.shape != (hidden.shape[0], len(ReadStatus))
            or status_logits.device != hidden.device
        ):
            raise ValueError("status_logits must have shape [batch,3] on hidden device")
        checked = hidden.masked_fill(~valid_mask.unsqueeze(-1), 0.0)
        probabilities = self.gate_proj(checked).sigmoid().squeeze(-1)
        delta = self.rate_proj(checked).tanh().squeeze(-1)
        scalars = self.integral_scalars(force_zero_exit_bias=force_zero_exit_bias)
        rates = scalars["alpha"] * (1.0 + self.integral_config.rate_beta * delta)
        # Accumulate in at least float32, including during autocast inference.
        frame_units = (probabilities.float() * rates.float() * valid_mask.float()).sum(
            dim=1
        )
        safe_speed = s_local.float().clamp(*self.integral_config.s_local_clamp)
        raw_length = (
            float(self.integral_config.poly_stride) / safe_speed
        ) * frame_units
        present = status_logits.detach().softmax(-1)[:, int(ReadStatus.POLY_PRESENT)]
        return {
            "length_nt": raw_length + present * scalars["b_exit"],
            "frame_poly_prob": probabilities,
            "frame_rate": rates,
            "raw_integral_len": raw_length,
            **scalars,
            "valid_mask": valid_mask,
        }


class TCNLocationHead(PolyLocationHead):
    """Masked-mean TCN for global status; no per-frame location classifier."""

    def __init__(self, input_features: int) -> None:
        super().__init__(input_features, CHANNELS)
        del self.location_classifier
        self.projection = _projection(input_features)
        self.blocks = nn.ModuleList(ResidualTCNBlock(d) for d in DILATIONS)
        self.status_classifier = _classifier(len(ReadStatus))

    def forward(
        self, features: Tensor, padding_mask: Tensor | None = None
    ) -> PolyLocationOutput:
        """Keep the output schema with zero location placeholders, never coordinates."""
        batch, checked_mask = self._prepare_inputs(features, padding_mask)
        hidden = _encode(self.projection, self.blocks, batch, checked_mask)
        counts = (~checked_mask).sum(dim=1, keepdim=True).to(hidden.dtype)
        pooled = hidden.sum(dim=1) / counts
        locations = hidden.new_zeros((*hidden.shape[:2], len(PolyClass)))
        return PolyLocationOutput(
            locations, self.status_classifier(pooled), checked_mask
        )

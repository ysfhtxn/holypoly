"""Opt-in timing fusion with an exact original sum-head path for missing evidence."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from holypoly.models.poly_heads import PolyLengthOutput
from holypoly.models.pooling_heads import SumLengthHead


def timing_regression_features(
    pooled: Tensor, timing_reference: Tensor, raw_lengths_samples: Tensor | None
) -> Tensor:
    """Return [B,4] with the timing vector and log1p(candidate samples / rate)."""
    if (
        timing_reference.shape != (pooled.shape[0], 3)
        or timing_reference.device != pooled.device
        or not timing_reference.is_floating_point()
    ):
        raise ValueError("timing_reference must be float [batch,3] on features device")
    if not torch.isfinite(timing_reference).all():
        raise ValueError("timing reference must be finite; missing rows use zeros")
    available = timing_reference[:, 2] == 1
    if (
        torch.any((timing_reference[:, 2] != 0) & ~available)
        or torch.any(timing_reference[:, :2] < 0)
        or torch.any(available & (timing_reference[:, 0] <= 0))
    ):
        raise ValueError("invalid timing rate, dispersion or availability")
    if (
        raw_lengths_samples is None
        or raw_lengths_samples.shape != (pooled.shape[0],)
        or raw_lengths_samples.device != pooled.device
        or not torch.isfinite(raw_lengths_samples).all()
        or torch.any(raw_lengths_samples <= 0)
    ):
        raise ValueError("timing fusion needs positive raw_lengths_samples [batch]")
    metadata = timing_reference.to(pooled.dtype).masked_fill(~available[:, None], 0)
    rate = metadata[:, 0].expm1().clamp_min(torch.finfo(pooled.dtype).eps)
    if not torch.isfinite(rate).all():
        raise ValueError("timing rate exceeds model numeric range")
    rate = rate.masked_fill(~available, 1)
    ratio = torch.log1p(raw_lengths_samples.to(pooled.dtype) / rate)
    return torch.cat((metadata, ratio.masked_fill(~available, 0)[:, None]), -1)


class TimingReferenceLengthHead(SumLengthHead):
    """Fuse pooled features, timing rate/dispersion and provisional duration ratio.

    The residual acts on the pre-softplus length logit only. Status remains the
    original classifier. Missing references bypass the residual exactly; a zero
    initialized final layer preserves the original prediction at initialization.
    """

    def __init__(
        self,
        input_features: int,
        hidden_features: int = 128,
        *,
        batch_first: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__(
            input_features, hidden_features, batch_first=batch_first, dropout=dropout
        )
        self.timing_residual = nn.Sequential(
            nn.Linear(hidden_features + 4, hidden_features),
            nn.GELU(),
            nn.Linear(hidden_features, 1),
        )
        nn.init.zeros_(self.timing_residual[-1].weight)
        nn.init.zeros_(self.timing_residual[-1].bias)

    def forward(
        self,
        features: Tensor,
        padding_mask: Tensor | None = None,
        *,
        raw_lengths_samples: Tensor | None = None,
        timing_reference: Tensor | None = None,
    ) -> PolyLengthOutput:
        """Timing is float [B,3]: log1p(samples/base), log-rate SD, availability."""
        if timing_reference is None:
            return super().forward(features, padding_mask)
        batch, checked_mask = self._prepare_inputs(features, padding_mask)
        hidden = self.projection(batch)
        pooled = hidden.masked_fill(checked_mask.unsqueeze(-1), 0).sum(1)
        extra = timing_regression_features(
            pooled, timing_reference, raw_lengths_samples
        )
        residual = self.timing_residual(torch.cat((pooled, extra), -1)).squeeze(-1)
        original = self.length_regressor(pooled).squeeze(-1)
        value = F.softplus(original + residual * extra[:, 2])
        status = self.status_classifier(pooled)
        return PolyLengthOutput(value, status, self.decode_lengths(value, status))

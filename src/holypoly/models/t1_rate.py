"""Opt-in V5-M T1 readout for a frozen early Bonito v5 Transformer block."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from holypoly.models.joint_model import JointHolypolyModel


class T1Rate(nn.Module):  # type: ignore[misc]
    """Replace only the logit input of the existing bounded Rate integral."""

    def __init__(self, width: int, mode: str, scale: float) -> None:
        super().__init__()
        if mode not in ("global", "local", "local_nearest") or not scale > 0:
            raise ValueError("invalid T1 mode or log-speed scale")
        self.mode = mode
        self.scale = scale
        # No random draws. Every new branch starts at exactly constant Rate.
        self.weight = nn.Parameter(torch.zeros(width))
        self.speed_weight = (
            nn.Parameter(torch.zeros(())) if mode == "local_nearest" else None
        )
        self.tokens: Tensor | None = None
        self.padding: Tensor | None = None
        self.log_ratio: Tensor | None = None

    def forward(self, hidden: Tensor) -> Tensor:
        """Map [B,T/2,C] frozen tokens to [B,T,1] logits, ignoring padded frames."""
        tokens, pad, ratio = self.tokens, self.padding, self.log_ratio
        self.tokens = self.padding = self.log_ratio = None
        if (
            tokens is None
            or pad is None
            or tokens.shape
            != (hidden.size(0), hidden.size(1) // 2, self.weight.numel())
            or hidden.size(1) % 2
            or pad.shape != hidden.shape[:2]
        ):
            raise ValueError("missing T1 batch or incompatible v5 frame grid")
        valid = ~pad[:, ::2]
        x = tokens.detach().float().masked_fill(~valid.unsqueeze(-1), 0)
        score = F.layer_norm(x, (x.size(-1),)) @ self.weight
        if self.mode == "global":
            score = (score.sum(1) / valid.sum(1))[:, None].expand_as(score)
        if self.speed_weight is not None:
            if ratio is None or ratio.shape != (hidden.size(0),):
                raise ValueError("missing nearest-window log ratio")
            score = score + self.speed_weight * ratio[:, None] / self.scale
        return score.repeat_interleave(2, dim=1).masked_fill(pad, 0).unsqueeze(-1)


def install_t1_rate(
    model: JointHolypolyModel, mode: str, beta: float, scale: float, *, fixed: bool
) -> None:
    """Install after the common initialization check and before building AdamW."""
    head = model.length_head
    blocks = list(model.basecaller.encoder.transformer_encoder.children())
    if (
        len(blocks) < 2
        or any(p.requires_grad for p in blocks[0].parameters())
        or head.integral_config.rate_beta != 0
        or head.integral_config.use_exit_bias
        or head.integral_config.poly_stride != 6
        or not 0 < beta < 1
    ):
        raise ValueError("expected frozen T1 and the D4/D10 constant-Rate head")
    if fixed:
        model.requires_grad_(False)
        model.unfreeze_last_layers = 0
        model.eval()
    width = head.projection[0].normalized_shape[0]
    head.rate_proj = T1Rate(width, mode, scale).to(head.log_alpha.device)
    head.integral_config = replace(head.integral_config, rate_beta=beta)
    model.head_config["rate_beta"] = beta


@contextmanager
def rate_batch(
    model: JointHolypolyModel, log_ratio: Tensor | None = None
) -> Iterator[None]:
    """Bind one Poly forward. Remove both hooks before the separate CRF forward."""
    head = model.length_head
    rate = head.rate_proj
    if not isinstance(rate, T1Rate):
        if log_ratio is not None:
            raise ValueError("unexpected timing input for baseline")
        yield
        return
    if (rate.speed_weight is None) != (log_ratio is None):
        raise ValueError("unexpected or missing nearest-window input")
    block = next(model.basecaller.encoder.transformer_encoder.children())

    def capture(module: nn.Module, inputs: Any, result: Tensor) -> None:
        """Capture a single detached T1 result, before v5 upsampling."""
        early.remove()
        rate.tokens = result.detach()

    def mask(module: nn.Module, inputs: tuple[Tensor, ...]) -> None:
        """Use the actual encoder padding mask, with True indicating padding."""
        late.remove()
        rate.padding = inputs[1]

    rate.log_ratio = log_ratio
    early = block.register_forward_hook(capture)
    late = head.register_forward_pre_hook(mask)
    try:
        yield
    finally:
        early.remove()
        late.remove()
        rate.tokens = rate.padding = rate.log_ratio = None

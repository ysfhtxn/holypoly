"""Opt-in shared Gate projections on Bonito v5 frame pairs or Transformer tokens."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager

from torch import Tensor, nn
from torch.nn import functional as F

from holypoly.models.joint_model import JointHolypolyModel
from holypoly.models.tcn_heads import _encode


class SharedGate(nn.Module):  # type: ignore[misc]
    """Reuse the original trainable projection and distinguish checkpoint layouts."""

    def __init__(self, projection: nn.Linear, mode: str) -> None:
        super().__init__()
        if mode not in ("pair", "token"):
            raise ValueError("expected pair or token Gate")
        self.weight = projection.weight
        self.bias = projection.bias
        self.mode = mode
        # Strict loading cannot silently fall back to another Gate architecture.
        self.register_buffer(f"{mode}_gate", self.weight.new_ones(()))
        self.padding: Tensor | None = None
        self.encode_tokens: Callable[[Tensor], Tensor] | None = None

    def forward(self, hidden: Tensor) -> Tensor:
        """Return [B,T,1] logits with one value per valid pair on the frame grid."""
        pad, encode = self.padding, self.encode_tokens
        self.padding = self.encode_tokens = None
        batch, frames, width = hidden.shape
        if pad is None or pad.shape != (batch, frames) or frames % 2:
            raise ValueError("missing Gate batch or incompatible v5 frame grid")
        if self.mode == "pair":
            # Average logits before sigmoid. An unpaired valid tail has weight one.
            logits = F.linear(hidden, self.weight, self.bias).squeeze(-1)
            pairs = logits.masked_fill(pad, 0).reshape(batch, -1, 2)
            count = (~pad).reshape(batch, -1, 2).sum(-1).clamp_min(1)
            score = (pairs.sum(-1) / count).unsqueeze(-1)
        else:
            if encode is None:
                raise ValueError("missing pre-upsampling tokens")
            tokens = encode(pad[:, ::2])
            if tokens.shape != (batch, frames // 2, width):
                raise ValueError("incompatible token Gate features")
            score = F.linear(tokens, self.weight, self.bias)
        return score.repeat_interleave(2, dim=1).masked_fill(pad.unsqueeze(-1), 0)


def install_gate(model: JointHolypolyModel, mode: str) -> None:
    """Preserve Parameter IDs when installing after the initialization check."""
    head = model.length_head
    up = model.basecaller.encoder.upsample
    if (
        not isinstance(head.gate_proj, nn.Linear)
        or up.scale_factor != 2
        or not up.batch_first
        or up.d_model != head.projection[0].normalized_shape[0]
        or head.integral_config.poly_stride != 6
        or head.integral_config.use_exit_bias
    ):
        raise ValueError("expected unmodified D4/D10 Gate and v5 linear upsampling")
    if mode != "frame":
        head.gate_proj = SharedGate(head.gate_proj, mode)


@contextmanager
def gate_batch(model: JointHolypolyModel) -> Iterator[None]:
    """Bind one Poly call and remove the hooks before the CRF-only forward."""
    head = model.length_head
    gate = head.gate_proj
    if not isinstance(gate, SharedGate):
        yield
        return

    def capture(module: nn.Module, inputs: tuple[Tensor, ...]) -> None:
        """Keep the gradient to the final Transformer block before upsampling."""
        assert early is not None
        early.remove()
        tokens = inputs[0]

        def encode(pad: Tensor) -> Tensor:
            """Apply the same length TCN at token scale after the status readout."""
            if tokens.shape[:2] != pad.shape:
                raise ValueError("incompatible token and frame grids")
            return _encode(head.projection, head.blocks, tokens, pad)

        gate.encode_tokens = encode

    def bind_mask(module: nn.Module, inputs: tuple[Tensor, ...]) -> None:
        """Bind the frame padding supplied by the actual v5 encoder adapter."""
        late.remove()
        gate.padding = inputs[1]

    up = model.basecaller.encoder.upsample
    early = up.register_forward_pre_hook(capture) if gate.mode == "token" else None
    late = head.register_forward_pre_hook(bind_mask)
    try:
        yield
    finally:
        if early is not None:
            early.remove()
        late.remove()
        gate.padding = gate.encode_tokens = None

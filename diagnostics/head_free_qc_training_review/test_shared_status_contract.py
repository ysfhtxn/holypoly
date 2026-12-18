"""CPU synthetic proof: average-logit supervision need not identify each branch."""

import torch

from holypoly.models.poly_heads import (
    PolyAuxiliaryOutput,
    PolyLengthHead,
    PolyLengthOutput,
    PolyLocationOutput,
)
from holypoly.training.losses import PolyAuxiliaryLoss, PolyLossWeights


def test_opposing_branch_shifts_preserve_loss_but_change_decoded_length():
    """Use production loss/decoder; no real encoder, training loop, data, or GPU."""
    criterion = PolyAuxiliaryLoss(
        PolyLossWeights(lambda_location=0, lambda_status=1, length_loss="huber")
    )
    average = torch.tensor([[5.0, 0.0, -5.0]])
    shift = torch.tensor([[-10.0, 10.0, 0.0]])
    padding = torch.zeros(1, 2, dtype=torch.bool)
    losses, decoded = [], []
    for offset in (torch.zeros_like(shift), shift):
        length_logits = average + offset
        location_logits = average - offset
        length = torch.tensor([20.0])
        gated = PolyLengthHead.decode_lengths(length, length_logits)
        output = PolyAuxiliaryOutput(
            torch.zeros(1, 2, 4),
            padding,
            PolyLocationOutput(torch.zeros(1, 2, 3), location_logits, padding),
            PolyLengthOutput(length, length_logits, gated),
        )
        losses.append(
            criterion(
                output,
                torch.full((1, 2), -100),
                torch.tensor([20.0]),
                torch.tensor([0]),
            )["total_loss"]
        )
        decoded.append(gated.item())
    torch.testing.assert_close(losses[0], losses[1])
    assert decoded == [20.0, 0.0]

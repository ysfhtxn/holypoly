"""Synthetic-only checks; no external reads, models or GPUs are loaded."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
import torch
from experiment import (
    BIN_SAMPLES,
    ROOT,
    RegionHead,
    bin_features,
    collate,
    extract_features,
    longest_interval,
    masking_windows,
    output_path,
    select_cohort,
    tile_starts,
    weak_loss,
)
from torch import nn


def _manifest(path: Path, *, duplicate: bool = False, bad_status: bool = False) -> None:
    """Write synthetic metadata with deliberately unusable boundary fields."""
    rows = []
    for split in ("train", "validation", "test"):
        for length in (0, 20, 150):
            for number in range(4):
                rows.append(
                    {
                        "read_id": f"synthetic-{split}-{length}-{number}",
                        "split": split,
                        "true_length_nt": length,
                        "label_status": "zero_nt" if length == 0 else "poly_present",
                        "poly_type": "none" if length == 0 else "polyA",
                        "label_source": "synthetic_construct_nominal",
                        "pod5_path": "fake.pod5",
                        "raw_signal_length": 601,
                        "poly_start_sample": "DO_NOT_USE",
                        "poly_end_sample": "DO_NOT_USE",
                        "chunk_start_sample": "DO_NOT_USE",
                    }
                )
    if duplicate:
        rows[12]["read_id"] = rows[0]["read_id"]
    if bad_status:
        rows[0]["label_status"] = "failure"
    with path.open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def test_selection_preserves_splits_and_never_uses_boundaries(tmp_path: Path) -> None:
    path = tmp_path / "manifest.tsv"
    _manifest(path)
    rows = select_cohort(path, 2, 1, 123)
    assert len(rows) == 9
    assert {row["split"] for row in rows} == {"train", "validation"}
    assert all("poly_start_sample" not in row for row in rows)
    assert rows == select_cohort(path, 2, 1, 123)
    with pytest.raises(ValueError, match="insufficient"):
        select_cohort(path, 5, 1, 123)


@pytest.mark.parametrize("duplicate,bad_status", [(True, False), (False, True)])
def test_invalid_metadata_aborts(
    tmp_path: Path, duplicate: bool, bad_status: bool
) -> None:
    path = tmp_path / "manifest.tsv"
    _manifest(path, duplicate=duplicate, bad_status=bad_status)
    with pytest.raises(ValueError):
        select_cohort(path, 1, 1, 123)


@pytest.mark.parametrize("length", [1, 47, 48, 49, 6000, 12000, 12001, 35464])
@pytest.mark.parametrize("offset", [0, 3000])
def test_tiles_cover_every_sample(length: int, offset: int) -> None:
    coverage = torch.zeros(length, dtype=torch.bool)
    for start in tile_starts(length, offset=offset):
        assert start % 6 == 0
        coverage[start : start + 12000] = True
    assert coverage.all()


def test_raw_widths_and_coordinate_decoding() -> None:
    features, widths = bin_features(torch.ones(17, 3), 101)
    assert features.shape == (3, 3)
    assert widths.tolist() == [48, 48, 5]
    assert longest_interval(torch.tensor([0.1, 0.8, 0.9]), widths) == (48, 101)
    assert longest_interval(torch.zeros(3), widths) == (None, None)
    with pytest.raises(ValueError, match="stride"):
        bin_features(torch.ones(18, 3), 101)


@pytest.mark.parametrize("gated", [False, True])
def test_padding_does_not_change_length_status_or_loss(gated: bool) -> None:
    torch.manual_seed(1)
    head = RegionHead(4, gated=gated)
    features = torch.randn(2, 5, 4)
    widths = torch.tensor([[48.0] * 5, [48.0, 17.0, 0.0, 0.0, 0.0]])
    mask = widths == 0
    result = head(features, widths, mask)
    changed = features.clone()
    changed[mask] = 100000
    alternate = head(changed, widths, mask)
    for key in result:
        torch.testing.assert_close(result[key], alternate[key])
    losses = weak_loss(
        result, torch.tensor([150.0, 0.0]), widths, mask, gated=gated, pos_weight=1
    )
    assert all(torch.isfinite(value) for value in losses.values())
    losses["total"].backward()
    assert head.log_rate.grad.abs() > 0
    assert head.projection[1].weight.grad.abs().sum() > 0


def test_state_dict_roundtrip_is_exact() -> None:
    torch.manual_seed(8)
    head = RegionHead(3, gated=True)
    restored = RegionHead(3, gated=True)
    restored.load_state_dict(head.state_dict())
    x, w = torch.randn(1, 7, 3), torch.ones(1, 7) * 48
    for key, value in head(x, w, w == 0).items():
        torch.testing.assert_close(value, restored(x, w, w == 0)[key], rtol=0, atol=0)


def test_bounded_gate_has_a_duration_ceiling_unlike_softplus_control() -> None:
    """Document the prototype's ceiling so long-read bias is not blamed on labels."""
    features = torch.zeros(1, 10, 3)
    widths = torch.full((1, 10), 48.0)
    for gated in (False, True):
        head = RegionHead(3, gated=gated)
        with torch.no_grad():
            for parameter in head.projection.parameters():
                parameter.zero_()
            head.projection[-1].bias.fill_(10)
        result = head(features, widths, widths == 0)
        cap = torch.nn.functional.softplus(head.log_rate) * widths.sum() / 48
        if gated:
            assert result["length"].item() <= cap.item()
        else:
            assert result["length"].item() > cap.item()


def test_mask_controls_have_same_raw_width_and_do_not_overlap() -> None:
    gate = torch.zeros(137)
    gate[60:94] = 1
    widths = torch.full((137,), float(BIN_SAMPLES))
    widths[-1] = 3
    strongest, controls = masking_windows(gate, widths, 10)
    assert len(controls) == 3
    assert (strongest, controls) == masking_windows(gate, widths, 10)
    for start, end in controls:
        assert end - start == strongest[1] - strongest[0]
        assert end <= strongest[0] or start >= strongest[1]


def test_outputs_cannot_escape_or_be_written_to_raw_paths() -> None:
    assert output_path(ROOT / "outputs" / "synthetic") == ROOT / "outputs" / "synthetic"
    with pytest.raises(ValueError, match="outputs"):
        output_path(ROOT / ".." / "elsewhere")


class _SyntheticConv(nn.Module):
    """Provide B,T,C at stride six without loading Bonito."""

    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.avg_pool1d(signal, 6, 6).transpose(1, 2)


class _SyntheticEncoder(nn.Module):
    """Test only stitching and binning, with no learned parameters."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = _SyntheticConv()
        self.transformer_encoder = nn.Identity()
        self.upsample = nn.Identity()


def test_full_signal_extraction_and_synthetic_backward() -> None:
    torch.manual_seed(5)
    signal = torch.sin(torch.arange(25001) / 100)
    encoder = _SyntheticEncoder()
    features, widths = extract_features(encoder, signal, torch.device("cpu"))
    shifted, alternate_widths = extract_features(
        encoder, signal, torch.device("cpu"), offset=3000
    )
    torch.testing.assert_close(features, shifted)
    torch.testing.assert_close(widths, alternate_widths)
    assert int(widths.sum()) == len(signal)
    item = {"features": features, "widths": widths, "training_length_nt": 20.0}
    x, w, m, y = collate([item], torch.device("cpu"))
    head = RegionHead(features.shape[1], gated=True)
    optimizer = torch.optim.Adam(head.parameters(), lr=0.01)
    before = head.log_rate.detach().clone()
    for _ in range(3):
        optimizer.zero_grad()
        loss = weak_loss(head(x, w, m), y, w, m, gated=True, pos_weight=1)["total"]
        loss.backward()
        optimizer.step()
    assert torch.isfinite(loss)
    assert not torch.equal(head.log_rate.detach(), before)

"""Unit tests for SpectralSpoofCNN branches and masked temporal attention."""
from __future__ import annotations

import pytest
import torch

from backend.model import SpectralSpoofCNN


@pytest.mark.parametrize("mode", ["mel", "lfcc", "fusion"])
def test_model_modes_produce_batch_logits(mode: str):
    model = SpectralSpoofCNN(mode).eval()
    mel = torch.randn(2, 1, 80, 100)
    lfcc = torch.randn(2, 1, 60, 100)
    lengths = torch.tensor([64, 100])

    out = model(mel, lfcc, lengths)
    assert out.shape == (2,)
    assert torch.isfinite(out).all()


def test_masked_attention_ignores_padded_tail():
    torch.manual_seed(0)
    model = SpectralSpoofCNN("mel").eval()
    mel_base = torch.randn(1, 1, 80, 96)
    mel_noisy_pad = mel_base.clone()
    # Frames after valid_frames=40 (well past Conv/Pool receptive boundary at 32) should not alter output.
    mel_noisy_pad[:, :, :, 40:] = 999.0
    lfcc = torch.zeros(1, 1, 60, 96)
    lengths = torch.tensor([32])

    with torch.inference_mode():
        y1 = model(mel_base, lfcc, lengths)
        y2 = model(mel_noisy_pad, lfcc, lengths)

    assert torch.allclose(y1, y2, atol=1e-6)


def test_unsupported_mode_raises():
    with pytest.raises(ValueError, match="Unsupported model mode"):
        SpectralSpoofCNN("invalid")

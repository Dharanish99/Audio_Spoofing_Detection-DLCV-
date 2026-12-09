"""Shared pytest fixtures and synthetic audio helpers."""
from __future__ import annotations

import io
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from backend.audio import LFCC_COEFFS, MEL_BANDS
import backend.main as main_module
from backend.model import SpectralSpoofCNN


def make_audio_bytes(
    wave: np.ndarray,
    sr: int = 16_000,
    fmt: str = "WAV",
) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.asarray(wave, dtype=np.float32), sr, format=fmt)
    return buf.getvalue()


def make_sine_wave(
    seconds: float = 1.0,
    freq: float = 220.0,
    amp: float = 0.2,
    sr: int = 16_000,
) -> np.ndarray:
    t = np.linspace(0.0, seconds, int(seconds * sr), endpoint=False, dtype=np.float32)
    return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def write_synthetic_checkpoint(path: Path, mode: str = "mel") -> Path:
    torch.manual_seed(7)
    model = SpectralSpoofCNN(mode)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "mode": mode,
            "mel_mean": torch.zeros(MEL_BANDS),
            "mel_std": torch.ones(MEL_BANDS),
            "lfcc_mean": torch.zeros(LFCC_COEFFS * 3),
            "lfcc_std": torch.ones(LFCC_COEFFS * 3),
            "threshold": 0.5,
            "review_low": 0.25,
            "review_high": 0.75,
            "seed": 7,
            "provenance": "Synthetic pytest checkpoint",
        },
        path,
    )
    return path


@pytest.fixture()
def restore_backend_state():
    """Preserve environment variables and module checkpoint state across tests."""
    prev_ckpt = os.environ.get("VOCALIS_CHECKPOINT")
    prev_limit = os.environ.get("VOCALIS_MAX_UPLOAD_MB")
    yield
    if prev_ckpt is None:
        os.environ.pop("VOCALIS_CHECKPOINT", None)
    else:
        os.environ["VOCALIS_CHECKPOINT"] = prev_ckpt
    if prev_limit is None:
        os.environ.pop("VOCALIS_MAX_UPLOAD_MB", None)
    else:
        os.environ["VOCALIS_MAX_UPLOAD_MB"] = prev_limit
    main_module.load_checkpoint()

"""Unit tests for deterministic audio ingestion and spectral feature extraction."""
from __future__ import annotations

import io

import numpy as np
import pytest
import soundfile as sf
import torch

from backend.audio import (
    LFCC_COEFFS,
    MEL_BANDS,
    SR,
    deterministic_windows,
    extract_features,
    load_audio,
)
from tests.conftest import make_audio_bytes, make_sine_wave


def test_load_audio_resamples_and_accepts_flac():
    wave = make_sine_wave(seconds=1.0, sr=22_050)
    raw_bytes = make_audio_bytes(wave, sr=22_050, fmt="FLAC")
    record = load_audio(io.BytesIO(raw_bytes))

    assert record.waveform.ndim == 1
    assert record.waveform.dtype == torch.float32
    assert abs(record.waveform.numel() - SR) <= 10
    assert record.quality["sample_rate_original"] == 22_050
    assert record.quality["channels_original"] == 1
    assert record.quality["usable"] is True
    assert record.quality["warnings"] == []


def test_load_audio_detects_out_of_phase_stereo_cancellation():
    mono = make_sine_wave(seconds=0.8, amp=0.3, sr=SR)
    stereo = np.stack([mono, -mono], axis=1)
    record = load_audio(io.BytesIO(make_audio_bytes(stereo, sr=SR)))

    assert record.quality["channels_original"] == 2
    assert record.quality["usable"] is True
    assert any("out of phase" in w.lower() for w in record.quality["warnings"])
    assert record.waveform.abs().max().item() > 0.1


def test_load_audio_flags_quality_warnings_and_silence():
    silent = np.zeros(int(0.5 * SR), dtype=np.float32)
    silent_record = load_audio(io.BytesIO(make_audio_bytes(silent, sr=SR)))
    assert silent_record.quality["usable"] is False
    assert any("silence" in w.lower() for w in silent_record.quality["warnings"])

    narrowband = make_sine_wave(seconds=0.6, amp=0.2, sr=8_000)
    narrow_record = load_audio(io.BytesIO(make_audio_bytes(narrowband, sr=8_000)))
    assert narrow_record.quality["usable"] is True
    assert any("narrow-band" in w.lower() for w in narrow_record.quality["warnings"])

    clipped = np.ones(int(0.5 * SR), dtype=np.float32)
    clipped_record = load_audio(io.BytesIO(make_audio_bytes(clipped, sr=SR)))
    assert any("clipping" in w.lower() for w in clipped_record.quality["warnings"])


def test_load_audio_rejects_empty_and_overlong_files():
    empty_buf = io.BytesIO()
    sf.write(empty_buf, np.zeros((0, 1), dtype=np.float32), SR, format="WAV")
    empty_buf.seek(0)
    with pytest.raises(ValueError, match="empty"):
        load_audio(empty_buf)

    overlong = make_sine_wave(seconds=2.5, sr=SR)
    with pytest.raises(ValueError, match="longer"):
        load_audio(io.BytesIO(make_audio_bytes(overlong, sr=SR)), max_seconds=2.0)


def test_extract_features_shapes_and_deterministic_cache():
    wave = torch.from_numpy(make_sine_wave(seconds=1.0, sr=SR))
    mel1, lfcc1 = extract_features(wave)
    mel2, lfcc2 = extract_features(wave)

    assert mel1.shape[0] == MEL_BANDS
    assert lfcc1.shape[0] == LFCC_COEFFS * 3
    assert mel1.shape[1] == lfcc1.shape[1]
    assert torch.isfinite(mel1).all()
    assert torch.isfinite(lfcc1).all()
    assert torch.equal(mel1, mel2)
    assert torch.equal(lfcc1, lfcc2)


def test_deterministic_windows_covers_tail():
    short = torch.zeros(SR * 2)
    assert len(deterministic_windows(short)) == 1

    long_wave = torch.arange(SR * 5, dtype=torch.float32)
    windows = deterministic_windows(long_wave, seconds=4.0, overlap=2.0)
    assert len(windows) == 2
    assert all(w.numel() == SR * 4 for w in windows)
    assert torch.equal(windows[-1], long_wave[-SR * 4 :])

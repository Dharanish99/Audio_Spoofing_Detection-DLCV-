"""Deterministic audio preparation and spectral feature extraction."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import math

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF

SR = 16_000
FRAME = 400
HOP = 160
FFT = 512
MEL_BANDS = 80
LFCC_FILTERS = 60
LFCC_COEFFS = 20


@dataclass
class AudioRecord:
    waveform: torch.Tensor
    quality: dict


def load_audio(source, max_seconds: float = 180.0) -> AudioRecord:
    """Decode WAV/FLAC, inspect channels, downmix safely, resample once."""
    raw, rate = sf.read(source, dtype="float32", always_2d=True)
    if raw.size == 0 or rate <= 0:
        raise ValueError("The audio file is empty or has an invalid sample rate.")
    if len(raw) / rate > max_seconds:
        raise ValueError(f"Audio is longer than the {int(max_seconds)} second limit.")
    if not np.isfinite(raw).all():
        raise ValueError("Audio contains non-finite samples.")
    digest = hashlib.sha256(np.ascontiguousarray(raw).tobytes()).hexdigest()
    peak = float(np.max(np.abs(raw)))
    rms = float(np.sqrt(np.mean(raw ** 2)))
    clipping = float(np.mean(np.abs(raw) >= 0.999))
    warnings = []
    if rms < 1e-4:
        warnings.append("Very low level or silence")
    if clipping > 0.01:
        warnings.append("Clipping detected")
    if rate <= 8_000:
        warnings.append("Narrow-band source rate; resampling cannot restore missing high frequencies")

    channels = torch.from_numpy(raw.T.copy())
    mono = channels.mean(dim=0)
    per_channel_rms = channels.square().mean(dim=1).sqrt()
    if channels.shape[0] > 1 and mono.square().mean().sqrt() < per_channel_rms.max() * 0.25:
        mono = channels[per_channel_rms.argmax()]
        warnings.append("Channels were out of phase; selected the strongest channel")
    if rate != SR:
        mono = AF.resample(mono, rate, SR)
    duration = mono.numel() / SR
    if duration < 0.5:
        warnings.append("Very short recording; evidence may be insufficient")
    if rms < 1e-4 or duration < 0.25:
        warnings.append("Insufficient signal for reliable screening")
    quality = {
        "sample_rate_original": int(rate), "channels_original": int(raw.shape[1]),
        "duration_seconds": round(float(duration), 3), "peak_level": round(peak, 5),
        "rms_level": round(rms, 5), "clipped_fraction": round(clipping, 5),
        "sha256": digest, "warnings": warnings,
        "usable": bool(rms >= 1e-4 and duration >= 0.25),
    }
    return AudioRecord(mono.float().contiguous(), quality)


@lru_cache(maxsize=8)
def _hann_window(device_key: str, dtype_str: str) -> torch.Tensor:
    dtype = getattr(torch, dtype_str.split(".")[-1])
    return torch.hann_window(FRAME, periodic=True, device=torch.device(device_key), dtype=dtype)


def framed_power(wave: torch.Tensor) -> torch.Tensor:
    """400 sample Hann frames, 160 hop, right-pad each frame to a 512 FFT."""
    x = wave.float().flatten()
    if x.numel() < FRAME:
        x = torch.nn.functional.pad(x, (0, FRAME - x.numel()))
    frames = x.unfold(0, FRAME, HOP)
    window = _hann_window(str(x.device), str(x.dtype))
    spec = torch.fft.rfft(frames * window, n=FFT, dim=-1)
    # Frames x frequency bins, matching the filter-bank matrix multiplication below.
    return spec.abs().square().contiguous()


@lru_cache(maxsize=8)
def _mel_bank_cached(device_key: str) -> torch.Tensor:
    return AF.melscale_fbanks(
        FFT // 2 + 1,
        f_min=0.0,
        f_max=SR / 2,
        n_mels=MEL_BANDS,
        sample_rate=SR,
        norm="slaney",
        mel_scale="slaney",
    ).to(torch.device(device_key))


def _mel_bank(device) -> torch.Tensor:
    return _mel_bank_cached(str(device))


@lru_cache(maxsize=8)
def _linear_triangles_cached(device_key: str) -> torch.Tensor:
    dev = torch.device(device_key)
    bins = torch.linspace(0, SR / 2, FFT // 2 + 1, device=dev)
    centers = torch.linspace(0, SR / 2, LFCC_FILTERS + 2, device=dev)
    bank = []
    for i in range(1, LFCC_FILTERS + 1):
        left, center, right = centers[i - 1], centers[i], centers[i + 1]
        bank.append(torch.minimum((bins - left) / (center - left + 1e-12), (right - bins) / (right - center + 1e-12)).clamp_min(0))
    return torch.stack(bank, dim=1)


def _linear_triangles(device) -> torch.Tensor:
    return _linear_triangles_cached(str(device))


@lru_cache(maxsize=8)
def _dct_matrix_cached(device_key: str, dtype_str: str) -> torch.Tensor:
    dev = torch.device(device_key)
    dtype = getattr(torch, dtype_str.split(".")[-1])
    dct = torch.empty(LFCC_FILTERS, LFCC_COEFFS, device=dev, dtype=dtype)
    n = torch.arange(LFCC_FILTERS, device=dev, dtype=dtype)[:, None]
    k = torch.arange(LFCC_COEFFS, device=dev, dtype=dtype)[None, :]
    dct[:] = torch.cos(math.pi / LFCC_FILTERS * (n + 0.5) * k)
    dct[:, 0] *= math.sqrt(1.0 / LFCC_FILTERS)
    dct[:, 1:] *= math.sqrt(2.0 / LFCC_FILTERS)
    return dct


def _delta(x: torch.Tensor) -> torch.Tensor:
    padded = torch.nn.functional.pad(x[None], (2, 2), mode="replicate")[0]
    return (2 * (padded[:, 4:] - padded[:, :-4]) + (padded[:, 3:-1] - padded[:, 1:-3])) / 10.0


def extract_features(wave: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    power = framed_power(wave)
    mel = torch.log((power @ _mel_bank(power.device)).clamp_min(1e-10)).transpose(0, 1)
    linear_log = torch.log((power @ _linear_triangles(power.device)).clamp_min(1e-10))
    dct = _dct_matrix_cached(str(power.device), str(power.dtype))
    static = (linear_log @ dct).transpose(0, 1)
    lfcc = torch.cat((static, _delta(static), _delta(_delta(static))), dim=0)
    return mel.float(), lfcc.float()


def deterministic_windows(wave: torch.Tensor, seconds: float = 4.0, overlap: float = 2.0):
    win = int(seconds * SR)
    if wave.numel() <= win:
        return [wave]
    step = int((seconds - overlap) * SR)
    starts = list(range(0, wave.numel() - win + 1, step))
    last = wave.numel() - win
    if starts[-1] != last:
        starts.append(last)
    return [wave[s:s + win] for s in starts]


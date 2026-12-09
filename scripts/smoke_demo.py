"""Self-contained smoke verification using synthetic audio and checkpoint."""
from __future__ import annotations

import argparse
import io
import json
import os
import tempfile
from pathlib import Path
import sys

import numpy as np
import soundfile as sf
import torch
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.audio import LFCC_COEFFS, MEL_BANDS  # noqa: E402
from backend.main import app, load_checkpoint  # noqa: E402
from backend.model import SpectralSpoofCNN  # noqa: E402


def _make_wav_bytes(seconds: float = 1.2, freq: float = 220.0, amp: float = 0.2, sr: int = 16_000) -> bytes:
    t = np.linspace(0.0, seconds, int(seconds * sr), endpoint=False, dtype=np.float32)
    wave = amp * (np.sin(2.0 * np.pi * freq * t) + 0.35 * np.sin(2.0 * np.pi * (2.0 * freq) * t))
    buf = io.BytesIO()
    sf.write(buf, wave.astype(np.float32), sr, format="WAV")
    return buf.getvalue()


def _create_synthetic_checkpoint(path: Path) -> None:
    torch.manual_seed(42)
    model = SpectralSpoofCNN("mel")
    torch.save(
        {
            "state_dict": model.state_dict(),
            "mode": "mel",
            "mel_mean": torch.zeros(MEL_BANDS),
            "mel_std": torch.ones(MEL_BANDS),
            "lfcc_mean": torch.zeros(LFCC_COEFFS * 3),
            "lfcc_std": torch.ones(LFCC_COEFFS * 3),
            "threshold": 0.5,
            "review_low": 0.25,
            "review_high": 0.75,
            "seed": 42,
            "provenance": "Synthetic smoke checkpoint (not trained on speech data)",
        },
        path,
    )


def run_smoke(force_synthetic: bool = False) -> dict:
    default_ckpt = ROOT / "artifacts" / "spoofguard_mel.pt"
    env_ckpt = os.environ.get("VOCALIS_CHECKPOINT", "").strip()

    with tempfile.TemporaryDirectory() as tmp:
        if force_synthetic or (not env_ckpt and not default_ckpt.exists()):
            ckpt_path = Path(tmp) / "synthetic_mel.pt"
            _create_synthetic_checkpoint(ckpt_path)
            os.environ["VOCALIS_CHECKPOINT"] = str(ckpt_path)
            checkpoint_source = "synthetic"
        else:
            checkpoint_source = env_ckpt or str(default_ckpt.relative_to(ROOT))

        with TestClient(app) as client:
            home_resp = client.get("/")
            status_resp = client.get("/api/status")
            sample_resp = client.post(
                "/api/analyze",
                files={"file": ("synthetic_tone.wav", _make_wav_bytes(), "audio/wav")},
            )
            silent_resp = client.post(
                "/api/analyze",
                files={"file": ("synthetic_silence.wav", _make_wav_bytes(seconds=0.1, amp=0.0), "audio/wav")},
            )

        assert home_resp.status_code == 200, f"GET / failed: {home_resp.status_code}"
        assert status_resp.status_code == 200, f"GET /api/status failed: {status_resp.status_code}"
        assert status_resp.json()["model_ready"] is True, f"Model not ready: {status_resp.json()}"
        assert sample_resp.status_code == 200, f"POST /api/analyze (sample) failed: {sample_resp.text}"
        assert silent_resp.status_code == 200, f"POST /api/analyze (silent) failed: {silent_resp.text}"
        assert silent_resp.json()["status"] == "insufficient_evidence"

        return {
            "checkpoint_source": checkpoint_source,
            "status": status_resp.json(),
            "sample_analysis": sample_resp.json(),
            "silent_analysis": silent_resp.json(),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run a local end-to-end Vocalis API smoke test.")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Force a temporary synthetic checkpoint even if artifacts/spoofguard_mel.pt exists.",
    )
    args = parser.parse_args()
    prev_env = os.environ.get("VOCALIS_CHECKPOINT")
    try:
        summary = run_smoke(force_synthetic=args.synthetic)
        print(json.dumps(summary, indent=2))
    finally:
        if prev_env is None:
            os.environ.pop("VOCALIS_CHECKPOINT", None)
        else:
            os.environ["VOCALIS_CHECKPOINT"] = prev_env
        load_checkpoint()

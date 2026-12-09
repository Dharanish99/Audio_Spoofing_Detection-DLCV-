"""Integration tests for FastAPI endpoints and error handling."""
from __future__ import annotations

import os

from fastapi.testclient import TestClient

from backend.audio import SR
from backend.main import app
from tests.conftest import make_audio_bytes, make_sine_wave, write_synthetic_checkpoint


def test_home_and_missing_checkpoint_status(tmp_path, restore_backend_state):
    os.environ["VOCALIS_CHECKPOINT"] = str(tmp_path / "does_not_exist.pt")
    with TestClient(app) as client:
        home = client.get("/")
        assert home.status_code == 200
        assert "Vocalis" in home.text

        status = client.get("/api/status")
        assert status.status_code == 200
        body = status.json()
        assert body["model_ready"] is False
        assert body["threshold"] is None

        resp = client.post(
            "/api/analyze",
            files={"file": ("sample.wav", make_audio_bytes(make_sine_wave()), "audio/wav")},
        )
        assert resp.status_code == 503


def test_corrupt_checkpoint_fails_safely(tmp_path, restore_backend_state):
    bad_ckpt = tmp_path / "corrupt.pt"
    bad_ckpt.write_bytes(b"not a valid torch checkpoint")
    os.environ["VOCALIS_CHECKPOINT"] = str(bad_ckpt)

    with TestClient(app) as client:
        status = client.get("/api/status")
        assert status.status_code == 200
        body = status.json()
        assert body["model_ready"] is False
        assert "corrupt.pt" in body["provenance"]


def test_analyze_valid_wav_flac_and_edge_cases(tmp_path, restore_backend_state):
    ckpt = write_synthetic_checkpoint(tmp_path / "mel.pt", mode="mel")
    os.environ["VOCALIS_CHECKPOINT"] = str(ckpt)

    with TestClient(app) as client:
        status = client.get("/api/status")
        assert status.status_code == 200
        assert status.json()["model_ready"] is True
        assert status.json()["model_name"] == "Log-Mel CNN baseline"

        wav_bytes = make_audio_bytes(make_sine_wave(seconds=1.2, sr=SR), sr=SR, fmt="WAV")
        r_wav = client.post("/api/analyze", files={"file": ("clip.wav", wav_bytes, "audio/wav")})
        assert r_wav.status_code == 200
        payload = r_wav.json()
        assert payload["status"] in {"likely_bonafide", "likely_spoof", "review"}
        assert payload["score_is_calibrated_probability"] is False
        assert len(payload["segments"]) == 1
        assert payload["quality"]["usable"] is True

        flac_bytes = make_audio_bytes(make_sine_wave(seconds=1.2, sr=SR), sr=SR, fmt="FLAC")
        r_flac = client.post("/api/analyze", files={"file": ("clip.flac", flac_bytes, "audio/flac")})
        assert r_flac.status_code == 200

        short_silent = make_audio_bytes(make_sine_wave(seconds=0.1, amp=0.0, sr=SR), sr=SR, fmt="WAV")
        r_short = client.post("/api/analyze", files={"file": ("short.wav", short_silent, "audio/wav")})
        assert r_short.status_code == 200
        short_body = r_short.json()
        assert short_body["status"] == "insufficient_evidence"
        assert short_body["segments"] == []
        assert "notice" in short_body

        r_bad_ext = client.post("/api/analyze", files={"file": ("clip.mp3", b"123", "audio/mpeg")})
        assert r_bad_ext.status_code == 415

        r_bad_wav = client.post("/api/analyze", files={"file": ("broken.wav", b"not-wav", "audio/wav")})
        assert r_bad_wav.status_code == 400


def test_analyze_upload_size_limit(tmp_path, restore_backend_state):
    ckpt = write_synthetic_checkpoint(tmp_path / "mel.pt", mode="mel")
    os.environ["VOCALIS_CHECKPOINT"] = str(ckpt)
    os.environ["VOCALIS_MAX_UPLOAD_MB"] = "1"

    oversized = b"0" * (1024 * 1024 + 128)
    with TestClient(app) as client:
        resp = client.post("/api/analyze", files={"file": ("huge.wav", oversized, "audio/wav")})
        assert resp.status_code == 413

"""Local FastAPI application for offline file-based spoof screening."""
from __future__ import annotations

from contextlib import asynccontextmanager
import io
import logging
import os
from pathlib import Path

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .audio import deterministic_windows, extract_features, load_audio
from .model import SpectralSpoofCNN

BASE = Path(__file__).resolve().parent.parent
FRONTEND = BASE / "frontend"
CHECKPOINT = BASE / "artifacts" / "spoofguard_mel.pt"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SCREENING_NOTICE = (
    "Acoustic screening only. This score does not prove identity, consent, "
    "liveness, intent, or truth. Segment scores do not localize edits."
)

model = None
norm = None
threshold = 0.5
review_low = 0.5
review_high = 0.5
provenance = "No trained checkpoint is installed."


def _model_display_name(mode: str) -> str:
    return {
        "fusion": "Dual-view log-Mel + LFCC CNN",
        "mel": "Log-Mel CNN baseline",
        "lfcc": "LFCC CNN baseline",
    }.get(mode, "Spectral CNN")


def _resolve_checkpoint_path() -> Path:
    configured = os.environ.get("VOCALIS_CHECKPOINT", "").strip()
    if not configured:
        return CHECKPOINT
    candidate = Path(configured)
    if candidate.is_absolute() or candidate.exists():
        return candidate
    return BASE / candidate


def _max_upload_mb() -> int:
    raw = os.environ.get("VOCALIS_MAX_UPLOAD_MB", "80").strip()
    try:
        value = int(raw)
        return value if value > 0 else 80
    except ValueError:
        return 80


def load_checkpoint(checkpoint_path: Path | None = None):
    """Load the configured PyTorch screening checkpoint into module state."""
    global model, norm, threshold, review_low, review_high, provenance
    model = None
    norm = None
    threshold = 0.5
    review_low = 0.5
    review_high = 0.5
    provenance = "No trained checkpoint is installed."

    target = checkpoint_path or _resolve_checkpoint_path()
    if not target.exists():
        return
    try:
        checkpoint = torch.load(target, map_location="cpu", weights_only=False)
        loaded = SpectralSpoofCNN(checkpoint.get("mode", "fusion"))
        loaded.load_state_dict(checkpoint["state_dict"])
        loaded.to(DEVICE).eval()
        loaded_norm = tuple(
            checkpoint[k].to(DEVICE) for k in ("mel_mean", "mel_std", "lfcc_mean", "lfcc_std")
        )
    except Exception:
        logging.exception("Failed to load checkpoint from %s", target)
        provenance = f"Checkpoint could not be loaded ({target.name})."
        return

    model = loaded
    norm = loaded_norm
    threshold = float(checkpoint.get("threshold", 0.5))
    review_low = float(checkpoint.get("review_low", threshold))
    review_high = float(checkpoint.get("review_high", threshold))
    provenance = checkpoint.get("provenance", "Checkpoint provenance not recorded.")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_checkpoint()
    yield


app = FastAPI(title="Vocalis — Audio Spoofing Detection", version="0.1.0", lifespan=lifespan)
cors_origins = [origin.strip() for origin in os.environ.get("VOCALIS_CORS_ORIGINS", "").split(",") if origin.strip()]
if cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )
app.mount("/static", StaticFiles(directory=FRONTEND), name="static")


@app.get("/")
def home():
    return FileResponse(FRONTEND / "index.html")


@app.get("/api/status")
def status():
    name = _model_display_name(getattr(model, "mode", "fusion"))
    return {
        "model_ready": model is not None,
        "device": str(DEVICE),
        "model_name": name,
        "provenance": provenance,
        "threshold": threshold if model else None,
        "message": (
            "Model ready for screening"
            if model
            else "Training required: no trained checkpoint is installed at artifacts/spoofguard_mel.pt."
        ),
    }


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(503, "No trained model is installed. Follow the training steps in README.md.")
    name = (file.filename or "audio").lower()
    if Path(name).suffix not in {".wav", ".flac"}:
        raise HTTPException(415, "Upload a WAV or FLAC file.")
    max_mb = _max_upload_mb()
    max_bytes = max_mb * 1024 * 1024
    payload = await file.read(max_bytes + 1)
    if len(payload) > max_bytes:
        raise HTTPException(413, f"File exceeds the {max_mb} MB upload limit.")
    try:
        record = load_audio(io.BytesIO(payload))
    except Exception as exc:
        raise HTTPException(400, f"Could not decode audio: {exc}") from exc
    model_name = _model_display_name(model.mode)
    if not record.quality["usable"]:
        return {
            "status": "insufficient_evidence",
            "quality": record.quality,
            "segments": [],
            "model": model_name,
            "device": str(DEVICE),
            "provenance": provenance,
            "notice": SCREENING_NOTICE,
        }
    logits, segment_scores = [], []
    with torch.inference_mode():
        for wave in deterministic_windows(record.waveform):
            mel, lfcc = extract_features(wave)
            # Features are [bins, frames]; checkpoint statistics are [bins].
            # Keeping the stats 2D avoids broadcasting an extra batch/channel axis.
            mel = (mel.to(DEVICE) - norm[0].reshape(-1, 1)) / norm[1].reshape(-1, 1)
            lfcc = (lfcc.to(DEVICE) - norm[2].reshape(-1, 1)) / norm[3].reshape(-1, 1)
            length = torch.tensor([mel.shape[-1]], device=DEVICE)
            try:
                score = model(mel[None, None], lfcc[None, None], length)
            except Exception as exc:
                logging.exception("Audio inference failed")
                raise HTTPException(500, "Audio analysis failed. Check the local server log for details.") from exc
            logits.append(float(score.item()))
            segment_scores.append(round(float(torch.sigmoid(score).item()), 4))
    score = float(torch.sigmoid(torch.tensor(sum(logits) / len(logits))).item())
    if record.quality["warnings"] or review_low <= score <= review_high:
        result = "review"
    elif score > review_high:
        result = "likely_bonafide"
    else:
        result = "likely_spoof"
    return {
        "status": result,
        "score_bonafide": round(score, 4),
        "score_is_calibrated_probability": False,
        "threshold_bonafide": round(threshold, 4),
        "review_band": [round(review_low, 4), round(review_high, 4)],
        "segments": segment_scores,
        "quality": record.quality,
        "model": model_name,
        "device": str(DEVICE),
        "provenance": provenance,
        "notice": SCREENING_NOTICE,
    }


# Build plan and implementation choices

## Product

**Vocalis** is a local file-based countermeasure for authorized speech recordings. It provides a screening score, input-quality flags and a review state. It does not identify a speaker or certify authenticity, consent, liveness, intent or truth. Replay detection, calls, streaming, tamper localization and cloud processing are outside this build.

## Decisions

- **Benchmark:** ASVspoof 2019 Logical Access, following the brief's official train/development/evaluation split. The evaluation partition is not used for model or threshold selection.
- **Input:** WAV/FLAC, decoded to float mono; a strongly cancelling multichannel mix falls back to the highest-energy channel. Resample once to 16 kHz.
- **Features:** 25 ms Hann frames, 10 ms hop, 512 point real FFT; Slaney Mel power log bands (80); 60 linear triangular filters, orthonormal DCT-II, first 20 coefficients plus two-frame delta and delta-delta (60 total).
- **Candidate models:** compact 16/32/64 channel CNN branches with temporal attention, using log-Mel, LFCC, or both. Label 1 is bona fide. The app uses the log-Mel-only candidate because it beat fusion on the three paired MLAAD-tiny German holdout seeds; BCE-with-logits and AdamW use the brief's starting values.
- **Selection:** EER and binary threshold are computed on development data. Early stopping chooses the checkpoint from development EER. The review band comes from development spoof/bona fide score tails and the sigmoid output remains labeled uncalibrated.
- **Stack:** Python, PyTorch/torchaudio, FastAPI and static HTML/CSS/JavaScript. Analysis is local; the web UI has no account, network API or persistence layer.
- **Hardware:** NVIDIA RTX 3050 Laptop GPU with 4 GB VRAM was detected on this system. Batch size 12 is the starting point, not a measured safe maximum; lower it if CUDA runs out of memory.

## Completion boundary

The app, inference API, feature pipeline and dual-view CNN are implemented. Three matched seeds have been trained for fusion and log-Mel-only CNNs on MLAAD-tiny, with one LFCC-only comparison. Log-Mel was better on the German holdout for each paired seed, so the app uses that simpler branch. Results are educational-subset evidence only: ASVspoof 2019 LA still requires official registration and is not present; no ASVspoof result is claimed. LFCC-GMM, log-linear ablation, calibration, uncertainty intervals and untouched official evaluation remain outstanding.

## Next research steps

1. Acquire ASVspoof 2019 LA using the organizer's registration and access process.
2. Confirm protocol and audio paths; run a capped pipeline smoke run, then full training.
3. Train three seeds and matched Mel-only/LFCC-only baselines; compare LFCC-GMM and log-linear as planned.
4. Freeze model and development threshold before opening evaluation results.
5. Report EER, ROC-AUC, FAR/FRR, per-attack results, uncertainty, calibration, resource use and excluded/low-quality coverage.
6. Only after selection, run separate ASVspoof 2021 DF and licensed In-the-Wild transfer checks.

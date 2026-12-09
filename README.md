# Vocalis: Audio Spoofing & Deepfake Detection

A local-first, privacy-preserving acoustic screening system designed to detect synthesized, cloned, and voice-converted speech (deepfakes) from authentic human recordings.

Built with **PyTorch**, **FastAPI**, **vanilla web technologies**, and an **Expo / React Native companion app** (**Voice Check**), Vocalis implements a complete signal-processing and deep-learning pipeline featuring **80-band log-Mel spectrograms**, **60-dimensional Linear Frequency Cepstral Coefficients (LFCC) with dynamic deltas**, and a **compact multi-branch CNN with masked temporal attention pooling**.

<p align="center">
  <img src="docs/images/web-workspace.png" alt="Vocalis local web screening workspace" width="840">
</p>

> **Evidence boundary:** Prototype metrics in this repository come from a curated English/German subset of [MLAAD-tiny](https://huggingface.co/datasets/mueller91/MLAAD-tiny) (6.4% mean German holdout EER for Log-Mel CNN vs. 8.3% for Dual-View Fusion across 3 paired seeds; see [TRAINING_RESULTS.md](TRAINING_RESULTS.md) and [`artifacts/`](artifacts)). Official [ASVspoof 2019 LA](https://www.asvspoof.org/index2019.html) evaluation requires dataset registration and has not been run yet.

---

## Table of Contents

- [Overview & Responsible AI Framework](#overview--responsible-ai-framework)
- [How All Components Work Together](#how-all-components-work-together)
  - [End-to-End Pipeline Architecture](#end-to-end-pipeline-architecture)
  - [Component Roles & Data Flow](#component-roles--data-flow)
- [Technologies Used (Tech Stack)](#technologies-used-tech-stack)
- [Datasets & Data Preparation](#datasets--data-preparation)
  - [Primary Prototype: MLAAD-tiny Subset](#primary-prototype-mlaad-tiny-subset)
  - [Benchmark Target: ASVspoof 2019 Logical Access (LA)](#benchmark-target-asvspoof-2019-logical-access-la)
  - [Dataset Licensing & Attribution](#dataset-licensing--attribution)
- [Audio Processing & Feature Extraction Pipeline](#audio-processing--feature-extraction-pipeline)
  - [Deterministic Audio Ingestion & Quality Checks](#deterministic-audio-ingestion--quality-checks)
  - [Feature A: 80-Band Log-Mel Spectrogram](#feature-a-80-band-log-mel-spectrogram)
  - [Feature B: 60-Dimensional LFCC + Dynamics](#feature-b-60-dimensional-lfcc--dynamics)
  - [Feature Normalization](#feature-normalization)
- [Model Architecture & Training Methodology](#model-architecture--training-methodology)
  - [Neural Network Architecture (`SpectralSpoofCNN`)](#neural-network-architecture-spectralspoofcnn)
  - [Masked Temporal Attention Pooling](#masked-temporal-attention-pooling)
  - [Training Protocol & Optimization](#training-protocol--optimization)
  - [Empirical Experiments & Selection Rationale](#empirical-experiments--selection-rationale)
  - [Decision Thresholding & 4-Tier State Machine](#decision-thresholding--4-tier-state-machine)
- [Repository Structure](#repository-structure)
- [Quickstart & Reproduction Guide](#quickstart--reproduction-guide)
  - [0. Prerequisites](#0-prerequisites)
  - [1. Environment Setup](#1-environment-setup)
  - [2. Instant Verification (No Dataset Download Required)](#2-instant-verification-no-dataset-download-required)
  - [3. Dataset Preparation](#3-dataset-preparation)
  - [4. Model Training](#4-model-training)
  - [5. Running the Local Web Interface](#5-running-the-local-web-interface)
  - [6. Running the Mobile Companion App (Voice Check)](#6-running-the-mobile-companion-app-voice-check)
- [Configuration & Validation Commands](#configuration--validation-commands)
- [REST API Specification](#rest-api-specification)
  - [`GET /api/status`](#get-apistatus)
  - [`POST /api/analyze`](#post-apianalyze)
  - [CLI Usage Example](#cli-usage-example)
- [Project Artifacts & Presentation](#project-artifacts--presentation)
- [License](#license)

---

## Overview & Responsible AI Framework

Rapid advancements in generative speech synthesis (TTS) and voice conversion (VC) allow realistic voice cloning with only seconds of reference audio. Vocalis provides a local, transparent screening mechanism to evaluate the acoustic integrity of authorized speech recordings.

### Core Principles

1. **Local-First & Ephemeral Processing:** Audio is processed exclusively in host RAM and immediately discarded. No audio clips or spectral representations are retained, logged, or transmitted to third-party cloud services.
2. **Screening Signal, Not a Verdict:** The model evaluates whether an acoustic recording exhibits artifacts consistent with known synthesis pipelines. **It does not prove speaker identity, legal consent, liveness, intent, or truth.**
3. **Calibrated Uncertainty & Human Review:** Rather than forcing overconfident binary classifications on out-of-distribution audio, the system computes quality flags and a statistical review band, routing uncertain or degraded audio to human review.

---

## How All Components Work Together

Vocalis brings together a DSP extraction pipeline, PyTorch convolutional models, an asynchronous FastAPI service, a responsive web dashboard, and an Expo-based mobile companion app.

### End-to-End Pipeline Architecture

```mermaid
flowchart TD
    subgraph ClientLayer["Client Layer (User Input)"]
        WebUI["Web Frontend\n(HTML5 / CSS3 / ES6)"]
        MobileApp["Mobile Companion App\n(Expo / React Native / TS)"]
    end

    subgraph APILayer["API & Server Layer (backend/main.py)"]
        FastAPIApp["FastAPI Server (Uvicorn)\nlocalhost:8000 or LAN:8000"]
        MemoryBuffer["In-Memory Payload Buffer\n(Max 80 MB, WAV/FLAC)"]
    end

    subgraph AudioEngine["Acoustic & DSP Engine (backend/audio.py)"]
        Decode["Audio Ingestion & Quality Analysis\n- Non-finite check\n- Phase cancellation downmix\n- Resample to 16 kHz mono\n- Quality flags (RMS, clipping, bandwidth)"]
        Framing["Chunking & Framing\n- 4s deterministic windows (2s overlap)\n- 25ms Hann window, 10ms hop\n- 512-point Real FFT"]
        LogMel["Log-Mel Spectrogram\n(80 Slaney filterbanks)"]
        LFCC["LFCC + Dynamics\n(60 linear filters, DCT-II,\nstatic + delta + delta-delta)"]
    end

    subgraph ModelEngine["Inference Engine (backend/model.py)"]
        Norm["Per-bin Mean/Std Normalization\n(Pre-computed training stats)"]
        MelBranch["Mel CNN Branch\n(3x Conv2D + BN + ReLU + MaxPool)"]
        LFCCBranch["LFCC CNN Branch\n(3x Conv2D + BN + ReLU + MaxPool)"]
        Attn["Masked Temporal Attention Pooling\n(Length-aware valid frame mask)"]
        Head["Classification Head\n(Linear -> ReLU -> Dropout(0.3) -> Linear)"]
    end

    subgraph DecisionEngine["Threshold & Decision Logic"]
        Agg["Window Logit Aggregation\n(Mean logit -> Sigmoid)"]
        Rules{"Decision Engine\nQuality check & EER review band"}
        StateBonafide["Likely Bona Fide\n(score > review_high)"]
        StateSpoof["Likely Spoof\n(score < review_low)"]
        StateReview["Human Review Required\n(review_low <= score <= review_high or warnings)"]
        StateEvidence["Insufficient Evidence\n(duration < 0.25s or RMS < 1e-4)"]
    end

    WebUI -->|HTTP Multipart POST| FastAPIApp
    MobileApp -->|LAN HTTP Multipart POST| FastAPIApp
    FastAPIApp --> MemoryBuffer
    MemoryBuffer --> Decode
    Decode --> Framing
    Framing --> LogMel
    Framing --> LFCC
    LogMel --> Norm
    LFCC --> Norm
    Norm --> MelBranch
    Norm --> LFCCBranch
    MelBranch --> Attn
    LFCCBranch --> Attn
    Attn --> Head
    Head --> Agg
    Agg --> Rules
    Rules --> StateBonafide
    Rules --> StateSpoof
    Rules --> StateReview
    Rules --> StateEvidence
    StateBonafide -->|JSON Analysis Response| WebUI
    StateSpoof -->|JSON Analysis Response| WebUI
    StateReview -->|JSON Analysis Response| MobileApp
    StateEvidence -->|JSON Analysis Response| MobileApp
```

### Component Roles & Data Flow

1. **Ingestion & Validation:** The client uploads a WAV or FLAC recording (up to 80 MB) to `/api/analyze`. FastAPI receives the payload into memory without writing to disk.
2. **Quality & Preprocessing (`audio.py`):** The signal is parsed into 32-bit floating point audio, downmixed to mono with out-of-phase stereo cancellation protection, resampled to 16 kHz, and checked for clipping, duration, and RMS silence.
3. **Spectral Transformation (`audio.py`):** The signal is split into 4.0-second sliding windows (2.0-second overlap). Each window undergoes STFT (25 ms Hann window, 10 ms hop, 512-point FFT) to generate 80-band log-Mel filterbanks and 60-channel LFCC representations.
4. **Feature Normalization & Forward Pass (`model.py`):** Features are standardized against frozen training-set mean and standard deviation matrices. The convolutional layers extract time-frequency representations, which are pooled across time using masked temporal attention.
5. **Decision & Classification:** Segment logits are averaged. The resulting score is compared against the development Equal Error Rate (EER) threshold and review boundaries.
6. **Result Delivery:** The API returns a structured JSON payload containing the classification state, uncalibrated bona fide support score, audio quality metrics, segment details, and safety disclaimers.

---

## Technologies Used (Tech Stack)

| Domain | Technology / Library | Version | Purpose |
|---|---|---|---|
| **Deep Learning** | [PyTorch](https://pytorch.org/) | `>= 2.2` | Core neural network computation, autograd, GPU acceleration (`cuda` / `cpu`), model checkpoint serialization |
| **Audio Processing** | [torchaudio](https://pytorch.org/audio/) | `>= 2.2` | GPU/CPU audio resampling (`torchaudio.functional.resample`) and Slaney Mel filterbank construction (`melscale_fbanks`) |
| **Audio I/O** | [SoundFile](https://python-soundfile.readthedocs.io/) | `>= 0.12` | Deterministic WAV and FLAC decoding into IEEE 32-bit float NumPy arrays |
| **Numerical & DSP** | [NumPy](https://numpy.org/) / [SciPy](https://scipy.org/) | `>= 1.26` / `>= 1.11` | Linear DCT-II matrix derivation, windowing functions, frame unfolding, and statistics |
| **Metrics & Validation** | [scikit-learn](https://scikit-learn.org/) | `>= 1.4` | Equal Error Rate (EER), FAR, FRR, and threshold optimization calculations |
| **Backend API** | [FastAPI](https://fastapi.tiangolo.com/) | `>= 0.110` | High-performance asynchronous REST API, request schema validation, file streaming |
| **ASGI Web Server** | [Uvicorn](https://uvicorn.dev/) | `>= 0.27` | Production-grade ASGI server powering local (`127.0.0.1`) and LAN endpoints |
| **Multipart Parsing** | [python-multipart](https://github.com/Kludex/python-multipart) | `>= 0.0.9` | Asynchronous multipart/form-data upload parsing for audio payloads |
| **HTTP Client** | [Requests](https://requests.readthedocs.io/) | `>= 2.31` | Multi-threaded downloading and SHA-256 integrity verification from Hugging Face |
| **Web Frontend** | Vanilla HTML5, CSS3, ES6 JavaScript | Native | Zero-dependency, lightweight, responsive browser dashboard with drag-and-drop audio review |
| **Mobile Companion** | [Expo](https://expo.dev/) (SDK 58) / [React Native](https://reactnative.dev/) (0.88) | Native | Cross-platform mobile app (TypeScript) with native document picker and LAN API streaming |
| **Shell & Automation** | PowerShell 7 / Windows PowerShell | Native | Reproducible automated launch scripts (`run.ps1`, `run-mobile-backend.ps1`) |

---

## Datasets & Data Preparation

### Primary Prototype: MLAAD-tiny Subset

To validate the acoustic pipeline and multi-branch CNN without requiring restricted database credentials, `backend/prepare_mlaad_subset.py` downloads and SHA-256-verifies a curated, provenance-tracked subset of [MLAAD-tiny](https://huggingface.co/datasets/mueller91/MLAAD-tiny) (revision `9143e5ea709575ebab6bec52840a1043aada7bb1`) into the gitignored `data/` folder:

```
data/MLAAD-tiny-subset/
├── audio/
│   ├── original/en/*.wav      # Authentic English speech (M-AILABS)
│   ├── fake/en/<model>/*.wav  # English spoofed speech (8 TTS systems)
│   ├── original/de/*.wav      # Authentic German speech (M-AILABS)
│   └── fake/de/<model>/*.wav  # German spoofed speech (3 TTS/VC systems)
├── metadata/                  # Per-system generation parameters
├── manifest.csv               # Unified metadata (path, label, split, language, system, source_group)
└── subset_manifest.json       # Git LFS SHA-256 verification hashes and partition counts
```

#### Split Breakdown & Attack Systems

| Partition | Language | Bona Fide Count | Spoof Count | Total Clips | Generative Systems Included |
|---|---|---:|---:|---:|---|
| **Train** | English (`en`) | 635 | 637 | **1,272** | Cartesia.ai (Sonic-3), Chatterbox, DeepGram, Edge-TTS, FireRedTTS-2.0, FishTTS, Higgs-Audio-V2, Index-TTS-1.5 |
| **Dev** | English (`en`) | 159 | 161 | **320** | Same 8 English TTS systems (strictly isolated source utterances) |
| **Holdout Test** | German (`de`) | 300 | 300 | **600** | **3 Unseen Systems:** CaroTTS, Kartoffelbox, RVC (Retrieval-based Voice Conversion) |
| **Total** | | **1,094** | **1,098** | **2,192** | |

#### Zero Speaker/Source Leakage Protocol

Utterances are grouped by their canonical recording identifier (`source_group`). The 20% development split is partitioned at the source group level, guaranteeing that no source speaker or recording base can exist in both the training set and the development set.

### Benchmark Target: ASVspoof 2019 Logical Access (LA)

The production architecture is designed around the official [ASVspoof 2019 Logical Access](https://www.asvspoof.org/index2019.html) benchmark.

Expected dataset directory structure:

```
data/ASVspoof2019_LA/
├── ASVspoof2019_LA_train/flac/*.flac
├── ASVspoof2019_LA_dev/flac/*.flac
├── ASVspoof2019_LA_eval/flac/*.flac
└── ASVspoof2019_LA_cm_protocols/
    ├── ASVspoof2019.LA.cm.train.trn.txt
    ├── ASVspoof2019.LA.cm.dev.trl.txt
    └── ASVspoof2019.LA.cm.eval.trl.txt
```

- **Strict Protocol Compliance:** Training runs strictly on `train`; model checkpoints and decision thresholds are selected on `dev`.
- **Evaluation Isolation:** The official `eval` split is strictly held out and never opened during optimization.

### Dataset Licensing & Attribution

- **MLAAD-tiny Spoofed Audio:** Distributed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (Non-commercial academic use only).
- **M-AILABS Speech Corpora (Bona Fide):** BSD/Custom open speech license saved to `data/MLAAD-tiny-subset/MLAAD-original-LICENSE.txt` when running `backend/prepare_mlaad_subset.py`.
- **ASVspoof 2019:** Available directly from the ASVspoof consortium upon registration. See [DATASET_ACCESS.md](DATASET_ACCESS.md).

---

## Audio Processing & Feature Extraction Pipeline

Speech signals are processed deterministically through `backend/audio.py`.

```
Raw Audio (WAV/FLAC)
  │
  ├─> Quality Inspection (Non-finite, RMS, Clipping, Phase Cancellation)
  │
  ├─> Resample to 16,000 Hz Float32 Mono
  │
  ├─> Window Chunking (4.0s windows, 2.0s overlap)
  │
  ├─> Framing (25ms Hann Window, 10ms Hop, 512-point Real FFT)
  │     │
  │     ├─> Mel Filterbank (80 Slaney Bands) ──> Log Power ──> Log-Mel [80, T]
  │     │
  │     └─> Linear Triangular Filterbank (60 Filters) ──> Orthonormal DCT-II (20 coeffs)
  │           │
  │           ├─> Static Cepstral Coefficients [20, T]
  │           ├─> Delta (1st order velocity)   [20, T]
  │           └─> Delta-Delta (2nd order acc)  [20, T]
  │                 └──> Concatenated LFCC Feature Matrix [60, T]
```

### Deterministic Audio Ingestion & Quality Checks

1. **Decoding & Format Normalization:** Loaded via `soundfile.read` as 32-bit floats. Multi-channel audio is checked for out-of-phase stereo cancellation ($\text{RMS}_{\text{mono}} < 0.25 \times \max(\text{RMS}_{\text{channel}})$); if detected, the engine isolates the highest-energy channel.
2. **Quality Screening:**
   - **Narrow-band warning:** Triggered if source sample rate $\le 8\text{ kHz}$.
   - **Clipping warning:** Triggered if more than $1.0\%$ of samples satisfy $|x| \ge 0.999$.
   - **Low level / Silence:** Flagged if RMS amplitude $< 10^{-4}$.
   - **Duration check:** Recordings under $0.5\text{ s}$ trigger warnings; recordings under $0.25\text{ s}$ or silent recordings are marked `insufficient_evidence`.

### Feature A: 80-Band Log-Mel Spectrogram

- **Parameters:** 16 kHz sample rate, 400-sample (25 ms) Hann window, 160-sample (10 ms) hop, 512-point FFT ($N_{\text{bins}} = 257$).
- **Filterbank:** 80 Slaney-normalized triangular Mel filters ($0\text{ Hz}$ to $8\text{ kHz}$).
- **Transformation:** $\mathbf{S}_{\text{Mel}} = \log\left(\max(\mathbf{P} \cdot \mathbf{W}_{\text{Mel}}, 10^{-10})\right)$, producing an $[80, T]$ feature map capturing vocal tract resonance and spectral energy distribution.

### Feature B: 60-Dimensional LFCC + Dynamics

Linear Frequency Cepstral Coefficients provide high resolution in upper frequency bands where vocoder synthesis artifacts frequently manifest.

1. **Filterbank:** 60 linearly spaced triangular filters across $[0, 8000]\text{ Hz}$.
2. **Discrete Cosine Transform (DCT-II):** Orthonormal DCT-II extracts the first 20 static cepstral coefficients.
3. **Dynamic Coefficients:** First-order delta ($\Delta$) and second-order delta-delta ($\Delta\Delta$) coefficients are computed using a 2-frame symmetric window:
   $$\Delta_t = \frac{2(x_{t+2} - x_{t-2}) + (x_{t+1} - x_{t-1})}{10}$$
4. **Assembly:** Static ($20$), Delta ($20$), and Delta-Delta ($20$) are concatenated into a $[60, T]$ feature map.

### Feature Normalization

To eliminate channel bias without data leakage, per-frequency-bin mean ($\mu$) and standard deviation ($\sigma$) vectors are estimated deterministically on a 512-sample subset of the training split and stored within the exported model checkpoint.

---

## Model Architecture & Training Methodology

### Neural Network Architecture (`SpectralSpoofCNN`)

The neural network (`backend/model.py`) contains modular convolutional feature extraction branches combined with temporal attention pooling.

```
Input Feature Map (e.g. Mel [B, 1, 80, T] or LFCC [B, 1, 60, T])
  │
  ├─> Conv2D(1 -> 16, 3x3, pad 1) -> BatchNorm2d -> ReLU -> MaxPool2d(2x2)
  ├─> Conv2D(16 -> 32, 3x3, pad 1) -> BatchNorm2d -> ReLU -> MaxPool2d(2x2)
  └─> Conv2D(32 -> 64, 3x3, pad 1) -> BatchNorm2d -> ReLU -> MaxPool2d(2x2)
  │
  ▼ Feature Map [B, 64, F', T']
  │
  ├─> Frequency Average Pooling: mean(dim=2) ──> [B, T', 64]
  │
  ├─> Masked Temporal Attention:
  │     Score: e_t = Linear(64 -> 1)
  │     Mask: invalid padded frames masked to -1e4
  │     Weights: alpha_t = softmax(e_t)
  │     Pooled Vector: c = sum(alpha_t * h_t) ──> [B, 64]
  │
  ▼ Branch Embedding [B, 64] (or [B, 128] if dual-view fusion)
  │
  ├─> Dense Head: Linear(dim -> 64) -> ReLU -> Dropout(0.3) -> Linear(64 -> 1)
  │
  ▼ Scalar Logit [B] (Target: 1 = Bona Fide, 0 = Spoof)
```

### Masked Temporal Attention Pooling

Audio files vary in length. Padded frames are zeroed during collation. Three successive $2\times 2$ MaxPool operations reduce the temporal dimension by a factor of $8$:

$$T_{\text{valid}} = \left\lfloor\frac{\text{length}}{8}\right\rfloor$$

The temporal attention module masks out any time indices $t \ge T_{\text{valid}}$ with $-10^4$ before computing the softmax distribution, ensuring that padding frames never bias the pooled representation.

### Training Protocol & Optimization

- **Objective Function:** Binary Cross-Entropy with Logits (`nn.BCEWithLogitsLoss`).
- **Optimization:** AdamW ($\text{LR} = 10^{-3}$, $\text{weight\_decay} = 10^{-4}$).
- **Gradient Regularization:** Gradient norm clipping capped at $\le 3.0$.
- **Class Balancing:** `WeightedRandomSampler` inversely balances class frequencies per batch.
- **Windowing / Cropping:** Random 4.0-second crops during training; deterministic sliding evaluation windows.
- **Hardware Optimization:** Batch size of 12 engineered for 4 GB consumer GPUs (e.g., NVIDIA RTX 3050 Laptop GPU).
- **Early Stopping:** Evaluated each epoch on development EER; patience set to 5 epochs.

### Empirical Experiments & Selection Rationale

Three distinct seeds (`1337`, `2025`, `31415`) were trained on English MLAAD-tiny and evaluated against the German holdout set (3 unseen TTS/VC systems) to evaluate language and attack transfer.

#### Performance Comparison Across Seeds

| Architecture | Seed | Dev EER (English) | Holdout EER (German) | Spoof Acceptance (FAR) | Bona Fide Rejection (FRR) |
|---|---:|---:|---:|---:|---:|
| **Dual-View Fusion** | 1337 | 0.0% | 9.0% | 0.0% | 37.3% |
| **Dual-View Fusion** | 2025 | 0.0% | 7.7% | 0.0% | 18.7% |
| **Dual-View Fusion** | 31415 | 0.0% | 8.3% | 0.0% | 24.3% |
| **Dual-View Mean** | — | **0.0%** | **8.3%** | **0.0%** | **26.8%** |
| **Log-Mel CNN** | 1337 | 0.0% | 7.3% | 6.7% | 8.7% |
| **Log-Mel CNN** | 2025 | 0.0% | 6.0% | 0.0% | 22.7% |
| **Log-Mel CNN** | 31415 | 0.0% | 6.0% | 0.0% | 18.3% |
| **Log-Mel Mean** | — | **0.0%** | **6.4%** | **2.2%** | **16.6%** |
| **LFCC CNN** | 1337 | 0.0% | 11.7% | 2.0% | 18.7% |

#### Why Log-Mel was Chosen for the Application Checkpoint

1. **Lower Transfer EER:** The single-view Log-Mel model achieved a mean holdout EER of **6.4%**, outperforming dual-view fusion (**8.3%**) across all three paired seeds.
2. **Substantially Lower False Rejection:** Fusion suffered from high bona fide rejection (26.8% mean) on out-of-domain German speech, whereas Log-Mel maintained a lower rejection rate (16.6%).
3. **Efficiency:** The Log-Mel model has half the parameters, half the feature extraction computation, and runs faster with lower memory usage.
4. **Selected Checkpoint:** The deployed model is `artifacts/spoofguard_mel.pt` (seed 31415, best dev loss 0.0083 at 0.0% dev EER; `training_report_mlaad_mel.json` and per-seed reports/CSVs are committed in [`artifacts/`](artifacts), while `.pt` weight binaries are gitignored and reproduced via training).

### Decision Thresholding & 4-Tier State Machine

Rather than assuming an uncalibrated sigmoid threshold of $0.5$, Vocalis selects operating thresholds directly from development partition scores:

```mermaid
stateDiagram-v2
    [*] --> Ingestion
    Ingestion --> InsufficientEvidence: duration < 0.25s OR RMS < 1e-4
    Ingestion --> QualityCheck: Signal usable
    QualityCheck --> HumanReview: Quality warnings present (clipping, narrowband)
    QualityCheck --> EvaluateScore: Audio clean

    EvaluateScore --> LikelySpoof: score < review_low
    EvaluateScore --> HumanReview: review_low <= score <= review_high
    EvaluateScore --> LikelyBonaFide: score > review_high

    LikelyBonaFide --> [*]
    LikelySpoof --> [*]
    HumanReview --> [*]
    InsufficientEvidence --> [*]
```

1. **Likely Bona Fide (`likely_bonafide`):** $\text{Score} > \text{review\_high}$ with no quality warnings.
2. **Likely Spoof (`likely_spoof`):** $\text{Score} < \text{review\_low}$ with no quality warnings.
3. **Human Review Recommended (`review`):** $\text{Score} \in [\text{review\_low}, \text{review\_high}]$ OR audio quality warnings detected. The review band is defined by the 95th percentile of spoof scores and the 5th percentile of bona fide scores on dev.
4. **Insufficient Evidence (`insufficient_evidence`):** Unusable audio ($< 0.25\text{ s}$ duration or $\text{RMS} < 10^{-4}$).

---

## Repository Structure

```
Audio_Spoofing_Detection-DLCV-/
├── .github/workflows/ci.yml     # GitHub Actions CI (backend pytest + mobile lint/tsc)
├── backend/
│   ├── audio.py                 # 16kHz resampling, quality flags, Mel & LFCC extraction
│   ├── main.py                  # Local FastAPI service, upload limits, inference route
│   ├── model.py                 # Multi-branch CNN with masked temporal attention pooling
│   ├── prepare_mlaad_subset.py  # Multi-threaded downloader with SHA-256 verification
│   ├── train_mlaad.py           # MLAAD prototype training & 3-seed German transfer test
│   └── train.py                 # Official ASVspoof 2019 LA training & protocol parser
├── frontend/
│   ├── app.js                   # Client-side status poller, drag-and-drop, UI rendering
│   ├── index.html               # Responsive HTML5 interface
│   └── styles.css               # Design system styling & responsive layout
├── mobile/                      # "Voice Check" Expo mobile companion
│   ├── App.tsx                  # React Native / Expo single-screen companion client
│   ├── app.json                 # Expo project configuration
│   ├── package.json             # Mobile dependencies (Expo SDK 58, React Native 0.88)
│   └── README.md                # Mobile network configuration and setup notes
├── scripts/
│   └── smoke_demo.py            # Self-contained synthetic API & audio smoke runner
├── tests/                       # Pytest unit and FastAPI integration test suite
├── docs/images/                 # Verified UI screenshot(s)
├── outputs/                     # Project overview slide deck (.pptx)
├── artifacts/                   # Committed MLAAD training reports/CSVs (local .pt weights gitignored)
├── data/                        # Gitignored local dataset downloads (created by prepare script)
├── DATASET_ACCESS.md            # ASVspoof 2019 registration & protocol instructions
├── PROJECT_PLAN.md              # Technical design specifications and decisions
├── TRAINING_RESULTS.md          # Multi-seed experimental benchmarks and transfer logs
├── requirements.txt             # Python runtime dependencies
├── requirements-dev.txt         # Runtime + test dependencies (pytest, httpx)
├── pyproject.toml               # Pytest configuration
├── .env.example                 # Safe example backend environment overrides
├── run.ps1                      # Windows PowerShell loopback server launcher (127.0.0.1:8000)
└── run-mobile-backend.ps1       # Windows PowerShell LAN server launcher with Wi-Fi IP binding
```

---

## Quickstart & Reproduction Guide

### 0. Prerequisites

- **Python:** 3.10 – 3.14 (with `pip` and `venv`)
- **Audio I/O (Linux):** `libsndfile1` system package if not bundled (`sudo apt-get install -y libsndfile1`)
- **Mobile Companion (optional):** Node.js 20+, npm, and **Expo Go** on Android/iOS
- **Hardware:** Runs on CPU or CUDA GPU (tested on NVIDIA RTX 3050 Laptop GPU, 4 GB VRAM)

### 1. Environment Setup

Clone the repository and install Python dependencies in a virtual environment:

**Windows (PowerShell):**
```powershell
git clone https://github.com/Dharanish99/Audio_Spoofing_Detection-DLCV-.git
cd Audio_Spoofing_Detection-DLCV-

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
```

**macOS / Linux (Bash):**
```bash
git clone https://github.com/Dharanish99/Audio_Spoofing_Detection-DLCV-.git
cd Audio_Spoofing_Detection-DLCV-

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

### 2. Instant Verification (No Dataset Download Required)

Before downloading datasets or training, verify the audio DSP pipeline, CNN branches, FastAPI service, and edge-case handling using generated synthetic WAV/FLAC audio:

```bash
python -m pytest -v
python -m scripts.smoke_demo --synthetic
```

### 3. Dataset Preparation

Download the educational MLAAD-tiny English/German subset into `data/MLAAD-tiny-subset/`. The script verifies every WAV file's SHA-256 hash against Hugging Face Git LFS:

```bash
python -m backend.prepare_mlaad_subset
```

### 4. Model Training

Train the single-view Log-Mel model (selected for the app), dual-view fusion model, or LFCC baseline. Because `artifacts/*.pt` files are gitignored, you must run at least the Log-Mel training step to generate `artifacts/spoofguard_mel.pt` before screening real speech:

```bash
# Train Log-Mel prototype (Recommended — produces artifacts/spoofguard_mel.pt)
python -m backend.train_mlaad --mode mel --epochs 20 --batch-size 12 --seed 31415

# Optional: train Dual-View Fusion or LFCC-only comparison
python -m backend.train_mlaad --mode fusion --epochs 20 --batch-size 12 --seed 1337
python -m backend.train_mlaad --mode lfcc --epochs 20 --batch-size 12 --seed 1337
```

To reproduce the multi-seed evaluation, run `--seed 1337`, `--seed 2025`, and `--seed 31415`. Checkpoints (`.pt`) and metrics (`.json`, `.csv`) are exported to `artifacts/`.

#### Optional: Train on Official ASVspoof 2019 LA

Once authorized access is obtained (see [DATASET_ACCESS.md](DATASET_ACCESS.md)), extract the package into `data/ASVspoof2019_LA/` and execute:

```bash
python -m backend.train --data-root data/ASVspoof2019_LA --mode fusion --epochs 30 --batch-size 12 --seed 1337
```

### 5. Running the Local Web Interface

Launch the local FastAPI server (prefers `.venv\Scripts\python.exe` automatically on Windows):

**Windows (PowerShell):**
```powershell
.\run.ps1
```

**macOS / Linux / Cross-Platform:**
```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open **`http://127.0.0.1:8000`** in your browser. Drag and drop any `.wav` or `.flac` audio file to run local in-memory screening. If no checkpoint exists at `artifacts/spoofguard_mel.pt`, the UI will start cleanly and prompt you to train or point `VOCALIS_CHECKPOINT` at a valid `.pt` file.

### 6. Running the Mobile Companion App (Voice Check)

The Expo companion app (**Voice Check**) uploads recordings from a mobile device to the FastAPI backend over your private Wi-Fi LAN:

1. **Launch LAN Backend:**
   ```powershell
   # Windows PowerShell (auto-detects active Wi-Fi IPv4)
   .\run-mobile-backend.ps1
   ```
   On macOS/Linux, bind Uvicorn to your machine's private LAN IP:
   ```bash
   python -m uvicorn backend.main:app --host <your-lan-ip> --port 8000
   ```

2. **Start Expo App:**
   ```bash
   cd mobile
   npm ci
   # Optional: copy .env.example to .env and set EXPO_PUBLIC_API_URL=http://<your-lan-ip>:8000
   npm start -- --lan
   ```

3. **Open with Expo Go:** Scan the terminal QR code with **Expo Go** on Android/iOS (same Wi-Fi network), or tap the connection banner inside the app to save your backend IP (`http://<your-lan-ip>:8000`).

---

## Configuration & Validation Commands

### Backend & Mobile Environment Variables

Copy `.env.example` or `mobile/.env.example` if you need custom local overrides:

| Variable | Default | Purpose |
|---|---|---|
| `VOCALIS_CHECKPOINT` | `artifacts/spoofguard_mel.pt` | Path to the PyTorch checkpoint loaded on startup |
| `VOCALIS_MAX_UPLOAD_MB` | `80` | Maximum accepted WAV/FLAC upload payload size in MB |
| `VOCALIS_CORS_ORIGINS` | *(empty — disabled)* | Comma-separated CORS origins if accessing from a separate local origin |
| `EXPO_PUBLIC_API_URL` | `http://192.168.1.20:8000` | Initial server URL shown by the mobile app before saving in-app settings |

### Validation Suite

```bash
# Backend syntax check, unit/API tests (20 tests using synthetic audio), and smoke run
python -m compileall -q backend scripts tests
python -m pytest -v
python -m scripts.smoke_demo --synthetic

# Mobile TypeScript and ESLint checks (from mobile/)
cd mobile && npm run typecheck && npm run lint
```

---

## REST API Specification

### `GET /api/status`

Retrieves server readiness and active model provenance.

**Response Example (`200 OK`):**
```json
{
  "model_ready": true,
  "device": "cuda",
  "model_name": "Log-Mel CNN baseline",
  "provenance": "MLAAD-tiny English training subset; dev selected; German held-out test",
  "threshold": 0.6945,
  "message": "Model ready for screening"
}
```

---

### `POST /api/analyze`

Uploads an audio file for screening.

- **Content-Type:** `multipart/form-data`
- **Payload:** `file` (WAV or FLAC format, maximum 80 MB)

**Response Example (`200 OK` — observed on `artifacts/spoofguard_mel.pt` with a 6.38s bona fide dev clip):**
```json
{
  "status": "likely_bonafide",
  "score_bonafide": 0.9872,
  "score_is_calibrated_probability": false,
  "threshold_bonafide": 0.6945,
  "review_band": [0.0194, 0.971],
  "segments": [0.8933, 0.9976, 0.9925],
  "quality": {
    "sample_rate_original": 16000,
    "channels_original": 1,
    "duration_seconds": 6.38,
    "peak_level": 0.31461,
    "rms_level": 0.03234,
    "clipped_fraction": 0.0,
    "sha256": "c908fabe0e0e43942217bad10eeab830e2b97434bcf0ddc9f30f9584d1e8744b",
    "warnings": [],
    "usable": true
  },
  "model": "Log-Mel CNN baseline",
  "device": "cuda",
  "provenance": "MLAAD-tiny English training subset; dev selected; German held-out test",
  "notice": "Acoustic screening only. This score does not prove identity, consent, liveness, intent, or truth. Segment scores do not localize edits."
}
```

### CLI Usage Example

With the server running on `http://127.0.0.1:8000`, screen a local recording from the command line:

```bash
curl -s http://127.0.0.1:8000/api/status
curl -s -F "file=@path/to/recording.wav" http://127.0.0.1:8000/api/analyze
```

Or run the self-contained synthetic smoke check (`python -m scripts.smoke_demo --synthetic`) without starting a separate server.

---

## Project Artifacts & Presentation

- **Experimental logs & raw per-clip CSVs:** [`artifacts/`](artifacts) (`training_report_mlaad*.json`, `dev_scores_mlaad*.csv`, `german_test_scores*.csv`)
- **Benchmark summary & limitations:** [TRAINING_RESULTS.md](TRAINING_RESULTS.md) and [PROJECT_PLAN.md](PROJECT_PLAN.md)
- **Project presentation deck:** [`outputs/Audio_Spoof_Detection_10_Slides.pptx`](outputs/Audio_Spoof_Detection_10_Slides.pptx)

---

## License

- **Software Source Code:** Licensed under the MIT License.
- **Dataset Subsets & Models:** Checkpoint usage must adhere to the underlying corpus licenses ([CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) for MLAAD spoof audio; M-AILABS license for bona fide speech). Commercial exploitation of the prototype checkpoint is prohibited.

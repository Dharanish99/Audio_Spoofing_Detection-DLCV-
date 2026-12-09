# Prototype training results

## Data and protocol

- Dataset: [MLAAD-tiny](https://huggingface.co/datasets/mueller91/MLAAD-tiny), pinned to revision `9143e5ea709575ebab6bec52840a1043aada7bb1`.
- Licensing: spoof audio is CC BY-NC 4.0; bona-fide audio retains the included M-AILABS license. This subset is for non-commercial research use. License texts and selected system metadata are preserved in `data/MLAAD-tiny-subset/`.
- Split: 8 English TTS systems; 1,272 training clips and 320 development clips, grouped by original clip ID. A separate 600 clip German set from 3 TTS systems is held out for language/attack transfer evaluation.
- Models: dual-view fusion, log-Mel-only, and LFCC-only CNNs. Fusion and log-Mel were each trained with the same three seeds and split; LFCC-only is one exploratory seed.
- Checkpoint selection within a model: lowest English development EER, then lowest development loss. German test results did not choose checkpoints.

## Results

| Model | Seed | Dev EER | German holdout EER | FAR at frozen dev threshold | Bona-fide rejection at frozen dev threshold |
|---|---:|---:|---:|---:|---:|
| Fusion | 1337 | 0.0% | 9.0% | 0.0% | 37.3% |
| Fusion | 2025 | 0.0% | 7.7% | 0.0% | 18.7% |
| Fusion | 31415 | 0.0% | 8.3% | 0.0% | 24.3% |
| Log-Mel | 1337 | 0.0% | 7.3% | 6.7% | 8.7% |
| Log-Mel | 2025 | 0.0% | 6.0% | 0.0% | 22.7% |
| Log-Mel | 31415 | 0.0% | 6.0% | 0.0% | 18.3% |
| LFCC | 1337 | 0.0% | 11.7% | 2.0% | 18.7% |

Across the three paired seeds, mean German EER was **8.3% for fusion** and **6.4% for log-Mel**. Log-Mel had lower EER for each matched seed. Mean bona-fide rejection at the frozen development threshold was 26.8% for fusion and 16.6% for log-Mel; mean spoof acceptance was 0.0% and 2.2%, respectively. On this subset, the extra LFCC branch did not improve over the simpler log-Mel CNN, so the app uses the log-Mel checkpoint.

These are finite educational-subset results, not ASVspoof benchmark results. The app checkpoint is `artifacts/spoofguard_mel.pt` (seed 31415, selected by the documented development rule). Scores remain uncalibrated and are routed to review when quality warnings or the dev-selected score band apply.

## Limits and next work

The experiment uses eight English training attack systems and three German test systems. It does not establish performance on current generators, other languages, real recording channels, or arbitrary audio. LFCC-only has one seed. The LFCC-GMM baseline, log-linear ablation, calibration study, bootstrap intervals, and official ASVspoof 2019 LA evaluation have not been run. ASVspoof access still requires organizer registration.

Raw scores, per-seed training histories, and checkpoint SHA-256 hashes are committed in [`artifacts/`](artifacts) (`training_report_mlaad*.json`, `dev_scores_mlaad*.csv`, `german_test_scores*.csv`). The underlying audio split manifest (`manifest.csv`, `subset_manifest.json`) is reproduced locally in `data/MLAAD-tiny-subset/` by running `python -m backend.prepare_mlaad_subset`.

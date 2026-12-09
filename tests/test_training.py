"""Unit and smoke tests for EER metrics, protocol parsing, and MLAAD training."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import soundfile as sf

from backend import train_mlaad
from backend.audio import SR
from backend.train import eer_and_threshold, protocol_rows, review_thresholds
from tests.conftest import make_sine_wave


def test_eer_and_threshold_perfect_separation():
    labels = [0, 0, 1, 1]
    scores = [0.1, 0.2, 0.8, 0.9]
    eer, threshold, far, frr = eer_and_threshold(labels, scores)

    assert eer == 0.0
    assert far == 0.0
    assert frr == 0.0
    assert 0.2 < threshold <= 0.8


def test_eer_requires_both_classes():
    with pytest.raises(ValueError, match="both spoof"):
        eer_and_threshold([1, 1], [0.4, 0.7])


def test_review_thresholds_overlap_vs_separated():
    low, high = review_thresholds([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], 0.5)
    assert low < high

    low_ov, high_ov = review_thresholds([0, 0, 1, 1], [0.2, 0.9, 0.1, 0.8], 0.5)
    assert low_ov == 0.5 and high_ov == 0.5


def test_protocol_rows_parses_asvspoof_lines(tmp_path):
    prot = tmp_path / "ASVspoof2019.LA.cm.train.trn.txt"
    prot.write_text(
        "LA_0079 LA_T_1138215 - - bonafide\n"
        "LA_0079 LA_T_1271820 - A01 spoof\n"
        "bad line\n",
        encoding="utf-8",
    )
    rows = protocol_rows(prot)
    assert rows == [
        {"utt": "LA_T_1138215", "speaker": "LA_0079", "attack": "-", "label": 1},
        {"utt": "LA_T_1271820", "speaker": "LA_0079", "attack": "A01", "label": 0},
    ]


def test_train_mlaad_synthetic_smoke(tmp_path, monkeypatch):
    data_root = tmp_path / "synthetic_mlaad"
    audio_dir = data_root / "audio"
    audio_dir.mkdir(parents=True)
    out_dir = tmp_path / "artifacts"

    rows = []
    for split in ("train", "dev", "test"):
        for idx in range(2):
            for label, freq in ((1, 220.0 + idx * 10), (0, 620.0 + idx * 10)):
                rel = Path("audio") / f"{split}_{label}_{idx}.wav"
                wav = make_sine_wave(seconds=0.6, freq=freq, amp=0.25, sr=SR)
                sf.write(data_root / rel, wav, SR, format="WAV")
                rows.append(
                    {
                        "path": str(rel),
                        "label": label,
                        "split": split,
                        "language": "de" if split == "test" else "en",
                        "system": "M-AILABS" if label == 1 else "SyntheticTTS",
                        "source_group": f"grp_{split}_{idx}",
                    }
                )

    with (data_root / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "label", "split", "language", "system", "source_group"])
        writer.writeheader()
        writer.writerows(rows)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_mlaad",
            "--data-root",
            str(data_root),
            "--output",
            str(out_dir),
            "--mode",
            "mel",
            "--epochs",
            "1",
            "--batch-size",
            "4",
            "--seed",
            "123",
        ],
    )
    train_mlaad.main()

    assert (out_dir / "spoofguard_mel_seed123.pt").is_file()
    assert (out_dir / "spoofguard_mel.pt").is_file()
    assert (out_dir / "training_report_mlaad_mel.json").is_file()
    report = json.loads((out_dir / "training_report_mlaad_mel_seed123.json").read_text(encoding="utf-8"))
    assert report["dataset_revision"] == "custom"
    assert report["epochs"] == 1

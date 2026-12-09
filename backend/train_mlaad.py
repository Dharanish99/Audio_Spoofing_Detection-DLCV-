"""Train on MLAAD-tiny English and report a held-out German transfer test."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from .audio import SR, extract_features
from .model import SpectralSpoofCNN
from .train import collate, review_thresholds, run_epoch, seed_everything, stats_for, validate_binary_labels


class ManifestDataset(Dataset):
    def __init__(self, root: Path, records, split: str, crop_seconds=4.0):
        self.root = root
        self.rows = [r for r in records if r["split"] == split]
        self.split = split
        self.crop = int(crop_seconds * SR)

    def __len__(self): return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        x, sr = sf.read(self.root / row["path"], dtype="float32")
        if x.ndim == 2:
            x = x.mean(axis=1)
        x = torch.from_numpy(np.asarray(x, dtype=np.float32))
        if sr != SR:
            import torchaudio.functional as AF
            x = AF.resample(x, sr, SR)
        if self.split == "train" and x.numel() > self.crop:
            start = random.randint(0, x.numel() - self.crop)
            x = x[start:start+self.crop]
        mel, lfcc = extract_features(x)
        return mel, lfcc, mel.shape[-1], int(row["label"]), row["source_group"], row["system"]


def fixed_threshold_rates(labels, scores, threshold):
    labels, scores = np.asarray(labels), np.asarray(scores)
    spoof = labels == 0
    bona = labels == 1
    far = float(np.mean(scores[spoof] >= threshold))
    frr = float(np.mean(scores[bona] < threshold))
    return {"far_spoof_accepted": far, "frr_bonafide_rejected": frr,
            "accuracy_at_dev_threshold": float(np.mean((scores >= threshold) == labels))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=Path("data/MLAAD-tiny-subset"))
    ap.add_argument("--output", type=Path, default=Path("artifacts"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--mode", choices=("fusion", "mel", "lfcc"), default="fusion")
    ap.add_argument("--patience", type=int, default=5)
    args = ap.parse_args()
    if args.epochs < 1 or args.patience < 1:
        raise ValueError("--epochs and --patience must be at least 1.")
    manifest_path = args.data_root / "manifest.csv"
    with manifest_path.open(encoding="utf-8", newline="") as f:
        records = list(csv.DictReader(f))
    for r in records:
        r["label"] = int(r["label"])
        if not (args.data_root / r["path"]).is_file():
            raise FileNotFoundError(args.data_root / r["path"])
    seed_everything(args.seed)
    train_ds = ManifestDataset(args.data_root, records, "train")
    dev_ds = ManifestDataset(args.data_root, records, "dev")
    test_ds = ManifestDataset(args.data_root, records, "test")
    if min(len(train_ds), len(dev_ds), len(test_ds)) == 0:
        raise ValueError("Manifest needs non-empty train, dev, and test splits")
    for split_name, ds in (("train", train_ds), ("dev", dev_ds), ("test", test_ds)):
        validate_binary_labels([r["label"] for r in ds.rows], f"{split_name} split")
    means, stds, stats_items = stats_for(train_ds)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SpectralSpoofCNN(args.mode).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    counts = np.bincount([r["label"] for r in train_ds.rows], minlength=2).clip(min=1)
    sample_weights = torch.tensor([1.0 / counts[r["label"]] for r in train_ds.rows], dtype=torch.double)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
        sampler=WeightedRandomSampler(sample_weights, len(train_ds), replacement=True),
        num_workers=0, collate_fn=collate)
    dev_loader = DataLoader(dev_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    best_eer, best_dev, best_loss, stale, history, best_epoch = float("inf"), None, float("inf"), 0, [], None
    seed_checkpoint = out / f"spoofguard_{args.mode}_seed{args.seed}.pt"
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, train_loader, optimizer, device, means, stds, train=True)
        dv = run_epoch(model, dev_loader, optimizer, device, means, stds, train=False)
        row = {"epoch": epoch, "train_loss": tr["loss"], "dev_loss": dv["loss"], "dev_eer": dv["eer"]}
        history.append(row); print(json.dumps(row), flush=True)
        eer_improved = dv["eer"] < best_eer
        checkpoint_improved = eer_improved or (dv["eer"] == best_eer and dv["loss"] < best_loss)
        if checkpoint_improved:
            best_eer, best_loss, best_dev, best_epoch = dv["eer"], dv["loss"], dv, epoch
            if eer_improved:
                stale = 0
            else:
                stale += 1
            review_low, review_high = review_thresholds(dv["labels"], dv["scores"], dv["threshold"])
            torch.save({"state_dict": model.cpu().state_dict(), "mode": args.mode,
                "mel_mean": means[0], "mel_std": stds[0], "lfcc_mean": means[1], "lfcc_std": stds[1],
                "threshold": dv["threshold"], "review_low": review_low, "review_high": review_high,
                "seed": args.seed, "provenance": "MLAAD-tiny English training subset; dev selected; German held-out test"},
                seed_checkpoint)
            model.to(device)
        else:
            stale += 1
        if stale >= args.patience:
            break

    if best_dev is None:
        raise RuntimeError("Training completed without selecting a valid checkpoint.")
    checkpoint = torch.load(seed_checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"]); model.to(device).eval()
    ev = run_epoch(model, test_loader, optimizer, device, means, stds, train=False)
    test_rates = fixed_threshold_rates(ev["labels"], ev["scores"], checkpoint["threshold"])
    subset_manifest_path = args.data_root / "subset_manifest.json"
    subset_meta = (
        json.loads(subset_manifest_path.read_text(encoding="utf-8"))
        if subset_manifest_path.exists()
        else {"revision": "custom"}
    )
    report = {"dataset": "MLAAD-tiny", "dataset_revision": subset_meta["revision"], "model_mode": args.mode,
        "license_note": "Academic/non-commercial use only; preserve included attributions and licenses.",
        "language_train_dev": "English", "language_test": "German", "device": str(device), "seed": args.seed,
        "train_items": len(train_ds), "dev_items": len(dev_ds), "test_items": len(test_ds),
        "normalization_train_items": stats_items, "best_dev_eer": best_dev["eer"],
        "best_dev_loss": best_dev["loss"], "best_epoch": best_epoch,
        "dev_threshold_bonafide": checkpoint["threshold"], "dev_far": best_dev["far"], "dev_frr": best_dev["frr"],
        "review_low": checkpoint["review_low"], "review_high": checkpoint["review_high"],
        "german_test_eer": ev["eer"], "german_test_far_frr_at_dev_threshold": test_rates,
        "epochs": len(history), "elapsed_seconds": round(time.time()-started, 1), "history": history,
        "limitations": ["Educational subset, not ASVspoof 2019 benchmark training.",
            "German test shift is not a substitute for the official ASVspoof evaluation partition.",
            "Subset uses eight English TTS systems and three German test systems.",
            "Three seeds were run; this small subset still does not establish broad robustness.",
            "Sigmoid scores are not calibrated probabilities."]}
    report_path = out / f"training_report_mlaad_{args.mode}_seed{args.seed}.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for filename, result in ((f"dev_scores_mlaad_{args.mode}_seed{args.seed}.csv", best_dev),
                             (f"german_test_scores_{args.mode}_seed{args.seed}.csv", ev)):
        with (out / filename).open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f); writer.writerow(["source_group", "system", "label_bonafide", "score_bonafide"])
            writer.writerows(zip(result["utterances"], result["attacks"], result["labels"], result["scores"]))
    report["checkpoint_sha256"] = hashlib.sha256(seed_checkpoint.read_bytes()).hexdigest()
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    reports = [json.loads(p.read_text(encoding="utf-8"))
               for p in out.glob(f"training_report_mlaad_{args.mode}_seed*.json")]
    selected = min(reports, key=lambda r: (r["best_dev_eer"], r["best_dev_loss"]))
    shutil.copy2(out / f"spoofguard_{args.mode}_seed{selected['seed']}.pt",
                 out / f"spoofguard_{args.mode}.pt")
    summary = {"dataset": "MLAAD-tiny", "dataset_revision": subset_meta["revision"], "model_mode": args.mode,
        "selection_rule": "lowest development EER, then lowest development loss; test labels never select a checkpoint",
        "selected_seed_for_application": selected["seed"], "runs": [
            {k: r[k] for k in ("seed", "best_epoch", "best_dev_eer", "best_dev_loss", "dev_threshold_bonafide",
                               "dev_far", "dev_frr", "german_test_eer", "german_test_far_frr_at_dev_threshold",
                               "elapsed_seconds", "epochs", "checkpoint_sha256")}
            for r in sorted(reports, key=lambda r: r["seed"])],
        "limitations": report["limitations"]}
    (out / f"training_report_mlaad_{args.mode}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if args.mode == "fusion":
        shutil.copy2(out / "training_report_mlaad_fusion.json", out / "training_report_mlaad.json")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__": main()

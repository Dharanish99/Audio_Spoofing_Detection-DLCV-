"""ASVspoof 2019 LA train/dev workflow. Does not tune on evaluation labels."""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from .audio import SR, extract_features
from .model import SpectralSpoofCNN


def protocol_rows(path: Path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        p = line.split()
        if len(p) < 4:
            continue
        # ASVspoof LA: speaker, utterance, attack/system, key.
        utt = p[1]
        key = p[-1].lower()
        if key not in {"bonafide", "spoof"}:
            continue
        rows.append({"utt": utt, "speaker": p[0], "attack": p[-2], "label": int(key == "bonafide")})
    return rows


def locate_protocol(root: Path, split: str):
    prot = root / "ASVspoof2019_LA_cm_protocols"
    candidates = list(prot.glob(f"*{split}*")) if prot.exists() else []
    if not candidates:
        raise FileNotFoundError(f"Could not find {split} protocol under {prot}")
    return candidates[0]


class ASVDataset(Dataset):
    def __init__(self, root: Path, split: str, rows, crop_seconds=4.0, max_items=None):
        self.root, self.split, self.rows = root, split, rows
        if max_items:
            self.rows = self.rows[:max_items]
        self.crop = int(crop_seconds * SR)
        self.audio_dir = root / f"ASVspoof2019_LA_{split}" / "flac"

    def __len__(self): return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        path = self.audio_dir / f"{row['utt']}.flac"
        x, sr = sf.read(path, dtype="float32")
        if x.ndim == 2: x = x.mean(axis=1)
        if sr != SR:
            import torchaudio.functional as AF
            x = AF.resample(torch.from_numpy(x), sr, SR).numpy()
        x = torch.from_numpy(np.asarray(x, dtype=np.float32))
        if self.split == "train" and x.numel() > self.crop:
            start = random.randint(0, x.numel() - self.crop)
            x = x[start:start+self.crop]
        mel, lfcc = extract_features(x)
        return mel, lfcc, mel.shape[-1], row["label"], row["utt"], row["attack"]


def collate(batch):
    m, l, lens, y, ids, attacks = zip(*batch)
    t = max(lens)
    mel = torch.stack([nn.functional.pad(x, (0, t-x.shape[-1])) for x in m])[:, None]
    lfcc = torch.stack([nn.functional.pad(x, (0, t-x.shape[-1])) for x in l])[:, None]
    return mel, lfcc, torch.tensor(lens), torch.tensor(y, dtype=torch.float32), ids, attacks


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def validate_binary_labels(labels, split_name: str = "split") -> None:
    """Ensure both spoof (0) and bona fide (1) classes are present."""
    unique = set(int(v) for v in labels)
    if not {0, 1}.issubset(unique):
        raise ValueError(f"{split_name} must contain both spoof (0) and bona fide (1) samples; got {sorted(unique)}.")


def eer_and_threshold(labels, scores):
    labels, scores = np.asarray(labels), np.asarray(scores)
    validate_binary_labels(labels, "evaluation")
    thresholds = np.r_[scores.min()-1e-7, np.unique(scores), scores.max()+1e-7]
    frr = np.array([np.mean(scores[labels == 1] < t) for t in thresholds])
    far = np.array([np.mean(scores[labels == 0] >= t) for t in thresholds])
    idx = int(np.argmin(np.abs(frr-far)))
    return float((frr[idx]+far[idx])/2), float(thresholds[idx]), float(far[idx]), float(frr[idx])


def review_thresholds(labels, scores, eer_threshold):
    """Dev-only band: review the overlap between spoof q95 and bona fide q05."""
    labels, scores = np.asarray(labels), np.asarray(scores)
    validate_binary_labels(labels, "review_thresholds")
    spoof_high = float(np.quantile(scores[labels == 0], 0.95))
    bona_fide_low = float(np.quantile(scores[labels == 1], 0.05))
    if spoof_high > bona_fide_low:
        # The tails overlap, so do not invent a confident automatic region.
        return float(eer_threshold), float(eer_threshold)
    return spoof_high, bona_fide_low


def stats_for(ds, count=512):
    # A deterministic training-only subset estimates per-bin mean/std.
    rng = np.random.default_rng(1337)
    indices = rng.choice(len(ds), size=min(count, len(ds)), replace=False)
    sums = [None, None]; sums2 = [None, None]; nframes = 0
    for i in indices:
        mel, lfcc, *_ = ds[int(i)]
        for j, feat in enumerate((mel, lfcc)):
            s = feat.sum(dim=1); s2 = feat.square().sum(dim=1)
            sums[j] = s if sums[j] is None else sums[j] + s
            sums2[j] = s2 if sums2[j] is None else sums2[j] + s2
        nframes += mel.shape[1]
    means, stds = [], []
    for s, s2 in zip(sums, sums2):
        mean = s / nframes
        std = (s2 / nframes - mean.square()).clamp_min(1e-6).sqrt()
        means.append(mean); stds.append(std)
    return means, stds, int(len(indices))


def normalize_batch(mel, lfcc, means, stds):
    mel_mean, mel_std = means[0].to(mel.device)[None, None, :, None], stds[0].to(mel.device)[None, None, :, None]
    lfcc_mean, lfcc_std = means[1].to(lfcc.device)[None, None, :, None], stds[1].to(lfcc.device)[None, None, :, None]
    return (mel-mel_mean) / mel_std, (lfcc-lfcc_mean) / lfcc_std


def run_epoch(model, loader, optimizer, device, means, stds, train=False):
    model.train(train); losses=[]; ys=[]; scores=[]; utterances=[]; attacks=[]
    for mel, lfcc, lengths, y, ids, attack_ids in loader:
        mel, lfcc = normalize_batch(mel.to(device), lfcc.to(device), means, stds)
        lengths, y = lengths.to(device), y.to(device)
        with torch.set_grad_enabled(train):
            logits = model(mel, lfcc, lengths)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, y)
            if train:
                optimizer.zero_grad(set_to_none=True); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 3.0); optimizer.step()
        losses.append(float(loss.detach().cpu()))
        ys.extend(y.detach().cpu().numpy().tolist())
        scores.extend(torch.sigmoid(logits).detach().cpu().numpy().tolist())
        utterances.extend(ids); attacks.extend(attack_ids)
    eer, threshold, far, frr = eer_and_threshold(ys, scores)
    return {"loss": float(np.mean(losses)), "eer": eer, "threshold": threshold, "far": far, "frr": frr,
            "labels": ys, "scores": scores, "utterances": utterances, "attacks": attacks}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--output", type=Path, default=Path("artifacts"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--mode", choices=("fusion", "mel", "lfcc"), default="fusion")
    ap.add_argument("--max-train-items", type=int)
    ap.add_argument("--max-dev-items", type=int)
    ap.add_argument("--patience", type=int, default=7)
    args = ap.parse_args()
    if args.epochs < 1 or args.patience < 1:
        raise ValueError("--epochs and --patience must be at least 1.")
    seed_everything(args.seed)
    root = args.data_root
    train_rows = protocol_rows(locate_protocol(root, "train"))
    dev_rows = protocol_rows(locate_protocol(root, "dev"))
    train_ds = ASVDataset(root, "train", train_rows, max_items=args.max_train_items)
    dev_ds = ASVDataset(root, "dev", dev_rows, max_items=args.max_dev_items)
    validate_binary_labels([r["label"] for r in train_ds.rows], "train split")
    validate_binary_labels([r["label"] for r in dev_ds.rows], "dev split")
    means, stds, stats_items = stats_for(train_ds)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SpectralSpoofCNN(args.mode).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    labels = np.array([r["label"] for r in train_ds.rows])
    counts = np.bincount(labels, minlength=2).clip(min=1)
    weights = torch.as_tensor(1.0 / counts[labels], dtype=torch.double)
    sampler = WeightedRandomSampler(weights, num_samples=len(train_ds), replacement=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=0, collate_fn=collate)
    dev_loader = DataLoader(dev_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate)
    args.output.mkdir(parents=True, exist_ok=True)
    best, best_loss, stale, history, best_dev = float("inf"), float("inf"), 0, [], None
    started = time.time()
    checkpoint_path = args.output / f"spoofguard_{args.mode}.pt"
    for epoch in range(1, args.epochs+1):
        tr = run_epoch(model, train_loader, opt, device, means, stds, train=True)
        dv = run_epoch(model, dev_loader, opt, device, means, stds, train=False)
        history.append({"epoch": epoch, "train_loss": tr["loss"], "dev_loss": dv["loss"], "dev_eer": dv["eer"]})
        print(json.dumps(history[-1]), flush=True)
        eer_improved = dv["eer"] < best
        if eer_improved or (dv["eer"] == best and dv["loss"] < best_loss):
            best, best_loss = dv["eer"], dv["loss"]
            stale = 0 if eer_improved else stale + 1
            review_low, review_high = review_thresholds(dv["labels"], dv["scores"], dv["threshold"])
            torch.save({"state_dict": model.cpu().state_dict(), "mode": args.mode,
                        "mel_mean": means[0], "mel_std": stds[0], "lfcc_mean": means[1], "lfcc_std": stds[1],
                        "threshold": dv["threshold"], "review_low": review_low, "review_high": review_high,
                        "seed": args.seed,
                        "provenance": "ASVspoof2019_LA official train split; selection on dev; eval untouched"},
                       checkpoint_path)
            model.to(device)
            best_dev = dv
        else:
            stale += 1
        if stale >= args.patience: break
    if best_dev is None:
        raise RuntimeError("Training completed without selecting a valid checkpoint.")
    final_review_low, final_review_high = review_thresholds(
        best_dev["labels"], best_dev["scores"], best_dev["threshold"]
    )
    report = {"status": "trained_on_official_train_dev", "device": str(device), "seed": args.seed,
              "mode": args.mode, "train_items": len(train_ds), "dev_items": len(dev_ds),
              "norm_stats_train_items": stats_items, "best_dev_eer": best_dev["eer"],
              "dev_threshold": best_dev["threshold"], "dev_far": best_dev["far"], "dev_frr": best_dev["frr"],
              "dev_review_low": final_review_low,
              "dev_review_high": final_review_high,
              "epochs": len(history), "elapsed_seconds": round(time.time()-started, 2),
              "history": history, "limitations": ["Single seed; run the planned three-seed study.",
              "Development result only; evaluation partition remains untouched.",
              "No external-transfer or calibration claim."]}
    (args.output / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (args.output / "dev_scores.csv").open("w", newline="", encoding="utf-8") as f:
        writer=csv.writer(f); writer.writerow(["utterance_id", "attack_id", "label_bonafide", "score_bonafide"])
        writer.writerows(zip(best_dev["utterances"], best_dev["attacks"], best_dev["labels"], best_dev["scores"]))
    print(json.dumps({k:v for k,v in report.items() if k != "history"}, indent=2))


if __name__ == "__main__": main()


"""Small spectrogram CNN with masked temporal attention pooling."""
from __future__ import annotations

import torch
from torch import nn


class Branch(nn.Module):
    def __init__(self, in_channels: int = 1):
        super().__init__()
        layers = []
        channels = in_channels
        for out in (16, 32, 64):
            layers += [nn.Conv2d(channels, out, 3, padding=1, bias=False),
                       nn.BatchNorm2d(out), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            channels = out
        self.features = nn.Sequential(*layers)
        self.attention = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor):
        y = self.features(x)
        seq = y.mean(dim=2).transpose(1, 2)  # batch, time, channels
        valid = lengths
        for _ in range(3):
            valid = torch.div(valid, 2, rounding_mode="floor")
        valid = valid.clamp(min=1, max=seq.shape[1])
        mask = torch.arange(seq.shape[1], device=seq.device)[None, :] < valid[:, None]
        weights = self.attention(seq).squeeze(-1).masked_fill(~mask, -1e4).softmax(dim=1)
        return torch.sum(seq * weights.unsqueeze(-1), dim=1)


class SpectralSpoofCNN(nn.Module):
    """Mode is fusion, mel, or lfcc."""
    def __init__(self, mode: str = "fusion"):
        super().__init__()
        if mode not in {"fusion", "mel", "lfcc"}:
            raise ValueError(f"Unsupported model mode: {mode}")
        self.mode = mode
        self.mel_branch = Branch() if mode in {"fusion", "mel"} else None
        self.lfcc_branch = Branch() if mode in {"fusion", "lfcc"} else None
        n = 128 if mode == "fusion" else 64
        self.head = nn.Sequential(nn.Linear(n, 64), nn.ReLU(inplace=True),
                                  nn.Dropout(0.3), nn.Linear(64, 1))

    def forward(self, mel, lfcc, lengths):
        if self.mode == "fusion":
            emb = torch.cat([self.mel_branch(mel, lengths), self.lfcc_branch(lfcc, lengths)], dim=1)
        elif self.mode == "lfcc":
            emb = self.lfcc_branch(lfcc, lengths)
        else:
            emb = self.mel_branch(mel, lengths)
        return self.head(emb).squeeze(1)


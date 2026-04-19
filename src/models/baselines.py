"""
Baseline architectures against which FNO1d is benchmarked.

  MLP1d   — pointwise feed-forward, no spatial mixing. Serves as a naive
            baseline that cannot resolve global structure.
  CNN1d   — 1D convolutional ResNet with periodic (circular) padding. A
            strong locally-aware baseline that is, unlike FNO, tied to the
            resolution seen during training.
"""

from __future__ import annotations
import torch
import torch.nn as nn


class MLP1d(nn.Module):
    def __init__(self, n_x: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_x, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, n_x),
        )

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        return self.net(u)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class CircularConv1d(nn.Module):
    """1D conv with periodic padding (since Burgers has periodic BC)."""
    def __init__(self, in_c, out_c, k):
        super().__init__()
        self.pad = (k - 1) // 2
        self.conv = nn.Conv1d(in_c, out_c, k, padding=0)

    def forward(self, x):
        x = torch.nn.functional.pad(x, (self.pad, self.pad), mode="circular")
        return self.conv(x)


class ResBlock(nn.Module):
    def __init__(self, c, k=5):
        super().__init__()
        self.c1 = CircularConv1d(c, c, k)
        self.c2 = CircularConv1d(c, c, k)
        self.act = nn.GELU()

    def forward(self, x):
        h = self.act(self.c1(x))
        h = self.c2(h)
        return self.act(x + h)


class CNN1d(nn.Module):
    def __init__(self, width: int = 48, n_blocks: int = 4, k: int = 5):
        super().__init__()
        self.lift = CircularConv1d(2, width, k)
        self.blocks = nn.Sequential(*[ResBlock(width, k) for _ in range(n_blocks)])
        self.project = nn.Sequential(
            CircularConv1d(width, 128, 1), nn.GELU(), CircularConv1d(128, 1, 1)
        )

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        B, N = u.shape
        x_grid = torch.linspace(0.0, 1.0, N, device=u.device).expand(B, N)
        z = torch.stack([u, x_grid], dim=1)
        z = self.lift(z)
        z = self.blocks(z)
        z = self.project(z)
        return z.squeeze(1)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

"""
1D Fourier Neural Operator (FNO1d) following Li et al. (2021).

A Fourier layer performs a parameterised linear operation in spectral space,
truncated to the lowest n_modes Fourier coefficients, added to a pointwise
linear (W) applied in physical space. This gives a discretisation-invariant
integral kernel operator.
"""

from __future__ import annotations
import torch
import torch.nn as nn


class SpectralConv1d(nn.Module):
    """Parameterised integral kernel in Fourier space, truncated to n_modes."""

    def __init__(self, in_channels: int, out_channels: int, n_modes: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.n_modes = n_modes
        scale = 1.0 / (in_channels * out_channels)
        # complex weights parameterised as pairs of real tensors
        self.weight = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, n_modes, 2)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C_in, N)
        B, C, N = x.shape
        x_ft = torch.fft.rfft(x, dim=-1)                     # (B, C, N//2 + 1)
        k_keep = min(self.n_modes, x_ft.shape[-1])
        weight = torch.view_as_complex(self.weight)          # (C_in, C_out, n_modes)
        out_ft = torch.zeros(B, self.out_channels, x_ft.shape[-1],
                             dtype=torch.cfloat, device=x.device)
        out_ft[:, :, :k_keep] = torch.einsum(
            "bix,iox->box", x_ft[:, :, :k_keep], weight[:, :, :k_keep]
        )
        x = torch.fft.irfft(out_ft, n=N, dim=-1)
        return x


class FNOBlock(nn.Module):
    """Fourier layer + pointwise linear skip, GELU activation."""

    def __init__(self, channels: int, n_modes: int):
        super().__init__()
        self.spectral = SpectralConv1d(channels, channels, n_modes)
        self.linear = nn.Conv1d(channels, channels, 1)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.spectral(x) + self.linear(x))


class FNO1d(nn.Module):
    """
    FNO1d: lift -> n_layers Fourier blocks -> project.

    Input:  (B, N) function values of u0.
    Output: (B, N) predicted u at time T.
    The positional coordinate x is concatenated as an extra channel, so the
    lifting operates on a 2-channel signal.
    """

    def __init__(self, n_modes: int = 12, width: int = 32, n_layers: int = 4):
        super().__init__()
        self.n_modes = n_modes
        self.width = width
        self.n_layers = n_layers
        self.lift = nn.Conv1d(2, width, 1)
        self.blocks = nn.ModuleList([FNOBlock(width, n_modes) for _ in range(n_layers)])
        self.project = nn.Sequential(
            nn.Conv1d(width, 128, 1), nn.GELU(), nn.Conv1d(128, 1, 1)
        )

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        # u: (B, N). Attach x-grid as second channel.
        B, N = u.shape
        x_grid = torch.linspace(0.0, 1.0, N, device=u.device).expand(B, N)
        z = torch.stack([u, x_grid], dim=1)                  # (B, 2, N)
        z = self.lift(z)
        for block in self.blocks:
            z = block(z)
        z = self.project(z)
        return z.squeeze(1)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

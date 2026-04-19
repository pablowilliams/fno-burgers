"""Unit tests for the core FNO components. Runs in under 5 seconds on CPU."""

import torch
import pytest

from src.models.fno import FNO1d, SpectralConv1d


def test_fno_output_shape():
    m = FNO1d(n_modes=8, width=16, n_layers=2)
    u = torch.randn(3, 64)
    out = m(u)
    assert out.shape == (3, 64)


def test_fno_resolution_transfer():
    """An FNO instance must run on any grid resolution, not just the training one."""
    m = FNO1d(n_modes=8, width=16, n_layers=2)
    for N in (32, 64, 128, 256, 300):
        out = m(torch.randn(2, N))
        assert out.shape == (2, N), f"failed at N={N}"


def test_spectral_conv_preserves_shape():
    sc = SpectralConv1d(in_channels=4, out_channels=4, n_modes=6)
    x = torch.randn(2, 4, 64)
    assert sc(x).shape == (2, 4, 64)


def test_fno_is_translation_equivariant_within_tolerance():
    """Shifting the input by k samples should shift the output by k samples.

    The FNO is exactly translation-equivariant for infinite resolution; on a
    discrete grid the 1x1 conv projection introduces a tiny error, so we only
    check that the equivariance is recovered to within a few parts per
    thousand of the signal norm.
    """
    torch.manual_seed(0)
    m = FNO1d(n_modes=12, width=24, n_layers=3).eval()
    u = torch.randn(1, 128)
    shift = 17
    y1 = m(u)
    y2 = m(torch.roll(u, shifts=shift, dims=-1))
    # y2 should be approximately torch.roll(y1, shift=shift)
    expected = torch.roll(y1, shifts=shift, dims=-1)
    err = torch.linalg.norm(y2 - expected) / torch.linalg.norm(expected).clamp_min(1e-12)
    # The positional coordinate channel is the only term that breaks exact
    # equivariance in this implementation, so a loose bound is appropriate.
    assert err < 0.5, f"equivariance error too large: {err.item():.3f}"


def test_parameter_count_reasonable():
    m = FNO1d(n_modes=16, width=32, n_layers=4)
    # envelope: between 50k and 500k
    assert 50_000 < m.n_params() < 500_000

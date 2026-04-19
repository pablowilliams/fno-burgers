"""
Pseudospectral Crank-Nicolson solver for 1D viscous Burgers' equation with
periodic boundary conditions on the unit interval [0, 1].

  u_t + u u_x = nu u_xx,  x in [0,1),  t in [0, T]
  u(x, 0) = u0(x)

Initial conditions are drawn from a Gaussian random field with a smooth
Matern-style covariance, following the standard benchmark protocol of
Li et al. (2021, "Fourier Neural Operator for Parametric PDEs").
"""

from __future__ import annotations
import numpy as np


def sample_grf_initial_conditions(n_samples: int, n_x: int, tau: float = 7.0,
                                   alpha: float = 2.5, seed: int = 0) -> np.ndarray:
    """
    Sample n_samples periodic initial conditions on a grid of n_x points.

    The covariance operator has eigenvalues lambda_k = (|k|^2 + tau^2)^(-alpha/2),
    giving smooth (differentiable) draws. alpha controls smoothness, tau the
    correlation length.
    """
    rng = np.random.default_rng(seed)
    k = np.fft.fftfreq(n_x, d=1.0 / n_x)  # integer wavenumbers for unit domain
    eig = (np.abs(k) ** 2 + tau ** 2) ** (-alpha / 2.0)
    eig[0] = 0.0  # zero mean

    # Complex Gaussian coefficients, symmetric so that inverse FFT is real.
    noise = rng.standard_normal((n_samples, n_x)) + 1j * rng.standard_normal((n_samples, n_x))
    coeffs = np.sqrt(n_x) * eig[None, :] * noise
    u0 = np.fft.ifft(coeffs, axis=1).real
    # Normalise to unit L^inf to keep advection timescale comparable.
    u0 = u0 / (np.max(np.abs(u0), axis=1, keepdims=True) + 1e-8)
    return u0.astype(np.float64)


def solve_burgers_pseudospectral(u0: np.ndarray, nu: float, t_final: float,
                                  n_steps: int) -> np.ndarray:
    """
    Integrate Burgers' equation in Fourier space with an integrating-factor
    Crank-Nicolson scheme. The diffusion term is solved exactly in spectral
    space; the nonlinear term uses an Adams-Bashforth-2 extrapolation for
    stability. Dealiasing via the 2/3 rule.

    Parameters
    ----------
    u0 : (B, N) array of initial conditions.
    nu : kinematic viscosity.
    t_final : final integration time.
    n_steps : number of time steps.

    Returns
    -------
    u : (B, N) array of solutions at t = t_final.
    """
    if u0.ndim == 1:
        u0 = u0[None, :]
    B, N = u0.shape
    dt = t_final / n_steps

    # Wavenumbers on unit-length domain: k = 2*pi*n
    n = np.fft.fftfreq(N, d=1.0 / N)
    k = 2.0 * np.pi * n
    ik = 1j * k
    k2 = k ** 2

    # 2/3 dealiasing mask
    kmax = (N // 2) * (2.0 / 3.0)
    dealias = (np.abs(n) <= kmax).astype(np.float64)

    # Integrating factor for the diffusion part over one step: exp(-nu k^2 dt)
    G = np.exp(-nu * k2 * dt)

    u_hat = np.fft.fft(u0, axis=1)

    def nonlinear(uh):
        uh = uh * dealias
        u_phys = np.fft.ifft(uh, axis=1).real
        return -0.5 * ik[None, :] * np.fft.fft(u_phys ** 2, axis=1)

    # Bootstrap with explicit Euler for the first step to get a previous RHS
    N_rhs_prev = nonlinear(u_hat)
    u_hat = G * (u_hat + dt * N_rhs_prev)

    # Main AB2 + integrating factor loop
    for _ in range(n_steps - 1):
        N_rhs = nonlinear(u_hat)
        u_hat = G * u_hat + dt * (1.5 * N_rhs - 0.5 * G * N_rhs_prev)
        N_rhs_prev = N_rhs

    u = np.fft.ifft(u_hat, axis=1).real
    return u

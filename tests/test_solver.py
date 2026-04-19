"""Tests for the pseudospectral Burgers solver."""

import numpy as np
from src.data.burgers_solver import sample_grf_initial_conditions, solve_burgers_pseudospectral


def test_grf_shape_and_bounds():
    u0 = sample_grf_initial_conditions(n_samples=5, n_x=64, tau=7.0, alpha=2.5, seed=42)
    assert u0.shape == (5, 64)
    # normalised to unit sup norm
    assert np.max(np.abs(u0)) <= 1.0 + 1e-6


def test_solver_preserves_mass_for_zero_mean_input():
    """Burgers on a torus conserves total mass exactly."""
    u0 = sample_grf_initial_conditions(n_samples=3, n_x=128, seed=0)
    u1 = solve_burgers_pseudospectral(u0, nu=0.01, t_final=0.5, n_steps=1000)
    assert np.allclose(u0.mean(-1), u1.mean(-1), atol=1e-6)


def test_solver_dissipates_energy():
    """Positive viscosity must strictly decrease kinetic energy."""
    u0 = sample_grf_initial_conditions(n_samples=3, n_x=128, seed=0)
    e0 = 0.5 * np.mean(u0 ** 2, axis=-1)
    u1 = solve_burgers_pseudospectral(u0, nu=0.01, t_final=0.3, n_steps=600)
    e1 = 0.5 * np.mean(u1 ** 2, axis=-1)
    assert np.all(e1 <= e0 + 1e-8)


def test_solver_is_time_reversible_for_zero_viscosity_sanity():
    """Very low viscosity + very short time should barely change the field."""
    u0 = sample_grf_initial_conditions(n_samples=2, n_x=128, seed=1)
    u_short = solve_burgers_pseudospectral(u0, nu=1e-6, t_final=1e-4, n_steps=10)
    # Should be nearly identical to u0
    assert np.allclose(u_short, u0, atol=1e-2)

"""
Generate training and test datasets of (u0, u_T) pairs for the
1D viscous Burgers operator with periodic BC on [0, 1].

Saves an .npz file at data_cache/burgers_nu{nu}_N{n_x}.npz with keys:
    u0     : (n_total, n_x)  initial conditions
    uT     : (n_total, n_x)  solution at t = T
    x      : (n_x,)          grid
    meta   : dict of scalars (nu, T, n_steps, tau, alpha, seed)

A separate viscosity-extrapolation test set is produced for each value in
EXTRAP_NUS, stored as burgers_nu{nu}_extrap_N{n_x}.npz.
"""

from __future__ import annotations
import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.burgers_solver import sample_grf_initial_conditions, solve_burgers_pseudospectral


OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data_cache")
os.makedirs(OUT_DIR, exist_ok=True)

# ---- dataset hyperparameters ----
N_TRAIN = 900
N_TEST = 200
N_X = 128                     # spatial resolution
TAU = 7.0                     # GRF correlation scale
ALPHA = 2.5                   # GRF smoothness
NU_TRAIN = 1e-2               # training viscosity
T_FINAL = 1.0                 # final time
N_STEPS = 2000                # integrator steps
SEED = 0

EXTRAP_NUS = [5e-3, 2e-2, 5e-2]    # out-of-distribution viscosities
HI_RES_N_X = 256                   # super-resolution evaluation grid


def _save(path: str, u0: np.ndarray, uT: np.ndarray, x: np.ndarray, meta: dict):
    np.savez_compressed(path, u0=u0.astype(np.float32), uT=uT.astype(np.float32),
                        x=x.astype(np.float32), meta=meta)
    print(f"  wrote {path}  (u0 {u0.shape}, uT {uT.shape})")


def _solve_batch(u0: np.ndarray, nu: float) -> np.ndarray:
    B, N = u0.shape
    # The solver is stable even for small nu with AB2 + dealiasing; batch in chunks.
    out = np.zeros_like(u0)
    chunk = 200
    for i in range(0, B, chunk):
        out[i:i + chunk] = solve_burgers_pseudospectral(
            u0[i:i + chunk], nu=nu, t_final=T_FINAL, n_steps=N_STEPS
        )
    return out


def main():
    x = np.linspace(0.0, 1.0, N_X, endpoint=False)

    # ---- training viscosity, train + test ----
    print(f"[main] generating training split nu = {NU_TRAIN}, N_x = {N_X}")
    u0_tr = sample_grf_initial_conditions(N_TRAIN, N_X, tau=TAU, alpha=ALPHA, seed=SEED)
    u0_te = sample_grf_initial_conditions(N_TEST, N_X, tau=TAU, alpha=ALPHA, seed=SEED + 1)
    uT_tr = _solve_batch(u0_tr, NU_TRAIN)
    uT_te = _solve_batch(u0_te, NU_TRAIN)

    meta = dict(nu=NU_TRAIN, T=T_FINAL, n_steps=N_STEPS, tau=TAU, alpha=ALPHA,
                seed=SEED, n_train=N_TRAIN, n_test=N_TEST, n_x=N_X)
    _save(os.path.join(OUT_DIR, f"burgers_nu{NU_TRAIN}_N{N_X}.npz"),
          np.concatenate([u0_tr, u0_te]),
          np.concatenate([uT_tr, uT_te]), x, meta)

    # ---- resolution transfer: evaluate at a higher resolution ----
    print(f"[main] generating super-resolution test at N_x = {HI_RES_N_X}")
    x_hi = np.linspace(0.0, 1.0, HI_RES_N_X, endpoint=False)
    u0_hi = sample_grf_initial_conditions(N_TEST, HI_RES_N_X, tau=TAU, alpha=ALPHA, seed=SEED + 2)
    uT_hi = _solve_batch(u0_hi, NU_TRAIN)
    meta_hi = dict(meta); meta_hi.update(n_x=HI_RES_N_X, split="super_res")
    _save(os.path.join(OUT_DIR, f"burgers_nu{NU_TRAIN}_N{HI_RES_N_X}.npz"),
          u0_hi, uT_hi, x_hi, meta_hi)

    # ---- viscosity extrapolation test sets ----
    for nu in EXTRAP_NUS:
        print(f"[main] generating extrapolation test nu = {nu}")
        u0 = sample_grf_initial_conditions(N_TEST, N_X, tau=TAU, alpha=ALPHA, seed=SEED + 10 + int(nu * 1e6))
        uT = _solve_batch(u0, nu)
        meta_e = dict(meta); meta_e.update(nu=nu, split=f"extrap_nu_{nu}")
        _save(os.path.join(OUT_DIR, f"burgers_nu{nu}_extrap_N{N_X}.npz"), u0, uT, x, meta_e)

    print("[main] done.")


if __name__ == "__main__":
    main()

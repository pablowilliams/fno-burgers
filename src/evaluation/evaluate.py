"""
Evaluate trained models on:

  - in-distribution test set at N_x = 128
  - super-resolution test set at N_x = 256 (zero-shot on FNO)
  - out-of-distribution viscosity test sets (nu in {0.005, 0.02, 0.05})

Writes a JSON summary to results/eval_summary.json that the figures module reads.
"""

from __future__ import annotations
import json, os
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.models.fno import FNO1d
from src.models.baselines import MLP1d, CNN1d
from src.training.train import relative_l2, load_split

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(REPO, "data_cache")
RES  = os.path.join(REPO, "results")


def build(name: str, n_x: int, state: dict):
    if name == "fno":
        m = FNO1d(n_modes=16, width=32, n_layers=4)
    elif name == "cnn":
        m = CNN1d(width=48, n_blocks=4, k=5)
    elif name == "mlp":
        m = MLP1d(n_x=n_x, hidden=256)
    m.load_state_dict(state); m.eval()
    return m


def evaluate_on(model, u0, uT):
    dl = DataLoader(TensorDataset(u0, uT), batch_size=64, shuffle=False)
    errs, preds = [], []
    with torch.no_grad():
        for a, b in dl:
            p = model(a)
            preds.append(p.numpy())
            num = torch.linalg.norm(p - b, dim=-1).numpy()
            den = torch.linalg.norm(b, dim=-1).clamp_min(1e-10).numpy()
            errs.append(num / den)
    errs = np.concatenate(errs)
    preds = np.concatenate(preds, axis=0)
    return errs, preds


def spectral_error(pred: np.ndarray, true: np.ndarray):
    """Mean squared error per wavenumber, averaged over samples."""
    pk = np.fft.rfft(pred, axis=-1)
    tk = np.fft.rfft(true, axis=-1)
    return np.mean(np.abs(pk - tk) ** 2, axis=0)


def main():
    # ---- load test data, ID ----
    (_, _), (u0_te, uT_te) = load_split(os.path.join(DATA, "burgers_nu0.01_N128.npz"), 900, 200)
    # ---- load test data, super-res ----
    d256 = np.load(os.path.join(DATA, "burgers_nu0.01_N256.npz"), allow_pickle=True)
    u0_256 = torch.from_numpy(d256["u0"]).float()
    uT_256 = torch.from_numpy(d256["uT"]).float()

    # ---- load test data, extrapolation ----
    extrap = {}
    for nu in [0.005, 0.02, 0.05]:
        d = np.load(os.path.join(DATA, f"burgers_nu{nu}_extrap_N128.npz"), allow_pickle=True)
        extrap[str(nu)] = (torch.from_numpy(d["u0"]).float(), torch.from_numpy(d["uT"]).float())

    summary = {}
    for name in ["fno", "cnn", "mlp"]:
        ckpt = torch.load(os.path.join(RES, f"model_{name}.pt"), weights_only=False)
        n_x = ckpt["n_x"]
        model = build(name, n_x, ckpt["state_dict"])

        # in-distribution
        errs_id, preds_id = evaluate_on(model, u0_te, uT_te)
        spec_id = spectral_error(preds_id, uT_te.numpy())

        # super-resolution (FNO only — CNN/MLP are tied to training n_x)
        if name == "fno":
            errs_sr, preds_sr = evaluate_on(model, u0_256, uT_256)
            spec_sr = spectral_error(preds_sr, uT_256.numpy())
        else:
            errs_sr, preds_sr, spec_sr = None, None, None

        # viscosity extrapolation
        extrap_errs = {}
        for k, (a, b) in extrap.items():
            errs_ex, _ = evaluate_on(model, a, b)
            extrap_errs[k] = {"mean": float(errs_ex.mean()),
                              "median": float(np.median(errs_ex)),
                              "p90": float(np.quantile(errs_ex, 0.90))}

        summary[name] = {
            "n_params": int(ckpt["n_params"]),
            "id_rel_l2_mean":  float(errs_id.mean()),
            "id_rel_l2_median": float(np.median(errs_id)),
            "id_rel_l2_p90":   float(np.quantile(errs_id, 0.90)),
            "extrap": extrap_errs,
            "super_res_rel_l2_mean": float(errs_sr.mean()) if errs_sr is not None else None,
        }
        # persist arrays for figures
        np.savez(os.path.join(RES, f"eval_{name}.npz"),
                 errs_id=errs_id,
                 preds_id=preds_id,
                 true_id=uT_te.numpy(),
                 u0_id=u0_te.numpy(),
                 spec_id=spec_id,
                 errs_sr=errs_sr if errs_sr is not None else np.array([]),
                 spec_sr=spec_sr if spec_sr is not None else np.array([]),
                 preds_sr=preds_sr if preds_sr is not None else np.array([]),
                 true_sr=uT_256.numpy() if name == "fno" else np.array([]),
                 u0_sr=u0_256.numpy() if name == "fno" else np.array([]))

    with open(os.path.join(RES, "eval_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

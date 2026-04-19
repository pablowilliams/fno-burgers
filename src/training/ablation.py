"""
Ablation sweeps: number of Fourier modes, random seeds.

Writes per-run history JSONs to results/ablation/.
"""

from __future__ import annotations
import argparse, json, os, time
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.models.fno import FNO1d
from src.training.train import relative_l2, load_split

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(REPO, "data_cache")
OUT = os.path.join(REPO, "results", "ablation")
os.makedirs(OUT, exist_ok=True)


def train_one(n_modes: int, seed: int, epochs: int = 60, width: int = 32, n_layers: int = 4):
    torch.manual_seed(seed); np.random.seed(seed)
    (u0_tr, uT_tr), (u0_te, uT_te) = load_split(
        os.path.join(DATA, "burgers_nu0.01_N128.npz"), 900, 200
    )
    dl_tr = DataLoader(TensorDataset(u0_tr, uT_tr), batch_size=32, shuffle=True)
    dl_te = DataLoader(TensorDataset(u0_te, uT_te), batch_size=32, shuffle=False)
    model = FNO1d(n_modes=n_modes, width=width, n_layers=n_layers)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    hist = {"train_rel_l2": [], "test_rel_l2": []}
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        tr, nb = 0.0, 0
        for u0, uT in dl_tr:
            pred = model(u0); loss = relative_l2(pred, uT)
            opt.zero_grad(); loss.backward(); opt.step()
            tr += loss.item(); nb += 1
        tr /= nb
        model.eval()
        te, nb = 0.0, 0
        with torch.no_grad():
            for u0, uT in dl_te:
                te += relative_l2(model(u0), uT).item(); nb += 1
        te /= nb
        hist["train_rel_l2"].append(tr); hist["test_rel_l2"].append(te)
        sched.step()

    hist["elapsed_sec"] = time.time() - t0
    hist["n_modes"] = n_modes; hist["seed"] = seed
    hist["n_params"] = model.n_params()
    hist["final_train"] = hist["train_rel_l2"][-1]
    hist["final_test"]  = hist["test_rel_l2"][-1]
    return hist, model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["modes", "seeds"], required=True)
    ap.add_argument("--epochs", type=int, default=60)
    args = ap.parse_args()

    if args.mode == "modes":
        for n_modes in [4, 8, 16, 24]:
            print(f"[modes] n_modes = {n_modes}")
            hist, _ = train_one(n_modes=n_modes, seed=0, epochs=args.epochs)
            print(f"  final test rel-L2 = {hist['final_test']:.4f}  params = {hist['n_params']:,}")
            with open(os.path.join(OUT, f"modes_{n_modes}.json"), "w") as f:
                json.dump(hist, f)

    elif args.mode == "seeds":
        for seed in [1, 2]:
            print(f"[seeds] seed = {seed}")
            hist, _ = train_one(n_modes=16, seed=seed, epochs=args.epochs)
            print(f"  final test rel-L2 = {hist['final_test']:.4f}")
            with open(os.path.join(OUT, f"seed_{seed}.json"), "w") as f:
                json.dump(hist, f)


if __name__ == "__main__":
    main()

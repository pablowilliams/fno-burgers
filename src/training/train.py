"""
Training driver for FNO1d and baselines on the Burgers dataset.

Run:
    python3 -m src.training.train --model fno --epochs 80
    python3 -m src.training.train --model cnn --epochs 80
    python3 -m src.training.train --model mlp --epochs 80
"""

from __future__ import annotations
import argparse, json, os, time
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.models.fno import FNO1d
from src.models.baselines import MLP1d, CNN1d

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(REPO, "data_cache")
RES  = os.path.join(REPO, "results")
os.makedirs(RES, exist_ok=True)


def relative_l2(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean relative L2 error per sample (batched)."""
    num = torch.linalg.norm(pred - target, dim=-1)
    den = torch.linalg.norm(target, dim=-1).clamp_min(1e-10)
    return (num / den).mean()


def load_split(path: str, n_train: int, n_test: int):
    d = np.load(path, allow_pickle=True)
    u0 = torch.from_numpy(d["u0"]).float()
    uT = torch.from_numpy(d["uT"]).float()
    return (u0[:n_train], uT[:n_train]), (u0[n_train:n_train + n_test], uT[n_train:n_train + n_test])


def build_model(name: str, n_x: int):
    if name == "fno":
        return FNO1d(n_modes=16, width=32, n_layers=4)
    if name == "cnn":
        return CNN1d(width=48, n_blocks=4, k=5)
    if name == "mlp":
        return MLP1d(n_x=n_x, hidden=256)
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["fno", "cnn", "mlp"], required=True)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--n-train", type=int, default=900)
    ap.add_argument("--n-test", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default=os.path.join(DATA, "burgers_nu0.01_N128.npz"))
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = "cpu"
    torch.set_num_threads(max(1, os.cpu_count() or 2))

    (u0_tr, uT_tr), (u0_te, uT_te) = load_split(args.data, args.n_train, args.n_test)
    n_x = u0_tr.shape[-1]

    train_dl = DataLoader(TensorDataset(u0_tr, uT_tr), batch_size=args.batch, shuffle=True, drop_last=False)
    test_dl  = DataLoader(TensorDataset(u0_te, uT_te), batch_size=args.batch, shuffle=False)

    model = build_model(args.model, n_x).to(device)
    n_params = model.n_params()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    history = {"train_rel_l2": [], "test_rel_l2": [], "train_mse": [], "test_mse": [],
               "epoch_time": [], "lr": []}

    print(f"[{args.model}] n_params = {n_params:,}   n_train = {len(u0_tr)}   n_x = {n_x}")

    for ep in range(args.epochs):
        t0 = time.time()
        model.train()
        tr_rel, tr_mse, n_b = 0.0, 0.0, 0
        for u0, uT in train_dl:
            u0, uT = u0.to(device), uT.to(device)
            pred = model(u0)
            mse = torch.nn.functional.mse_loss(pred, uT)
            rel = relative_l2(pred, uT)
            opt.zero_grad(); rel.backward(); opt.step()
            tr_rel += rel.item(); tr_mse += mse.item(); n_b += 1
        tr_rel /= n_b; tr_mse /= n_b

        model.eval()
        te_rel, te_mse, n_b = 0.0, 0.0, 0
        with torch.no_grad():
            for u0, uT in test_dl:
                u0, uT = u0.to(device), uT.to(device)
                pred = model(u0)
                te_rel += relative_l2(pred, uT).item()
                te_mse += torch.nn.functional.mse_loss(pred, uT).item(); n_b += 1
        te_rel /= n_b; te_mse /= n_b

        dt = time.time() - t0
        history["train_rel_l2"].append(tr_rel); history["test_rel_l2"].append(te_rel)
        history["train_mse"].append(tr_mse);    history["test_mse"].append(te_mse)
        history["epoch_time"].append(dt);       history["lr"].append(opt.param_groups[0]["lr"])

        if ep % 5 == 0 or ep == args.epochs - 1:
            print(f"  ep {ep:3d}  train rel-L2 {tr_rel:.4f}  test rel-L2 {te_rel:.4f}  ({dt:.1f}s)")
        sched.step()

    # save
    tag = args.model
    torch.save({"state_dict": model.state_dict(), "n_params": n_params,
                "args": vars(args), "n_x": n_x},
               os.path.join(RES, f"model_{tag}.pt"))
    with open(os.path.join(RES, f"history_{tag}.json"), "w") as f:
        json.dump(history, f)
    print(f"[{args.model}] final test rel-L2 = {history['test_rel_l2'][-1]:.4f}")
    return history


if __name__ == "__main__":
    main()

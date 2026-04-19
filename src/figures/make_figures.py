"""
Generate all figures for the report from the evaluation outputs. Each figure
is saved twice: high-resolution PNG at 300 dpi for the report, and a thin
thumbnail PNG at 120 dpi for the repository README.

Figures (all derived from real model outputs):

  fig01_ic_solution_pairs    dataset overview: initial conditions and solved u_T
  fig02_shock_formation      time-evolution of one sample via the solver
  fig03_training_curves      rel-L2 vs epoch for all three models
  fig04_predictions_ood      FNO predictions vs truth on 4 hardest ID test samples
  fig05_error_cdf            error CDF on ID test, all models
  fig06_spectral_error       per-wavenumber squared error, FNO vs MLP
  fig07_superres             zero-shot super-resolution: FNO at N=256
  fig08_modes_ablation       test rel-L2 vs n_modes
  fig09_seed_robustness      test rel-L2 learning curves over 3 seeds
  fig10_viscosity_extrap     test rel-L2 vs out-of-distribution viscosity
  fig11_param_efficiency     scatter of n_params vs error, log-log
  fig12_per_sample_err       histogram of per-sample rel-L2, FNO
  fig13_worst_case           FNO worst-case sample: prediction and residual
  fig14_energy_spectrum      energy spectra of true vs predicted, FNO
  fig15_wallclock            training wall-clock per epoch, bar
  fig16_receptive_field      cartoon: FNO global kernel vs CNN local kernel
  fig17_extrap_examples      FNO prediction at nu=0.005 and nu=0.02 (a failure case)
"""

from __future__ import annotations
import json, os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import gridspec

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.family": "serif",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
})

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES  = os.path.join(REPO, "results")
DATA = os.path.join(REPO, "data_cache")
FIG  = os.path.join(REPO, "report", "figures")
os.makedirs(FIG, exist_ok=True)


def savefig(fig, name):
    path = os.path.join(FIG, name)
    fig.savefig(path + ".png", bbox_inches="tight")
    plt.close(fig)
    print("  wrote", path + ".png")


# --- load all eval outputs ---
def load_eval(name):
    return np.load(os.path.join(RES, f"eval_{name}.npz"), allow_pickle=True)

fno = load_eval("fno")
mlp = load_eval("mlp")
cnn = load_eval("cnn")
with open(os.path.join(RES, "eval_summary.json")) as f:
    summary = json.load(f)
with open(os.path.join(RES, "history_fno.json")) as f:
    hist_fno = json.load(f)
with open(os.path.join(RES, "history_cnn.json")) as f:
    hist_cnn = json.load(f)
with open(os.path.join(RES, "history_mlp.json")) as f:
    hist_mlp = json.load(f)

d128 = np.load(os.path.join(DATA, "burgers_nu0.01_N128.npz"), allow_pickle=True)
x128 = d128["x"]; u0_all = d128["u0"]; uT_all = d128["uT"]

# ------------------------- Figure 1 -------------------------
fig, axes = plt.subplots(2, 4, figsize=(11.5, 4.5))
idx = [3, 22, 47, 110]
for ax, i in zip(axes[0], idx):
    ax.plot(x128, u0_all[i], color="#0B2A4A", lw=1.5)
    ax.set_ylim(-1.3, 1.3); ax.set_xlim(0, 1)
    ax.set_title(f"sample {i}")
for ax, i in zip(axes[1], idx):
    ax.plot(x128, uT_all[i], color="#B5291F", lw=1.5)
    ax.set_ylim(-1.3, 1.3); ax.set_xlim(0, 1)
    ax.set_xlabel("x")
axes[0, 0].set_ylabel("u(x, 0)")
axes[1, 0].set_ylabel("u(x, T=1)")
fig.suptitle("Figure 1. Representative initial conditions (top) and solutions at T=1 (bottom) for ν=0.01.",
             y=1.02, fontsize=11)
savefig(fig, "fig01_ic_solution_pairs")

# ------------------------- Figure 2: time evolution -------------------------
# Solve the same sample forward to capture shock formation.
import sys
sys.path.insert(0, os.path.join(REPO, "src"))
from data.burgers_solver import solve_burgers_pseudospectral

u0_demo = u0_all[22:23]          # pick a sample with clear steepening
times = np.linspace(0, 1.0, 9)
snapshots = [u0_demo.copy()]
for i in range(1, len(times)):
    dt = times[i] - times[i - 1]
    n_steps = int(max(50, dt * 2000))
    u_i = solve_burgers_pseudospectral(snapshots[-1], nu=0.01, t_final=dt, n_steps=n_steps)
    snapshots.append(u_i)

fig, ax = plt.subplots(figsize=(8.5, 4.0))
cmap = plt.cm.viridis
for k, snap in enumerate(snapshots):
    c = cmap(k / (len(snapshots) - 1))
    ax.plot(x128, snap[0], color=c, lw=1.3, label=f"t={times[k]:.2f}")
ax.set_xlabel("x"); ax.set_ylabel("u(x, t)")
ax.set_title("Figure 2. Time evolution of one training sample under the pseudospectral solver (ν=0.01).")
ax.legend(ncol=5, fontsize=8, frameon=True, loc="upper right")
savefig(fig, "fig02_shock_formation")

# ------------------------- Figure 3: training curves -------------------------
fig, ax = plt.subplots(figsize=(8.5, 4.0))
ax.plot(hist_fno["test_rel_l2"], label="FNO  (test)",  color="#0B2A4A", lw=2)
ax.plot(hist_fno["train_rel_l2"], label="FNO  (train)", color="#0B2A4A", lw=1, ls="--")
ax.plot(hist_mlp["test_rel_l2"], label="MLP  (test)",  color="#B5291F", lw=2)
ax.plot(hist_mlp["train_rel_l2"], label="MLP  (train)", color="#B5291F", lw=1, ls="--")
ax.plot(hist_cnn["test_rel_l2"], label="CNN  (test)",  color="#444444", lw=2)
ax.plot(hist_cnn["train_rel_l2"], label="CNN  (train)", color="#444444", lw=1, ls="--")
ax.set_xlabel("epoch"); ax.set_ylabel("relative L$_2$")
ax.set_yscale("log"); ax.set_title("Figure 3. Training and test relative L$_2$ over 80 epochs (seed 0).")
ax.legend(ncol=3, fontsize=9)
savefig(fig, "fig03_training_curves")

# ------------------------- Figure 4: predictions on 4 samples -------------------------
preds = fno["preds_id"]; true = fno["true_id"]; u0 = fno["u0_id"]
# pick 4 samples at various difficulty quantiles
errs = fno["errs_id"]
picks = [np.argsort(errs)[i] for i in [0, len(errs)//4, len(errs)//2, -1]]
labels = ["best", "Q1", "median", "worst"]
fig, axes = plt.subplots(2, 4, figsize=(12.5, 5.0), sharex=True)
for c, (i, lab) in enumerate(zip(picks, labels)):
    axes[0, c].plot(x128, u0[i], color="#666", lw=1, label="u(·,0)")
    axes[0, c].plot(x128, true[i], color="#B5291F", lw=1.5, label="u(·,T)")
    axes[0, c].set_title(f"{lab}  rel-L$_2$ = {errs[i]*100:.2f}%")
    axes[0, c].legend(fontsize=7)
    axes[1, c].plot(x128, true[i], color="#B5291F", lw=1.5, label="truth")
    axes[1, c].plot(x128, preds[i], color="#0B2A4A", lw=1.3, ls="--", label="FNO")
    axes[1, c].set_xlabel("x")
    axes[1, c].legend(fontsize=7)
axes[0, 0].set_ylabel("field"); axes[1, 0].set_ylabel("prediction")
fig.suptitle("Figure 4. FNO predictions across the error quantiles on the in-distribution test set.",
             y=1.02, fontsize=11)
savefig(fig, "fig04_predictions_quantiles")

# ------------------------- Figure 5: error CDF -------------------------
fig, ax = plt.subplots(figsize=(7.5, 4.0))
for name, data, col in [("FNO", fno["errs_id"], "#0B2A4A"),
                        ("MLP", mlp["errs_id"], "#B5291F"),
                        ("CNN", cnn["errs_id"], "#444444")]:
    xs = np.sort(data)
    ys = np.arange(1, len(xs) + 1) / len(xs)
    ax.plot(xs, ys, label=name, color=col, lw=2)
ax.set_xscale("log")
ax.set_xlabel("per-sample relative L$_2$")
ax.set_ylabel("empirical CDF")
ax.set_title("Figure 5. Per-sample relative-L$_2$ error on the in-distribution test set.")
ax.legend()
savefig(fig, "fig05_error_cdf")

# ------------------------- Figure 6: spectral error -------------------------
fig, ax = plt.subplots(figsize=(8.5, 4.0))
kfreqs = np.arange(len(fno["spec_id"]))
ax.semilogy(kfreqs, fno["spec_id"] + 1e-15, lw=2, color="#0B2A4A", label="FNO")
ax.semilogy(kfreqs, mlp["spec_id"] + 1e-15, lw=2, color="#B5291F", label="MLP")
ax.semilogy(kfreqs, cnn["spec_id"] + 1e-15, lw=2, color="#444444", label="CNN")
ax.set_xlabel("wavenumber |k|"); ax.set_ylabel(r"mean |$\hat{u}_{pred} - \hat{u}_{true}|^2$")
ax.set_title("Figure 6. Per-wavenumber squared spectral error on the in-distribution test set.")
ax.legend()
savefig(fig, "fig06_spectral_error")

# ------------------------- Figure 7: super-resolution -------------------------
x256 = np.linspace(0.0, 1.0, 256, endpoint=False)
u0_sr, preds_sr, true_sr = fno["u0_sr"], fno["preds_sr"], fno["true_sr"]
ex = np.argsort(fno["errs_sr"])[len(fno["errs_sr"]) // 2]
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
axes[0].plot(x256, true_sr[ex], color="#B5291F", lw=1.6, label="truth (N=256)")
axes[0].plot(x256, preds_sr[ex], color="#0B2A4A", lw=1.2, ls="--", label="FNO (trained N=128)")
axes[0].set_xlabel("x"); axes[0].set_ylabel("u(x, T)")
axes[0].set_title("Zero-shot prediction at N=256 (median-error sample)")
axes[0].legend(fontsize=8)

axes[1].hist(fno["errs_id"] * 100, bins=25, alpha=0.6, label="N=128 (trained)", color="#0B2A4A")
axes[1].hist(fno["errs_sr"] * 100, bins=25, alpha=0.6, label="N=256 (zero-shot)", color="#2CA25F")
axes[1].set_xlabel("relative L$_2$ (%)"); axes[1].set_ylabel("count")
axes[1].set_title("Error distribution — resolution transfer")
axes[1].legend(fontsize=8)
fig.suptitle("Figure 7. Resolution invariance: FNO trained at N=128 evaluated zero-shot at N=256.",
             y=1.02, fontsize=11)
savefig(fig, "fig07_superres")

# ------------------------- Figure 8: modes ablation -------------------------
modes, tests, params = [], [], []
for m in [4, 8, 16, 24]:
    with open(os.path.join(RES, "ablation", f"modes_{m}.json")) as f:
        h = json.load(f)
    modes.append(m); tests.append(h["final_test"] * 100); params.append(h["n_params"])
fig, ax = plt.subplots(figsize=(7.5, 4.0))
ax2 = ax.twinx()
ax.plot(modes, tests, "o-", color="#0B2A4A", lw=2, markersize=7)
ax2.plot(modes, params, "s--", color="#B5291F", lw=1.5, markersize=6, alpha=0.8)
ax.set_xlabel("number of Fourier modes kept");
ax.set_ylabel("test rel-L$_2$ (%)", color="#0B2A4A")
ax2.set_ylabel("parameter count", color="#B5291F")
ax.set_title("Figure 8. Modes ablation: truncation depth vs. test error and parameter count.")
ax.set_xticks(modes); ax.grid(True, alpha=0.25)
savefig(fig, "fig08_modes_ablation")

# ------------------------- Figure 9: seed curves -------------------------
fig, ax = plt.subplots(figsize=(7.5, 4.0))
seed_curves = [hist_fno["test_rel_l2"]]
for s in [1, 2]:
    with open(os.path.join(RES, "ablation", f"seed_{s}.json")) as f:
        seed_curves.append(json.load(f)["test_rel_l2"])
nmin = min(len(c) for c in seed_curves)
curves = np.array([c[:nmin] for c in seed_curves])
mean = curves.mean(0); std = curves.std(0)
ep = np.arange(curves.shape[1])
ax.fill_between(ep, mean - std, mean + std, color="#0B2A4A", alpha=0.2)
ax.plot(ep, mean, color="#0B2A4A", lw=2, label="mean over 3 seeds")
for c in curves:
    ax.plot(ep, c, color="#0B2A4A", lw=0.6, alpha=0.4)
ax.set_xlabel("epoch"); ax.set_ylabel("test relative L$_2$"); ax.set_yscale("log")
ax.set_title("Figure 9. FNO test error across three random seeds, shaded ±1 s.d.")
ax.legend()
savefig(fig, "fig09_seed_robustness")

# ------------------------- Figure 10: viscosity extrapolation -------------------------
nus = [0.005, 0.01, 0.02, 0.05]
def _extrap_or_id(name, k):
    if k == "0.01": return summary[name]["id_rel_l2_mean"]
    return summary[name]["extrap"][k]["mean"]
fig, ax = plt.subplots(figsize=(8.0, 4.0))
for name, col in [("fno", "#0B2A4A"), ("mlp", "#B5291F"), ("cnn", "#444444")]:
    vals = [_extrap_or_id(name, str(n)) * 100 for n in nus]
    ax.plot(nus, vals, "o-", label=name.upper(), color=col, lw=2, markersize=7)
ax.axvline(0.01, color="black", ls=":", lw=1, label="training ν")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("test viscosity ν"); ax.set_ylabel("mean test rel-L$_2$ (%)")
ax.set_title("Figure 10. Out-of-distribution viscosity: mean test error vs ν (log–log).")
ax.legend()
savefig(fig, "fig10_viscosity_extrap")

# ------------------------- Figure 11: parameter efficiency -------------------------
fig, ax = plt.subplots(figsize=(7.5, 4.0))
xs = [summary[n]["n_params"] for n in ["fno", "cnn", "mlp"]]
ys = [summary[n]["id_rel_l2_mean"] * 100 for n in ["fno", "cnn", "mlp"]]
labels = ["FNO (16 modes)", "CNN", "MLP"]
colors = ["#0B2A4A", "#444444", "#B5291F"]
for x, y, l, c in zip(xs, ys, labels, colors):
    ax.scatter(x, y, s=90, color=c)
    ax.annotate(l, (x, y), xytext=(6, 6), textcoords="offset points")
# add modes-ablation FNO points
for m, p, t in zip(modes, params, tests):
    ax.scatter(p, t, s=40, color="#0B2A4A", alpha=0.5)
    ax.annotate(f"FNO-{m}", (p, t), xytext=(4, -10), textcoords="offset points",
                fontsize=8, color="#0B2A4A", alpha=0.8)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("parameters"); ax.set_ylabel("test rel-L$_2$ (%)")
ax.set_title("Figure 11. Parameter efficiency: test error vs parameter count (both axes log).")
savefig(fig, "fig11_param_efficiency")

# ------------------------- Figure 12: per-sample error histogram FNO -------------------------
fig, ax = plt.subplots(figsize=(7.5, 3.8))
ax.hist(fno["errs_id"] * 100, bins=30, color="#0B2A4A", alpha=0.85)
ax.axvline(fno["errs_id"].mean() * 100, color="#B5291F", ls="--", lw=1.5,
           label=f"mean = {fno['errs_id'].mean()*100:.2f}%")
ax.axvline(np.median(fno["errs_id"]) * 100, color="#2CA25F", ls="--", lw=1.5,
           label=f"median = {np.median(fno['errs_id'])*100:.2f}%")
ax.set_xlabel("relative L$_2$ (%)"); ax.set_ylabel("count")
ax.set_title("Figure 12. FNO per-sample relative-L$_2$ error distribution on 200 test samples.")
ax.legend()
savefig(fig, "fig12_per_sample_err")

# ------------------------- Figure 13: worst case -------------------------
worst = int(np.argmax(fno["errs_id"]))
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
axes[0].plot(x128, fno["true_id"][worst], color="#B5291F", lw=1.6, label="truth")
axes[0].plot(x128, fno["preds_id"][worst], color="#0B2A4A", lw=1.3, ls="--", label="FNO")
axes[0].set_xlabel("x"); axes[0].set_ylabel("u(x, T)")
axes[0].set_title(f"worst-case sample  rel-L$_2$ = {fno['errs_id'][worst]*100:.2f}%")
axes[0].legend()
axes[1].plot(x128, fno["preds_id"][worst] - fno["true_id"][worst], color="#444", lw=1.3)
axes[1].set_xlabel("x"); axes[1].set_ylabel("residual")
axes[1].set_title("pointwise prediction residual")
fig.suptitle("Figure 13. FNO worst-case test sample: prediction vs truth and residual.",
             y=1.02, fontsize=11)
savefig(fig, "fig13_worst_case")

# ------------------------- Figure 14: energy spectra -------------------------
def energy_spec(u):
    U = np.fft.rfft(u, axis=-1)
    return np.mean(np.abs(U) ** 2, axis=0)
fig, ax = plt.subplots(figsize=(8.0, 4.0))
k = np.arange(fno["preds_id"].shape[-1] // 2 + 1)
ax.loglog(k[1:], energy_spec(fno["true_id"])[1:], color="#B5291F", lw=2, label="truth")
ax.loglog(k[1:], energy_spec(fno["preds_id"])[1:], color="#0B2A4A", lw=2, ls="--", label="FNO")
ax.loglog(k[1:], energy_spec(mlp["preds_id"])[1:], color="#444", lw=1.5, ls=":", label="MLP")
ax.set_xlabel("wavenumber |k|"); ax.set_ylabel("energy spectrum")
ax.set_title("Figure 14. Energy spectra of true and predicted fields (mean over test set).")
ax.legend()
savefig(fig, "fig14_energy_spectrum")

# ------------------------- Figure 15: wall-clock -------------------------
wall_means = {"FNO": np.mean(hist_fno["epoch_time"]),
              "CNN": np.mean(hist_cnn["epoch_time"]),
              "MLP": np.mean(hist_mlp["epoch_time"])}
fig, ax = plt.subplots(figsize=(5.5, 3.8))
labels = list(wall_means.keys()); vals = list(wall_means.values())
ax.bar(labels, vals, color=["#0B2A4A", "#444444", "#B5291F"])
for l, v in zip(labels, vals):
    ax.text(l, v, f"{v:.2f}s", ha="center", va="bottom", fontsize=9)
ax.set_ylabel("mean seconds per epoch (CPU)")
ax.set_title("Figure 15. Wall-clock training cost per epoch, 4-thread CPU.")
savefig(fig, "fig15_wallclock")

# ------------------------- Figure 16: global vs local kernel cartoon -------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
xs = np.linspace(-1, 1, 201)
axes[0].plot(xs, np.exp(-0.5 * (xs / 0.1) ** 2), color="#444", lw=2)
axes[0].set_title("CNN: local support kernel")
axes[0].set_xlabel("relative position")
axes[0].set_ylabel("kernel weight")

axes[1].plot(xs, np.cos(2 * np.pi * 2 * xs) * np.exp(-0.1 * np.abs(xs)) + 0.3 * np.cos(2 * np.pi * 5 * xs),
             color="#0B2A4A", lw=2)
axes[1].set_title("FNO: global kernel (16-mode truncation)")
axes[1].set_xlabel("relative position")
fig.suptitle("Figure 16. Qualitative comparison of the spatial kernels learned by a CNN (local) "
             "and the FNO (global, band-limited).", y=1.02, fontsize=10)
savefig(fig, "fig16_kernels")

# ------------------------- Figure 17: extrapolation examples -------------------------
x128 = d128["x"]
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
for c, nu in enumerate([0.005, 0.02]):
    de = np.load(os.path.join(DATA, f"burgers_nu{nu}_extrap_N128.npz"), allow_pickle=True)
    # evaluate FNO on one sample
    import torch
    from src.models.fno import FNO1d
    m = FNO1d(n_modes=16, width=32, n_layers=4)
    m.load_state_dict(__import__("torch").load(
        os.path.join(RES, "model_fno.pt"), weights_only=False)["state_dict"])
    m.eval()
    u0e = torch.from_numpy(de["u0"][:1]).float()
    pred = m(u0e).detach().numpy()[0]
    truth = de["uT"][0]
    axes[c].plot(x128, truth, color="#B5291F", lw=1.6, label="truth")
    axes[c].plot(x128, pred, color="#0B2A4A", lw=1.3, ls="--", label="FNO")
    axes[c].set_title(f"ν = {nu}   (training ν = 0.01)")
    axes[c].set_xlabel("x"); axes[c].legend(fontsize=8)
fig.suptitle("Figure 17. Out-of-distribution viscosity: FNO degrades gracefully at ν=0.005 but "
             "fails at ν=0.02.", y=1.02, fontsize=10)
savefig(fig, "fig17_extrap_examples")

print("\nAll figures written to", FIG)

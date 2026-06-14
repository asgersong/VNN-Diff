#!/usr/bin/env python
"""Trajectory-variance hallucination metric for the 1D / 2D Gaussian experiments.

Reproduces the detector from Aithal et al., "Understanding Hallucinations in
Diffusion Models through Mode Interpolation": a generated sample's predicted-x0
(x_hat_0) trajectory over the reverse diffusion process has *high variance over
the final steps* exactly when the sample is a hallucination (mode interpolation).

Metric (matches train_toy_filter.py:264-266):
  * 1D: variance of the last K1 x_hat_0 values            (K1 = 15)
  * 2D: variance of the last K2 x_hat_0 values per dimension, then mean over the
        2 dimensions                                       (K2 = 20)

Hallucination label (negligible probability under the real data distribution):
  distance from the *final* generated sample to its nearest training mode
  > N_SIGMA * sigma   (N_SIGMA = 6). sigma is estimated empirically from
  real_dataset.npy; mode centres are the true grid / parsed 1D means.

x_hat_0 trajectories are read from gen_dataset_{g}_predx0.npy when present
(the filter runs); otherwise they are resampled from ddpm_*_gen_{g}.pt
(inference only -- no retraining).

Outputs (per run / generation) in --out:
  <run>__gen{g}_varhist.png       histogram of trajectory variance, split into
                                  in-support vs hallucinated  (the separation)
  <run>__gen{g}_trajectories.png  example x_hat_0 trajectories, hall vs non-hall
  <run>__gen{g}_metric.npz        var, hall mask, nearest-mode distance

Run from INSIDE a tree so that tree's `ddpm_torch` is importable:
  cd external/diffusion-model-hallucination/gaussian_experiments && python hallucination_metric.py
  cd src/vnn_gaussian_experiments                                 && python hallucination_metric.py
"""
import os, re, glob, math, argparse
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ddpm_torch.toy import Decoder, GaussianDiffusion, get_beta_schedule

NOISE = 0.05           # per-component noise std used by the toy datasets
SCALE = 2.0            # Gaussian25 grid scale


# ----------------------------------------------------------------------------- modes / sigma
def modes_and_sigma(run_dir):
    """True mode centres (in the space the samples live in) and an empirical per-
    dimension sigma estimated from the saved real_dataset.npy."""
    name = os.path.basename(run_dir)
    real = np.load(os.path.join(run_dir, "real_dataset.npy"))
    if "gaussian1d" in name:
        m = re.search(r"gaussian1d_\d+_(\d+)_", name)          # ..._<nmodes>_<digits>_...
        means = np.array([float(c) for c in m.group(1)], dtype=np.float64)
        modes = means.reshape(-1, 1)                            # raw space, no normalisation
        X = real.reshape(-1, 1).astype(np.float64)
    else:
        factor = math.sqrt(NOISE ** 2 + SCALE ** 2 * 2.0)      # Gaussian25._calc_stdev ~ 2.829
        grid = SCALE * np.array([(i, j) for i in range(-2, 3) for j in range(-2, 3)], dtype=np.float64)
        modes = grid / factor                                  # normalised grid (25, 2)
        X = real.reshape(-1, 2).astype(np.float64)
    nearest_idx = np.argmin(((X[:, None, :] - modes[None, :, :]) ** 2).sum(-1), axis=1)
    sigma = float((X - modes[nearest_idx]).std())              # pooled per-dim residual std
    return modes, sigma


def label_hallucination(x_gen, modes, sigma, n_sigma):
    X = x_gen.reshape(len(x_gen), -1).astype(np.float64)
    dist = np.sqrt(((X[:, None, :] - modes[None, :, :]) ** 2).sum(-1)).min(axis=1)
    return dist > n_sigma * sigma, dist


# ----------------------------------------------------------------------------- metric
def trajectory_variance(predx0, k):
    tail = predx0[:, -k:]
    if predx0.ndim == 2:                       # 1D: (N, k)
        return np.var(tail, axis=1)
    return np.var(tail, axis=1).mean(axis=1)   # 2D: var over time per dim -> (N,2) -> mean -> (N,)


def auc(scores, labels):
    """P(score[hall] > score[non-hall]) -- 0.5 = no separation, 1.0 = perfect."""
    n1, n0 = int(labels.sum()), int((~labels).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = np.empty(len(scores))
    ranks[np.argsort(scores, kind="mergesort")] = np.arange(1, len(scores) + 1)
    return (ranks[labels].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


# ----------------------------------------------------------------------------- trajectories
def load_or_resample(run_dir, gen, ds, in_features, resample_n, device):
    pf = os.path.join(run_dir, f"gen_dataset_{gen}_predx0.npy")
    xf = os.path.join(run_dir, f"gen_dataset_{gen}_xgen.npy")
    if os.path.exists(pf):
        predx0 = np.load(pf)
        x_gen = np.load(xf) if os.path.exists(xf) else predx0[:, -1]
        n = min(len(predx0), len(x_gen))
        return predx0[:n], x_gen[:n], "saved"
    ck = os.path.join(run_dir, f"ddpm_{ds}_gen_{gen}.pt")
    if not os.path.exists(ck):
        return None, None, None
    betas = get_beta_schedule("linear", beta_start=0.001, beta_end=0.2, timesteps=1000)
    diffusion = GaussianDiffusion(betas=betas, model_mean_type="eps",
                                  model_var_type="fixed-large", loss_type="mse")
    model = Decoder(in_features, 128, 3).to(device)
    state = torch.load(ck, map_location=device, weights_only=False)
    model.load_state_dict(state["model"]); model.eval()
    sample, _, _, pred_x0_all = diffusion.p_sample_save_all(
        denoise_fn=model, shape=(resample_n, in_features), device=device, noise=None)
    predx0 = np.array([p.numpy() for p in pred_x0_all]).transpose(1, 0, 2)   # (n, T, in_features)
    x_gen = sample.cpu().numpy()
    if in_features == 1:
        predx0, x_gen = predx0.reshape(resample_n, -1), x_gen.reshape(resample_n)
    return predx0, x_gen, "resampled"


# ----------------------------------------------------------------------------- plots
def plot_var_hist(var, hall, k, title, out):
    pos = var[var > 0]
    lo = (pos.min() * 0.5) if len(pos) else 1e-12
    v = np.clip(var, lo, None)
    bins = np.logspace(np.log10(lo), np.log10(v.max()), 80)
    plt.figure(figsize=(6.5, 4))
    plt.hist(v[~hall], bins=bins, alpha=0.6, color="tab:blue",
             label=f"in-support (n={int((~hall).sum())})")
    plt.hist(v[hall], bins=bins, alpha=0.6, color="tab:red",
             label=f"hallucination (n={int(hall.sum())})")
    plt.xscale("log"); plt.yscale("log")
    plt.xlabel(rf"variance of last {k} $\hat{{x}}_0$ steps"); plt.ylabel("count")
    plt.title(title); plt.legend(); plt.tight_layout()
    plt.savefig(out, dpi=130); plt.close()


def plot_trajectories(predx0, hall, k, title, out, n_traj=25, seed=0):
    window = max(50, 3 * k)
    x = np.arange(-(window - 1), 1)                      # 0 = final reverse step
    rng = np.random.default_rng(seed)
    pick = lambda idx: rng.choice(idx, min(n_traj, len(idx)), replace=False) if len(idx) else np.array([], int)
    hi, lo = pick(np.where(hall)[0]), pick(np.where(~hall)[0])
    dims = 1 if predx0.ndim == 2 else predx0.shape[2]
    fig, axes = plt.subplots(dims, 1, figsize=(7, 3.2 * dims), sharex=True, squeeze=False)
    for d in range(dims):
        ax = axes[d, 0]
        sel = (lambda i: predx0[i, -window:]) if dims == 1 else (lambda i: predx0[i, -window:, d])
        for i in lo: ax.plot(x, sel(i), color="tab:blue", alpha=0.30, lw=0.8)
        for i in hi: ax.plot(x, sel(i), color="tab:red", alpha=0.45, lw=0.8)
        ax.axvspan(-(k - 1) - 0.5, 0.5, color="gray", alpha=0.15)
        ax.set_ylabel(r"$\hat{x}_0$" if dims == 1 else rf"$\hat{{x}}_0$ dim {d}")
    axes[0, 0].plot([], [], color="tab:blue", label="in-support")
    axes[0, 0].plot([], [], color="tab:red", label="hallucination")
    axes[0, 0].plot([], [], color="gray", lw=6, alpha=0.3, label=f"variance window (last {k})")
    axes[0, 0].legend(loc="upper left")
    axes[-1, 0].set_xlabel("reverse step (0 = final sample)")
    fig.suptitle(title); fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig)


# ----------------------------------------------------------------------------- driver
def parse_gens(spec, run_dir):
    avail = sorted(int(re.search(r"_gen_(\d+)\.pt$", f).group(1))
                   for f in glob.glob(os.path.join(run_dir, "ddpm_*_gen_*.pt")))
    if spec == "all":
        return avail
    return [g for g in (int(s) for s in spec.split(",")) if g in avail]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chkpts", default="chkpts")
    ap.add_argument("--out", default="hallucination_analysis")
    ap.add_argument("--gens", default="0", help='"0", "all", or comma list e.g. "0,4"')
    ap.add_argument("--k1d", type=int, default=15)
    ap.add_argument("--k2d", type=int, default=20)
    ap.add_argument("--n-sigma", type=float, default=6.0)
    ap.add_argument("--resample-n", type=int, default=20000)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = args.device if torch.cuda.is_available() else "cpu"

    for run_dir in sorted(d for d in glob.glob(os.path.join(args.chkpts, "*")) if os.path.isdir(d)):
        name = os.path.basename(run_dir)
        if not os.path.exists(os.path.join(run_dir, "real_dataset.npy")):
            continue
        ds = "gaussian1d" if "gaussian1d" in name else "gaussian25"
        in_features = 1 if ds == "gaussian1d" else 2
        k = args.k1d if in_features == 1 else args.k2d
        modes, sigma = modes_and_sigma(run_dir)
        for gen in parse_gens(args.gens, run_dir):
            predx0, x_gen, src = load_or_resample(run_dir, gen, ds, in_features, args.resample_n, device)
            if predx0 is None:
                continue
            hall, dist = label_hallucination(x_gen, modes, sigma, args.n_sigma)
            var = trajectory_variance(predx0, k)
            a = auc(var, hall)
            print(f"{name} gen{gen} [{src}] N={len(var)} "
                  f"hall={int(hall.sum())} ({100*hall.mean():.2f}%) "
                  f"sigma={sigma:.4f} thr={args.n_sigma*sigma:.3f} "
                  f"median_var in/out={np.median(var[~hall]):.2e}/"
                  f"{np.median(var[hall]) if hall.any() else float('nan'):.2e} AUC={a:.3f}")
            title = f"{name}\ngen {gen} | {src} | hall>{args.n_sigma:g}sigma | AUC={a:.3f}"
            plot_var_hist(var, hall, k, title, os.path.join(args.out, f"{name}__gen{gen}_varhist.png"))
            plot_trajectories(predx0, hall, k, title, os.path.join(args.out, f"{name}__gen{gen}_trajectories.png"))
            np.savez(os.path.join(args.out, f"{name}__gen{gen}_metric.npz"),
                     var=var, hall=hall, dist=dist, k=k, sigma=sigma, n_sigma=args.n_sigma)


if __name__ == "__main__":
    main()

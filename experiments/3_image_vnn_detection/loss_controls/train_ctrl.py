"""Loss controls for the Improved-DDPM audit (RESULTS.md H1), SIMPLE SHAPES generation 1.

  det_hyb_s<seed>    the deterministic U-Net of shapes_study/runs/p3 (and overnight/seeds5) trained with the hybrid
                     loss: learned sampler variance, vb term with weight 1.0. Only learned_var differs from det_s<seed>.
                     Tests whether the learned variance, which the bottleneck VNN has and det lacks, changes det.
  vnn_disc_s<seed>   the bottleneck VNN (config of vnn_mid_s<seed>) with the discretised Gaussian likelihood at t = 0,
                     as in Improved DDPM, in place of our continuous density. Only the t = 0 term differs.
  det_hyb_disc_s<seed>  both changes on det (not queued; here for completeness).

Nothing in shapes_study is edited: the discretised vb term lives here and replaces train.vb_term for the *_disc runs.
vb_term_disc is tested against OpenAI's reference in test_improved_ddpm.py (section 6).

Usage: python train_ctrl.py <name> [out_dir] [smoke]      (GPU via CUDA_VISIBLE_DEVICES)
  smoke: 2 epochs, 40 samples, name suffixed _smoke.
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/shapes")
import math
import os
import sys

import torch

HERE = layout.workdir("loss_audit")
RES = os.path.abspath(os.path.join(HERE, ".."))
from diffusion import u3  # noqa: E402

BASE = dict(data=f"{RES}/shapes_study/data/train.npz", epochs=100, batch_size=128, lr=1e-4, ema=0.9995, n_samples=5500,
            steps=250, window=[700, 850], posthoc=[700, 850, 15], vlb_weight=1.0, save_every=25)
FAM = {  # det and vnn_mid as in experiments/3_image_vnn_detection/configs.py
    "det_hyb": dict(micro_batch=32, sample_batch=200, K=0, model="unet", learned_var=True, prior_kl=0.0, prior_std=0.3),
    "vnn_disc": dict(micro_batch=32, sample_batch=200, K=8, traj_K=0, model="vnn", noise="middle", learned_var=True,
                     prior_kl=0.01, prior_std=0.3),
}
FAM["det_hyb_disc"] = dict(FAM["det_hyb"])


def _approx_cdf(x):
    return 0.5 * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))


def discretized_gaussian_loglik(x, mean, log_scale):
    """Log-probability of the 8-bit pixel x in [-1, 1] under N(mean, exp(log_scale)^2), bin width 2/255, open-ended
    bins at -1 and 1. Same formula and the same tanh approximation of the normal cdf as improved-diffusion."""
    c = x - mean
    inv = torch.exp(-log_scale)
    cdf_plus = _approx_cdf(inv * (c + 1.0 / 255.0))
    cdf_min = _approx_cdf(inv * (c - 1.0 / 255.0))
    log_cdf_plus = torch.log(cdf_plus.clamp(min=1e-12))
    log_one_minus_cdf_min = torch.log((1.0 - cdf_min).clamp(min=1e-12))
    return torch.where(x < -0.999, log_cdf_plus,
                       torch.where(x > 0.999, log_one_minus_cdf_min, torch.log((cdf_plus - cdf_min).clamp(min=1e-12))))


def _schedule64(diff):
    """The cosine schedule of shapes_study.diffusion in float64. diff.s holds it in float32, where 1 - alpha_bar_t
    loses precision at the smallest t: the posterior-mean coefficient on x0 at t = 0 comes out as 0.99947 in place
    of 1. That is harmless inside a KL (it scales x0 - x0_hat), but it shifts the mean of the t = 0 likelihood by up
    to 0.11 model standard deviations, so the discretised term needs the exact coefficients."""
    if not hasattr(diff, "_s64"):
        beta = torch.tensor([min(1 - diff.abar_fn(i + 1) / diff.abar_fn(i), 0.999) for i in range(diff.T)],
                            dtype=torch.float64, device=diff.device)
        alpha = 1 - beta
        ab = torch.cumprod(alpha, 0)
        ab_prev = torch.cat([torch.ones_like(ab[:1]), ab[:-1]])
        bt = beta * (1 - ab_prev) / (1 - ab)
        bt[0] = bt[1]
        f = lambda v: v.float()
        diff._s64 = dict(c1=f(ab_prev.sqrt() * beta / (1 - ab)), c2=f(alpha.sqrt() * (1 - ab_prev) / (1 - ab)),
                         log_beta=f(beta.log()), log_beta_tilde=f(bt.log()),
                         r=f((1 / ab).sqrt()), rm1=f((1 / ab - 1).sqrt()))
    return diff._s64


def vb_term_disc(diff, out, x0, xt, t):
    """shapes_study.diffusion.vb_term with the t = 0 term of Improved DDPM: the negative discretised log-likelihood
    of x0 under N(mu, model variance). The rest (frozen mean, KL for t > 0, bits per dimension) is the same, with the
    schedule coefficients taken from float64."""
    s = _schedule64(diff)
    eps = out[:, :1].detach()
    x0_hat = u3(s["r"][t]) * xt - u3(s["rm1"][t]) * eps
    c1, c2 = u3(s["c1"][t]), u3(s["c2"][t])
    true_mean, mu = c1 * x0 + c2 * xt, c1 * x0_hat + c2 * xt
    true_logvar = u3(s["log_beta_tilde"][t])
    frac = (out[:, 1:] + 1) / 2
    model_logvar = frac * u3(s["log_beta"][t]) + (1 - frac) * true_logvar
    kl = 0.5 * (-1.0 + model_logvar - true_logvar + torch.exp(true_logvar - model_logvar)
                + (true_mean - mu) ** 2 * torch.exp(-model_logvar))
    nll = -discretized_gaussian_loglik(x0, mu, 0.5 * model_logvar)
    return torch.where(u3(t == 0), nll, kl).flatten(1).mean(1) / math.log(2.0)


def config(name, smoke=False):
    fam, seed = name.rsplit("_s", 1)
    cfg = dict(BASE, **FAM[fam], seed=int(seed), name=name)
    if smoke:
        cfg.update(epochs=2, n_samples=40, sample_batch=20, save_every=0, name=name + "_smoke")
    return cfg


if __name__ == "__main__":
    a = sys.argv[1:]
    smoke = "smoke" in a
    a = [x for x in a if x != "smoke"]
    name = a[0]
    out = a[1] if len(a) > 1 else os.path.join(HERE, "runs")
    import train  # noqa: E402
    if name.rsplit("_s", 1)[0].endswith("_disc"):
        train.vb_term = vb_term_disc
        print("t = 0 term: discretised Gaussian likelihood (Improved DDPM)", flush=True)
    cfg = config(name, smoke)
    js = os.path.join(out, cfg["name"] + ".json")
    if os.path.exists(js) and not smoke:
        print("exists, skipping:", js)
        sys.exit(0)
    train.run(cfg, out)

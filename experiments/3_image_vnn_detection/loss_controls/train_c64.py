"""Control that separates the two changes made by `vnn_disc` (deviations 1 and 4 of the Improved-DDPM audit in train_ctrl.py).

  vnn_c64_s<seed>   the bottleneck VNN (config of vnn_mid_s<seed> and vnn_disc_s<seed>) with our CONTINUOUS Gaussian
                    density at t = 0, as in shapes_study.diffusion.vb_term, and the schedule coefficients taken from
                    float64, as in train_ctrl.vb_term_disc.

  against vnn_mid   only the precision of the coefficients differs
  against vnn_disc  only the t = 0 likelihood differs (continuous against discretised)

train_ctrl.py and shapes_study are not edited. vb_term_c64 is train_ctrl.vb_term_disc with the t = 0 line of
shapes_study.diffusion.vb_term. `python train_c64.py check` compares the three terms on random inputs.

Usage: python train_c64.py vnn_c64_s<seed> [out_dir] [smoke]      (GPU via CUDA_VISIBLE_DEVICES)
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/shapes")
import math
import os
import sys

import torch

HERE = layout.workdir("loss_audit")
import train_ctrl  # noqa: E402  (puts shapes_study on the path)
from train_ctrl import _schedule64, u3  # noqa: E402

train_ctrl.FAM["vnn_c64"] = dict(train_ctrl.FAM["vnn_disc"])


def vb_term_c64(diff, out, x0, xt, t):
    """train_ctrl.vb_term_disc with the continuous Gaussian negative log-density of x0 at t = 0."""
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
    nll = 0.5 * ((x0 - mu) ** 2 * torch.exp(-model_logvar) + math.log(2 * math.pi) + model_logvar)
    return torch.where(u3(t == 0), nll, kl).flatten(1).mean(1) / math.log(2.0)


def check(device="cuda:0"):
    """Random-input comparison of the float32 term (shapes_study), the float64-coefficient continuous term (here) and
    the discretised term (train_ctrl), separately for t = 0 and t > 0."""
    import diffusion
    import train
    torch.manual_seed(0)
    diff = diffusion.GaussianDiffusion(device=device) if "device" in diffusion.GaussianDiffusion.__init__.__code__.co_varnames \
        else diffusion.GaussianDiffusion()
    n = 512
    x0 = (torch.randint(0, 256, (n, 1, 64, 64), device=device).float() / 127.5 - 1)
    for label, t in (("t = 0", torch.zeros(n, dtype=torch.long, device=device)),
                     ("t in 1..9", torch.randint(1, 10, (n,), device=device)),
                     ("t in 10..999", torch.randint(10, diff.T, (n,), device=device))):
        noise = torch.randn_like(x0)
        ab = diff.s["alpha_bar"][t]
        xt = u3(ab.sqrt()) * x0 + u3((1 - ab).sqrt()) * noise
        out = torch.cat([noise + 0.05 * torch.randn_like(x0), torch.tanh(torch.randn_like(x0))], 1)
        a = diffusion.vb_term(diff, out, x0, xt, t)
        b = vb_term_c64(diff, out, x0, xt, t)
        c = train_ctrl.vb_term_disc(diff, out, x0, xt, t)
        rel = lambda u, v: ((u - v).abs() / v.abs().clamp(min=1e-12)).max().item()
        print(f"{label:13s} f32 continuous mean {a.mean().item():+.5f} | c64 {b.mean().item():+.5f} | disc {c.mean().item():+.5f}"
              f" || max rel diff c64 vs f32 {rel(b, a):.2e} | c64 vs disc {rel(b, c):.2e}", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "check":
        check()
        sys.exit(0)
    smoke = "smoke" in a
    a = [x for x in a if x != "smoke"]
    name = a[0]
    assert name.rsplit("_s", 1)[0] == "vnn_c64", name
    out = a[1] if len(a) > 1 else os.path.join(HERE, "runs")
    import train  # noqa: E402
    train.vb_term = vb_term_c64
    print("t = 0 term: continuous Gaussian density, float64 schedule coefficients", flush=True)
    cfg = train_ctrl.config(name, smoke)
    js = os.path.join(out, cfg["name"] + ".json")
    if os.path.exists(js) and not smoke:
        print("exists, skipping:", js)
        sys.exit(0)
    train.run(cfg, out)

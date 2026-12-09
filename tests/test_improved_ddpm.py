"""Audit of our Improved-DDPM (Nichol & Dhariwal 2021) hybrid loss against OpenAI's reference implementation.

Reference: guided_diffusion/gaussian_diffusion.py (the improved-diffusion code carried into guided-diffusion), with
ModelMeanType.EPSILON, ModelVarType.LEARNED_RANGE, LossType.RESCALED_MSE, cosine schedule, T = 1000.
Ours:      vnndiff/shapes/diffusion.py (GaussianDiffusion, vb_term, sample) and the loss assembled in vnndiff/shapes/train.py
           (mse + vlb_weight * vb, vlb_weight = 1.0), and vnndiff/gaussians/core.py loss_fn for the Gaussian data.
CPU only. Usage: python test_improved_ddpm.py <path to the guided-diffusion checkout>
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/shapes", "vnndiff/gaussians", "experiments/3_image_vnn_detection/loss_controls")
import math
import os
import sys

import numpy as np
import torch

HERE = layout.workdir("loss_audit")
REF = sys.argv[1]
sys.path.insert(0, REF)
from guided_diffusion import gaussian_diffusion as gd  # noqa: E402
from guided_diffusion.respace import SpacedDiffusion  # noqa: E402

from diffusion import GaussianDiffusion, vb_term, u3  # noqa: E402

torch.set_num_threads(4)
OK = True


def check(name, a, b, tol, rel=True):
    global OK
    a, b = torch.as_tensor(a, dtype=torch.float64), torch.as_tensor(b, dtype=torch.float64)
    d = (a - b).abs().max().item()
    scale = max(b.abs().max().item(), 1e-12) if rel else 1.0
    good = d / scale <= tol
    OK &= good
    print(f"  {'PASS' if good else 'FAIL'}  {name}: max |diff| {d:.3e} ({'relative ' + format(d / scale, '.1e') if rel else 'absolute'}, tol {tol:g})")
    return good


T = 1000
ours = GaussianDiffusion(T, "cpu")
ref = gd.GaussianDiffusion(betas=gd.get_named_beta_schedule("cosine", T), model_mean_type=gd.ModelMeanType.EPSILON,
                           model_var_type=gd.ModelVarType.LEARNED_RANGE, loss_type=gd.LossType.RESCALED_MSE)

print("1. schedule (cosine, T = 1000)")
check("beta_t", ours.s["beta"], ref.betas, 1e-6)
check("alpha_bar_t", ours.s["alpha_bar"], ref.alphas_cumprod, 1e-6)
check("log beta~_t, clipped at t = 0", ours.s["beta_tilde"].log(), ref.posterior_log_variance_clipped, 1e-5)

print("2. training terms on random inputs, every t in a fixed set plus random t")
g = torch.Generator().manual_seed(0)
tt = torch.tensor([0, 0, 1, 2, 5, 10, 50, 100, 300, 500, 700, 850, 900, 990, 998, 999] + torch.randint(T, (16,), generator=g).tolist())
n = len(tt)
x0 = torch.randint(0, 256, (n, 1, 64, 64), generator=g).float() / 255.0 * 2 - 1
eps = torch.randn(n, 1, 64, 64, generator=g)
ab = ours.s["alpha_bar"][tt]
xt = u3(ab.sqrt()) * x0 + u3((1 - ab).sqrt()) * eps
check("x_t (forward process)", xt, ref.q_sample(x0, tt, noise=eps), 1e-5)
for label, v_scale in (("v in [-1, 1]", 1.0), ("v in [-2.5, 2.5] (outside the interpolation range)", 2.5)):
    out = torch.cat([eps + 0.1 * torch.randn(n, 1, 64, 64, generator=g), (torch.rand(n, 1, 64, 64, generator=g) * 2 - 1) * v_scale], 1)
    o1 = out.clone().requires_grad_(True)
    terms = ref.training_losses(lambda x, t: o1, x0, tt, noise=eps)
    o2 = out.clone().requires_grad_(True)
    mse = ((o2[:, :1] - eps) ** 2).flatten(1).mean(1)
    vb = vb_term(ours, o2, x0, xt, tt)
    loss = mse + 1.0 * vb                                         # train.py: loss + cfg["vlb_weight"] * vb, vlb_weight = 1.0
    pos = tt > 0
    print(f" {label}")
    check("L_simple (eps MSE), per sample", mse, terms["mse"], 1e-5)
    check("vb term in bits/dim, t > 0 (KL to the true posterior)", vb[pos], terms["vb"][pos], 2e-4)
    check("total loss, t > 0 (weight: ours 1.0, reference T/1000 = 1.0)", loss[pos], terms["loss"][pos], 2e-4)
    print(f"        t = 0 term (expected to differ): ours continuous Gaussian NLL {vb[~pos].tolist()}, reference discretised NLL {terms['vb'][~pos].tolist()}")
    # gradients: the vb term must not move the mean (stop-gradient), and must move the variance head as the reference does
    g_ref = torch.autograd.grad(terms["vb"][pos].sum(), o1)[0]
    g_our = torch.autograd.grad(vb[pos].sum(), o2)[0]
    check("d vb / d eps-output is exactly zero (stop-gradient on the mean), ours", g_our[:, :1], torch.zeros_like(g_our[:, :1]), 0, rel=False)
    check("d vb / d eps-output is exactly zero, reference", g_ref[:, :1], torch.zeros_like(g_ref[:, :1]), 0, rel=False)
    check("d vb / d variance-output, t > 0", g_our[pos, 1:], g_ref[pos, 1:], 1e-3)

print("3. variance head convention: v = -1 gives beta~_t, v = +1 gives beta_t")
for v, name in ((-1.0, "beta_tilde"), (1.0, "beta")):
    o = torch.cat([eps, torch.full_like(eps, v)], 1)
    mv = ref.p_mean_variance(lambda x, t: o, xt, tt, clip_denoised=False)["log_variance"]
    check(f"reference log-variance at v = {v:+.0f} equals log {name}_t (clipped)", mv[:, 0, 0, 0], ours.s[name][tt].log(), 1e-5)

print("4. sampler: our 250-step respaced ancestral sampler against the reference SpacedDiffusion on the same timesteps")


class Dummy(torch.nn.Module):
    """Fixed random network: eps and v as deterministic functions of (x, t)."""
    def __init__(self):
        super().__init__()
        torch.manual_seed(3)
        self.c = torch.nn.Conv2d(1, 2, 3, padding=1)

    def forward(self, x, t, y=None):
        h = self.c(x) + u3(torch.sin(t.float() / 50.0))[:, :1]
        return torch.cat([h[:, :1], torch.tanh(h[:, 1:])], 1)


net = Dummy().eval()
ts, _ = ours.respaced(250)
spaced = SpacedDiffusion(use_timesteps=set(int(t) for t in ts), betas=gd.get_named_beta_schedule("cosine", T),
                         model_mean_type=gd.ModelMeanType.EPSILON, model_var_type=gd.ModelVarType.LEARNED_RANGE,
                         loss_type=gd.LossType.RESCALED_MSE)
xT = torch.randn(4, 1, 16, 16, generator=torch.Generator().manual_seed(5))
torch.manual_seed(11)
xa, _ = ours.sample(net, xT.clone(), steps=250, window=(700, 850), K=0)
torch.manual_seed(11)
with torch.no_grad():
    xb = spaced.p_sample_loop(net, xT.shape, noise=xT.clone(), clip_denoised=True, device="cpu")
check("final samples after 250 steps, same starting noise and same noise stream", xa, xb, 2e-3, rel=False)
print(f"        timesteps used: {len(set(int(t) for t in ts))} distinct of 250 (np.linspace with integer truncation, as the authors' sampler)")

print("5. Gaussian data (vnndiff/gaussians/core.py loss_fn): KL term, stop-gradient and weight")
import core  # noqa: E402

for TT in (1000, 500):
    S = core.Schedule(T=TT)
    n = 4096
    t = torch.cat([torch.tensor([0, 0, 1, 2, TT - 1]), torch.randint(TT, (n - 5,), generator=g)])
    x0 = torch.randn(n, 2, generator=g)
    e = torch.randn(n, 2, generator=g)
    xt = S.ex("sqrt_ab", t) * x0 + S.ex("sqrt_1mab", t) * e
    out = torch.cat([e + 0.1 * torch.randn(n, 2, generator=g), 0.5 * torch.randn(n, 2, generator=g)], 1).requires_grad_(True)
    loss, st = core.loss_fn("eps", "eps_space", out, x0, e, xt, t, S, learned_var=True, vlb_weight=1.0, floor=1e-6)
    f, v = out.detach().chunk(2, 1)
    mu = S.ex("A", t) * xt - S.ex("c", t) * f
    true_mean, true_var = S.ex("c1", t) * x0 + S.ex("c2", t) * xt, torch.exp(S.ex("post_logvar", t))
    mvar = 1e-6 + true_var * torch.exp(v)
    kl = torch.distributions.kl_divergence(torch.distributions.Normal(true_mean, true_var.sqrt().expand_as(mu)),
                                           torch.distributions.Normal(mu, mvar.sqrt())).mean(1)
    nll = -torch.distributions.Normal(mu, mvar.sqrt()).log_prob(x0).mean(1)
    vb_ref = torch.where(t == 0, nll, kl) / math.log(2.0)
    mse_ref = ((f - e) ** 2).mean(1)
    print(f" T = {TT}")
    check("mse + 1.0 * vb against torch.distributions (KL for t > 0, continuous NLL at t = 0)", loss.detach(), mse_ref + vb_ref, 1e-4)
    # the vb term alone is loss(vlb_weight = 2) - loss(vlb_weight = 1): the MSE parts are the same computation and cancel
    l2, _ = core.loss_fn("eps", "eps_space", out, x0, e, xt, t, S, learned_var=True, vlb_weight=2.0, floor=1e-6)
    gr = torch.autograd.grad((l2 - loss).sum(), out)[0]
    scale = gr[:, 2:].abs().max().item()
    check(f"d vb / d eps-output is zero (stop-gradient on the mean), relative to d vb / d v = {scale:.2e}", gr[:, :2] / scale, torch.zeros(n, 2), 1e-6, rel=False)
    print(f"        weight on the per-t term: ours 1.0, Improved DDPM's lambda = 0.001 on the full sum gives T/1000 = {TT / 1000:g}")
    lo, hi = S.ex("post_logvar", t), torch.log(S.ex("betas", t))
    print(f"        variance head: ours beta~_t * exp(v) (free log-ratio). Improved DDPM: exp(v log beta_t + (1 - v) log beta~_t), "
          f"i.e. log-ratio confined to [0, {float((hi - lo)[t > 1].min()):.3f} .. {float((hi - lo)[t > 1].max()):.3f}] when v is in [0, 1]")

print("6. control run vnn_disc: vb term with the discretised likelihood at t = 0 (train_ctrl.vb_term_disc), all t")
from train_ctrl import vb_term_disc  # noqa: E402

g = torch.Generator().manual_seed(1)
tt = torch.tensor([0] * 12 + [1, 2, 5, 100, 500, 999] + torch.randint(T, (14,), generator=g).tolist())
n = len(tt)
# shapes-like images: mostly black (-1) and white (+1) pixels with some grey levels, so the edge bins are exercised
x0 = torch.where(torch.rand(n, 1, 64, 64, generator=g) < 0.7, torch.zeros(n, 1, 64, 64),
                 torch.randint(0, 256, (n, 1, 64, 64), generator=g).float())
x0[:, :, :8] = 255.0
x0 = x0 / 255.0 * 2 - 1
eps = torch.randn(n, 1, 64, 64, generator=g)
ab = ours.s["alpha_bar"][tt]
xt = u3(ab.sqrt()) * x0 + u3((1 - ab).sqrt()) * eps
for label, noise_err, v_scale in (("good eps, v in [-1, 1]", 0.02, 1.0), ("poor eps, v in [-2.5, 2.5]", 0.5, 2.5)):
    out = torch.cat([eps + noise_err * torch.randn(n, 1, 64, 64, generator=g),
                     (torch.rand(n, 1, 64, 64, generator=g) * 2 - 1) * v_scale], 1)
    o1 = out.clone().requires_grad_(True)
    terms = ref.training_losses(lambda x, t: o1, x0, tt, noise=eps)
    o2 = out.clone().requires_grad_(True)
    vb = vb_term_disc(ours, o2, x0, xt, tt)
    z = tt == 0
    print(f" {label}")
    check("vb term, t = 0 (discretised NLL in bits/dim)", vb[z], terms["vb"][z], 2e-4)
    check("vb term, t > 0", vb[~z], terms["vb"][~z], 2e-4)
    check("total loss, all t", ((o2[:, :1] - eps) ** 2).flatten(1).mean(1) + vb, terms["loss"], 2e-4)
    g_ref = torch.autograd.grad(terms["vb"].sum(), o1)[0]
    g_our = torch.autograd.grad(vb.sum(), o2)[0]
    check("d vb / d eps-output is exactly zero, all t", g_our[:, :1], torch.zeros_like(g_our[:, :1]), 0, rel=False)
    check("d vb / d variance-output, t = 0", g_our[z, 1:], g_ref[z, 1:], 1e-3)
    check("d vb / d variance-output, t > 0", g_our[~z, 1:], g_ref[~z, 1:], 1e-3)
    print(f"        t = 0 values: {[round(v, 4) for v in vb[z][:4].tolist()]}")

print("\nALL NUMERICAL CHECKS PASSED" if OK else "\nSOME CHECKS FAILED")

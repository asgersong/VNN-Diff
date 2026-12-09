"""Variance-calibration diagnostics for learned-variance models (core.py schema).

For each timestep bucket, on fresh noised data:
  model_ratio  = E[model_var / beta~_t]                (what core logs as var_ratio)
  oracle_ratio = E[oracle_var / beta~_t], where oracle_var = Var[x_{t-1} | x_t]
                 = beta~_t + c1(t)^2 Var[x0 | x_t]  (exact, Gaussian-mixture posterior):
                 the variance a PERFECT model would output (>= beta~_t)
  log_err      = E[log(model_var / oracle_var)]      (signed; 0 = matches the truth)
  z2           = E[(x_{t-1} - mu_hat)^2 / model_var], x_{t-1} ~ q(x_{t-1}|x_t,x0):
                 1 = the predicted variance matches the actual spread of the true
                 next step around the model's mean (includes the model's mean error);
                 > 1 overconfident, < 1 underconfident.
"""
import numpy as np
import torch

import core

CAL_BUCKETS = ((0, 10), (10, 50), (0, 250), (250, 500), (500, 750), (750, 1000))


def oracle_x0_var(orc, xt, t):
    """Per-dim posterior variance Var[x0 | x_t] (averaged over the 2 dims)."""
    S = orc.S
    ab = S.ex("ab", t)
    sab = ab.sqrt()
    v = ab * orc.s2 + (1.0 - ab)
    diff = xt[:, None, :] - sab[:, None, :] * orc.m[None]
    w = torch.softmax(-(diff ** 2).sum(-1) / (2 * v), dim=1)
    x0k = orc.m[None] + (sab * orc.s2 / v)[:, None, :] * diff
    m1 = (w[..., None] * x0k).sum(1)
    m2 = (w[..., None] * x0k ** 2).sum(1)
    within = orc.s2 * (1.0 - ab) / v
    return (within + m2 - m1 ** 2).mean(1, keepdim=True)


@torch.no_grad()
def calibration_by_t(net_fn, param, S, real, modes, s, device, n=20000, seed=11, floor=1e-6):
    orc = core.Oracle(modes, s, S, device)
    g = torch.Generator(device=device).manual_seed(seed)
    idx = torch.randint(len(real), (n,), generator=g, device=device)
    x0 = torch.as_tensor(real, device=device)[idx]
    res = {}
    for lo, hi in ((lo, min(hi, S.T)) for lo, hi in CAL_BUCKETS if lo < S.T):  # T = 500 runs
        t = torch.randint(lo, hi, (n,), generator=g, device=device)
        eps = torch.randn(n, x0.shape[1], generator=g, device=device)
        xt = S.ex("sqrt_ab", t) * x0 + S.ex("sqrt_1mab", t) * eps
        f, v = net_fn(xt, t).chunk(2, dim=1)
        bt = torch.exp(S.ex("post_logvar", t))
        model_var = floor + bt * torch.exp(v)
        mu = core.to_mean(param, f, xt, t, S)
        orc_var = S.ex("post_var", t) + S.ex("c1", t) ** 2 * oracle_x0_var(orc, xt, t)
        post_mean = S.ex("c1", t) * x0 + S.ex("c2", t) * xt
        xprev = post_mean + S.ex("post_var", t).sqrt() * torch.randn(n, x0.shape[1], generator=g, device=device)
        res[f"{lo}-{hi}"] = dict(
            model_ratio=float((model_var / bt).mean()),
            oracle_ratio=float((orc_var / bt).mean()),
            log_err=float(torch.log(model_var / orc_var).mean()),
            z2=float(((xprev - mu) ** 2 / model_var).mean()),
        )
    return res

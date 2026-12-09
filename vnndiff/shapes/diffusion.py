"""Gaussian diffusion for SIMPLE SHAPES, ported from the authors' supplementary/Shapes/main.py
(GaussianDiffusion: cosine schedule, T=1000, L_simple, 250-step respaced ancestral sampler that
derives the mean from a clamped x0). Two additions, both inside the sampler:

  Hal(x)      the paper's metric (Eq. 4): per-pixel variance over time of the predicted x0 for
              the steps with original t in [t_lo, t_hi] (700..850, Sec. 5.2), averaged over
              pixels. Computed online (Welford), population variance, on the clamped x0 the
              sampler uses.
  VNN spread  with K > 1 and a stochastic model, K extra passes at each window step; the
              per-pixel std of x0 across passes, averaged over the window steps. Kept as a
              per-pixel map and averaged over pixels for the score.
"""
import math

import numpy as np
import torch

u3 = lambda x: x[..., None, None, None]


def _scalars(beta):
    s = {"beta": beta}
    s["alpha"] = 1 - beta
    s["alpha_bar"] = torch.cumprod(s["alpha"], 0)
    bt = beta[1:] * (1 - s["alpha_bar"][:-1]) / (1 - s["alpha_bar"][1:])
    s["beta_tilde"] = torch.cat([bt[0:1], bt])
    return {k: v.float() for k, v in s.items()}


class GaussianDiffusion:
    def __init__(self, timesteps=1000, device="cuda:0"):
        self.T = timesteps
        self.device = device
        self.abar_fn = lambda t: math.cos((t / timesteps + 0.008) / 1.008 * math.pi / 2) ** 2
        beta = torch.tensor([min(1 - self.abar_fn(t + 1) / self.abar_fn(t), 0.999) for t in range(timesteps)],
                            dtype=torch.float64, device=device)
        self.s = _scalars(beta)

    def q_sample(self, x0, t):
        eps = torch.randn_like(x0)
        ab = self.s["alpha_bar"][t]
        return u3(ab.sqrt()) * x0 + u3((1 - ab).sqrt()) * eps, eps

    def respaced(self, steps):
        ts = np.linspace(0, self.T - 1, num=steps, endpoint=True, dtype=int)
        ab = self.s["alpha_bar"][ts].double()
        beta = 1 - ab / torch.nn.functional.pad(ab, [1, 0], value=1.0)[:-1]
        return ts, _scalars(beta)

    @torch.no_grad()
    def sample(self, model, xT, steps=250, window=(700, 850), K=0, y=None):
        """Ancestral sampling as in the authors' sample_from_reverse_process (ddim=False).
        Returns the final x in [-1, 1] and a dict of per-sample scores and per-pixel maps."""
        model.eval()
        ts, s = self.respaced(steps)
        x = xT
        n = len(x)
        cnt, mean, m2 = 0, torch.zeros_like(x), torch.zeros_like(x)
        spread = torch.zeros_like(x) if K > 1 else None
        for i, t in zip(np.arange(steps)[::-1], ts[::-1]):
            tt = torch.full((n,), int(t), device=x.device, dtype=torch.long)
            ii = torch.full((n,), int(i), device=x.device, dtype=torch.long)
            ab = s["alpha_bar"][ii]
            out = model(x, tt, y=y)
            eps = out[:, :1]
            x0 = (x - u3((1 - ab).sqrt()) * eps) / u3(ab.sqrt())
            x0 = x0.clamp(-1, 1)
            if window[0] <= t <= window[1]:
                cnt += 1
                d = x0 - mean
                mean += d / cnt
                m2 += d * (x0 - mean)
                if spread is not None:
                    xk = torch.stack([((x - u3((1 - ab).sqrt()) * model(x, tt, y=y)[:, :1]) / u3(ab.sqrt())).clamp(-1, 1)
                                      for _ in range(K)])
                    spread += xk.std(0)
            beta, alpha = s["beta"][ii], s["alpha"][ii]
            mu = u3(ab.sqrt() * beta / ((1 - ab) * alpha.sqrt())) * x0 + \
                u3((alpha - ab) / ((1 - ab) * alpha.sqrt())) * x
            if out.shape[1] > 1:  # learned variance, Improved DDPM interpolation
                frac = (out[:, 1:] + 1) / 2
                std = torch.exp(0.5 * (frac * u3(beta.log()) + (1 - frac) * u3(s["beta_tilde"][ii].log())))
            else:
                std = u3(s["beta_tilde"][ii].sqrt())
            x = mu if i == 0 else mu + std * torch.randn_like(x)
        var_map = m2 / max(cnt, 1)
        out = {"hal": var_map.flatten(1).mean(1), "hal_map": var_map, "window_steps": cnt}
        if spread is not None:
            spread_map = spread / max(cnt, 1)
            out.update(spread=spread_map.flatten(1).mean(1), spread_map=spread_map)
        return x, out


def to_uint8(x):
    """[-1, 1] tensor (n,1,64,64) -> uint8 (n,64,64), as the authors' sample_N_images."""
    return np.clip(127.5 * (x.squeeze(1).cpu().numpy() + 1), 0, 255).astype(np.uint8)


def vb_term(diff, out, x0, xt, t):
    """Improved DDPM's L_vlb term for the variance head, mean frozen (stop-gradient), in bits per
    pixel: KL(q(x_{t-1}|x_t,x_0) || p(x_{t-1}|x_t)) for t > 0, and a continuous Gaussian NLL of x_0
    at t = 0 (Improved DDPM uses a discretised one, as does the toy study's continuous version)."""
    s = diff.s
    ab, beta, alpha = s["alpha_bar"][t], s["beta"][t], s["alpha"][t]
    ab_prev = torch.cat([torch.ones_like(s["alpha_bar"][:1]), s["alpha_bar"][:-1]])[t]
    eps = out[:, :1].detach()
    x0_hat = (xt - u3((1 - ab).sqrt()) * eps) / u3(ab.sqrt())
    c1 = u3(ab_prev.sqrt() * beta / (1 - ab))
    c2 = u3(alpha.sqrt() * (1 - ab_prev) / (1 - ab))
    true_mean, mu = c1 * x0 + c2 * xt, c1 * x0_hat + c2 * xt
    true_logvar = u3(s["beta_tilde"][t].log())
    frac = (out[:, 1:] + 1) / 2
    model_logvar = frac * u3(beta.log()) + (1 - frac) * true_logvar
    kl = 0.5 * (-1.0 + model_logvar - true_logvar + torch.exp(true_logvar - model_logvar)
                + (true_mean - mu) ** 2 * torch.exp(-model_logvar))
    nll = 0.5 * ((x0 - mu) ** 2 * torch.exp(-model_logvar) + math.log(2 * math.pi) + model_logvar)
    return torch.where(u3(t == 0), nll, kl).flatten(1).mean(1) / math.log(2.0)

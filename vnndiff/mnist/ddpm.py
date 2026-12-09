"""Class-conditional DDPM for MNIST, ported from the authors' supplementary/MNIST/
train_mnist_ddpm_ddp.py (DDPM class): linear betas 1e-4..0.02, T = 500, t ~ U{1..T} fed to the
ContextUnet as t / T, context dropped with probability 0.1 in training, ancestral sampling with
sigma_t = sqrt(beta_t). The released runs sample with guidance weight w = 0, where the
classifier-free mix (1 + w) eps_c - w eps_u is the conditional eps alone, so we skip the
unconditional half of the batch.

posthoc() is the authors' filter_by_variance_x0 (filter.py), run with the README flags
--start_timestep 200 --end_timestep 250 --num_timesteps 10: forward-noise the final image to
t = 200, 205, ..., 245 (fresh noise per t), predict x0 conditioned on the label (unclamped, as
theirs), per-pixel population variance over the steps, averaged over pixels. The paper text
gives t = 100..150 instead, so both are scored. With K > 1 and a stochastic model it also returns
the VNN spread: the per-pixel std of x0 across K passes at the same x_t, averaged over the steps.
"""
import numpy as np
import torch

from unet import ddpm_schedules

u3 = lambda x: x[..., None, None, None]


class DDPM:
    def __init__(self, T=500, betas=(1e-4, 0.02), drop_prob=0.1, device="cuda:0"):
        self.T, self.drop_prob, self.device = T, drop_prob, device
        self.s = {k: v.to(device) for k, v in ddpm_schedules(betas[0], betas[1], T).items()}

    def loss(self, model, x, c):
        t = torch.randint(1, self.T + 1, (len(x),), device=x.device)
        noise = torch.randn_like(x)
        xt = u3(self.s["sqrtab"][t]) * x + u3(self.s["sqrtmab"][t]) * noise
        mask = torch.bernoulli(torch.full((len(x),), self.drop_prob, device=x.device))
        return ((model(xt, c, t / self.T, mask) - noise) ** 2).mean()

    @torch.no_grad()
    def sample(self, model, c, generator=None):
        model.eval()
        n = len(c)
        x = torch.randn(n, 1, 28, 28, generator=generator, device=self.device)
        mask = torch.zeros(n, device=self.device)
        for i in range(self.T, 0, -1):
            t = torch.full((n, 1, 1, 1), i / self.T, device=self.device)
            eps = model(x, c, t, mask)
            z = torch.randn(x.shape, generator=generator, device=self.device) if i > 1 else 0
            x = self.s["oneover_sqrta"][i] * (x - eps * self.s["mab_over_sqrtmab"][i]) + self.s["sqrt_beta_t"][i] * z
        return x

    @torch.no_grad()
    def posthoc(self, model, X, Y, lo=200, hi=250, n_t=10, K=0, batch=400, seed=0, maps=False, jitter=False):
        # jitter: det control ("jspread"), the K passes each take a fresh forward-noise draw at the same t, from their
        # own generator so hal is unchanged
        model.eval()
        g = torch.Generator(device=self.device).manual_seed(seed)
        gj = torch.Generator(device=self.device).manual_seed(seed + 1)
        ts = np.arange(lo, hi, (hi - lo) // n_t)
        hal, spread, hal_map, spread_map = [], [], [], []
        for i in range(0, len(X), batch):
            x0 = torch.as_tensor(X[i:i + batch], dtype=torch.float32, device=self.device)[:, None] / 255.0 * 2 - 1
            c = torch.as_tensor(Y[i:i + batch], dtype=torch.long, device=self.device)
            mask = torch.zeros(len(x0), device=self.device)
            preds, sp = [], torch.zeros_like(x0)
            for t in ts:
                ab = self.s["sqrtab"][t], self.s["sqrtmab"][t]
                xt = ab[0] * x0 + ab[1] * torch.randn(x0.shape, generator=g, device=self.device)
                tt = torch.full((len(x0), 1, 1, 1), t / self.T, device=self.device)
                f = lambda: (xt - model(xt, c, tt, mask) * ab[1]) / ab[0]
                preds.append(f())
                if K > 1 and jitter:
                    x0k = lambda xj: (xj - model(xj, c, tt, mask) * ab[1]) / ab[0]
                    sp += torch.stack([x0k(ab[0] * x0 + ab[1] * torch.randn(x0.shape, generator=gj, device=self.device))
                                       for _ in range(K)]).std(0)
                elif K > 1:
                    sp += torch.stack([f() for _ in range(K)]).std(0)
            v = torch.stack(preds).var(0, unbiased=False)
            hal.append(v.flatten(1).mean(1).cpu().numpy())
            if maps:
                hal_map.append(v.half().cpu().numpy())
            if K > 1:
                sp /= len(ts)
                spread.append(sp.flatten(1).mean(1).cpu().numpy())
                if maps:
                    spread_map.append(sp.half().cpu().numpy())
        out = {"hal": np.concatenate(hal)}
        if K > 1:
            out["spread"] = np.concatenate(spread)
        if maps:
            out["hal_map"] = np.concatenate(hal_map)
            if K > 1:
                out["spread_map"] = np.concatenate(spread_map)
        return out


def to_uint8(x):
    """[-1, 1] tensor (n,1,28,28) -> uint8 (n,28,28), as the authors' sample_parallel."""
    return ((x.squeeze(1) + 1) * 127.5).clamp(0, 255).to(torch.uint8).cpu().numpy()

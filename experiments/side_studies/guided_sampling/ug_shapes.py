"""Uncertainty-guided resampling for SIMPLE SHAPES.

Imports shapes_study (diffusion, labels, train, posthoc) read-only. The sampler is the 250-step respaced
ancestral sampler of vnndiff/shapes/diffusion.py (clamped x0, fixed beta~ or learned variance), with two
additions: it can start at any respaced step from a given x, and it can keep part of the image fixed
(RePaint, Lugmayr et al. 2022): after every step the kept pixels are replaced by the known image
forward-noised to the new t.

Signals (post hoc, on the final image, as the authors' filter and Stage A's averaged version):
  hal     per-pixel population variance of clamped x0 over forward-noised copies at t = 700..840 (15 t),
          averaged over D noise draws (D = 4, 60 NFE). Works for det and VNN.
  spread  VNN only: per-pixel std of x0 over K passes at the same x_t, t = 700..840, one draw (K = 4, 60 NFE)
  random  control
Interventions on the flagged images (score above the (1-q) quantile of the plain run):
  restart  forward-noise the final image to t_r and resample to 0 (R rounds, re-scored after each)
  mask     RePaint: resample only the pixels where the map is high (map above the per-pixel quantile thr,
           dilated), keep the rest fixed to the final image
  filter   post hoc: draw N/(1-q) images and keep the N with the lowest score
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/shapes")
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

SHAPES = os.environ.get("SHAPES_STUDY", layout.RESULTS + "/shapes_study")  # data only
import diffusion as D  # noqa: E402
import labels as L  # noqa: E402
import train as TR  # noqa: E402

u3 = D.u3


def load(pt, cfg_over, device):
    cfg = {**TR.DEFAULTS, **cfg_over}
    m = TR.make_model(cfg)
    sd = torch.load(pt, map_location=device)
    if isinstance(sd, dict) and "model" in sd and not any(k.startswith("net.") or k.startswith("input") for k in sd):
        sd = sd["model"]
    m.load_state_dict(sd)
    m = m.to(device).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m, cfg


class Sampler:
    def __init__(self, model, device, steps=250):
        self.m, self.dev = model, device
        self.diff = D.GaussianDiffusion(1000, device)
        self.ts, self.s = self.diff.respaced(steps)
        self.steps = steps

    def idx_of_t(self, t):
        return int(np.argmin(np.abs(self.ts - t)))

    def q_at(self, x0, i, g):
        """Forward-noise x0 to respaced step i (alpha_bar of original t = ts[i])."""
        ab = self.diff.s["alpha_bar"][int(self.ts[i])]
        return ab.sqrt() * x0 + (1 - ab).sqrt() * torch.randn(x0.shape, generator=g, device=self.dev)

    @torch.no_grad()
    def run(self, x, i_start, g, known=None, keep=None):
        """Reverse chain from x at respaced step i_start down to 0. keep: bool mask (n,1,64,64) of pixels
        fixed to `known` (RePaint). Returns final x and NFE per image."""
        s, n = self.s, len(x)
        for i in range(i_start, -1, -1):
            t = int(self.ts[i])
            tt = torch.full((n,), t, device=self.dev, dtype=torch.long)
            ii = torch.full((n,), i, device=self.dev, dtype=torch.long)
            ab = s["alpha_bar"][ii]
            out = self.m(x, tt)
            eps = out[:, :1]
            x0 = ((x - u3((1 - ab).sqrt()) * eps) / u3(ab.sqrt())).clamp(-1, 1)
            beta, alpha = s["beta"][ii], s["alpha"][ii]
            mu = u3(ab.sqrt() * beta / ((1 - ab) * alpha.sqrt())) * x0 + u3((alpha - ab) / ((1 - ab) * alpha.sqrt())) * x
            if out.shape[1] > 1:
                frac = (out[:, 1:] + 1) / 2
                std = torch.exp(0.5 * (frac * u3(beta.log()) + (1 - frac) * u3(s["beta_tilde"][ii].log())))
            else:
                std = u3(s["beta_tilde"][ii].sqrt())
            x = mu if i == 0 else mu + std * torch.randn(x.shape, generator=g, device=self.dev)
            if known is not None:
                kx = known if i == 0 else self.q_at(known, i - 1, g)
                x = torch.where(keep, kx, x)
        return x, float(i_start + 1)

    @torch.no_grad()
    def score(self, x0, g, kind, D_draws=4, K=4, lo=700, hi=850, n_t=15):
        """Post-hoc maps for final images x0 in [-1, 1]. Returns (score (n,), map (n,1,64,64), NFE/image)."""
        ts = np.arange(lo, hi, (hi - lo) // n_t)
        n = len(x0)
        if kind == "hal":
            acc = torch.zeros_like(x0)
            for _ in range(D_draws):
                preds = []
                for t in ts:
                    tt = torch.full((n,), int(t), device=self.dev, dtype=torch.long)
                    ab = self.diff.s["alpha_bar"][tt]
                    xt = u3(ab.sqrt()) * x0 + u3((1 - ab).sqrt()) * torch.randn(x0.shape, generator=g, device=self.dev)
                    preds.append(((xt - u3((1 - ab).sqrt()) * self.m(xt, tt)[:, :1]) / u3(ab.sqrt())).clamp(-1, 1))
                acc += torch.stack(preds).var(0, unbiased=False)
            mp = acc / D_draws
            nfe = D_draws * len(ts)
        elif kind == "jspread":  # det control: x0 std over K forward-noise draws at the same t (60 NFE)
            mp = torch.zeros_like(x0)
            for t in ts:
                tt = torch.full((n,), int(t), device=self.dev, dtype=torch.long)
                ab = self.diff.s["alpha_bar"][tt]
                xk = []
                for _ in range(K):
                    xt = u3(ab.sqrt()) * x0 + u3((1 - ab).sqrt()) * torch.randn(x0.shape, generator=g, device=self.dev)
                    xk.append(((xt - u3((1 - ab).sqrt()) * self.m(xt, tt)[:, :1]) / u3(ab.sqrt())).clamp(-1, 1))
                mp += torch.stack(xk).std(0)
            mp /= len(ts)
            nfe = K * len(ts)
        elif kind == "spread":
            mp = torch.zeros_like(x0)
            for t in ts:
                tt = torch.full((n,), int(t), device=self.dev, dtype=torch.long)
                ab = self.diff.s["alpha_bar"][tt]
                xt = u3(ab.sqrt()) * x0 + u3((1 - ab).sqrt()) * torch.randn(x0.shape, generator=g, device=self.dev)
                xk = torch.stack([((xt - u3((1 - ab).sqrt()) * self.m(xt, tt)[:, :1]) / u3(ab.sqrt())).clamp(-1, 1)
                                  for _ in range(K)])
                mp += xk.std(0)
            mp /= len(ts)
            nfe = K * len(ts)
        else:
            raise ValueError(kind)
        return mp.flatten(1).mean(1), mp, float(nfe)


def to_u8(x):
    return D.to_uint8(x)


def train_stats(n=5000):
    X = np.load(os.path.join(SHAPES, "data", "train.npz"))
    X = X[X.files[0]][:n]
    lab = L.label(X)
    return X, lab


def shape_metrics(X, lab, train_lab, rng_seed=0):
    """X uint8 (n,64,64). Hallucination, blank, unknown rates, shape-count distribution vs training
    (total variation over the number of shapes 0..4+), combination entropy and mean pairwise L2."""
    def count_hist(lb):
        c = np.clip(lb["px"].sum(1), 0, 4)
        return np.bincount(c, minlength=5) / len(c)

    def combos(lb):
        return [tuple(np.clip(r, 0, 2)) for r in lb["px"]]

    from collections import Counter
    cg, ct = count_hist(lab), count_hist(train_lab)
    cc = Counter(combos(lab))
    p = np.array(list(cc.values()), dtype=float) / len(X)
    ok = ~lab["hall"] & ~lab["blank"]
    cco = Counter([c for c, o in zip(combos(lab), ok) if o])
    po = np.array(list(cco.values()), dtype=float); po /= max(po.sum(), 1)
    tc = Counter(combos(train_lab)); pt = {k: v / len(train_lab["hall"]) for k, v in tc.items()}
    tv_combo = 0.5 * sum(abs(pt.get(k, 0) - cc.get(k, 0) / len(X)) for k in set(pt) | set(cc))
    rng = np.random.default_rng(rng_seed)
    a, b = rng.integers(0, len(X), 2000), rng.integers(0, len(X), 2000)
    Xf = X.astype(np.float32) / 255.0
    pair = float(np.sqrt(((Xf[a] - Xf[b]) ** 2).mean((1, 2))).mean())
    return dict(hall=100 * float(lab["hall"].mean()), blank=100 * float(lab["blank"].mean()),
                unknown=100 * float(lab["unknown"].mean()),
                count_tv=float(0.5 * np.abs(cg - ct).sum()), combo_tv=float(tv_combo),
                count_hist=cg.round(4).tolist(), combo_entropy=float(-(po * np.log(po)).sum()),
                pair_l2=pair)

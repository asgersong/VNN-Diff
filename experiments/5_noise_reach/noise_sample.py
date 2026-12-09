"""Paired sampling of a bottleneck VNN (shapes_study VNNUNet) with the activation noise scaled by c
(c = 1 is the normal model, c = 0 the mean network), same xT and same ancestral noise for every c.
The post-hoc VNN spread (the recursion's filter score) is always computed with the noise ON (c = 1),
as vnndiff/shapes/posthoc.py, so "kept" shows what the unchanged spread filter would keep (lowest 1 - 500/5500).

Nothing in shapes_study is edited: the noise scale is a monkeypatch of vnn_unet.Noisy.forward.

A condition with a trailing "f" (e.g. 1f) samples with the fixed variance beta_tilde instead of the learned variance head.

Usage: python noise_sample.py <model.pt> <run.json> <out.npz> [--n 1000] [--scales 1,0] [--ema] [--seed 0]
  run.json is the train.py json of the model (for its config). --ema loads <stem>_ema.pt instead.
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/shapes")
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = layout.workdir("overnight/blank_mitigation/model_side")
SH = os.path.abspath(os.path.join(HERE, "..", "..", "..", "shapes_study"))
import labels  # noqa: E402
import posthoc  # noqa: E402
import train  # noqa: E402
import vnn_unet  # noqa: E402
from diffusion import GaussianDiffusion, to_uint8, u3  # noqa: E402

SCALE = {"c": 1.0}


def _fwd(self, x, *a, **k):
    m = self.means(x, *a, **k)
    if not self.live or SCALE["c"] == 0.0:
        return m
    s = self.stds(x, *a, **k)
    if self.acts is not None:
        self.acts.append((m, s))
    return m + SCALE["c"] * s * torch.randn_like(m)


vnn_unet.Noisy.forward = _fwd


@torch.no_grad()
def sample(model, diff, xT, gen, steps=250, fixed_var=False):
    """diffusion.GaussianDiffusion.sample without the scores, ancestral noise from `gen`."""
    model.eval()
    ts, s = diff.respaced(steps)
    x, n = xT, len(xT)
    for i, t in zip(np.arange(steps)[::-1], ts[::-1]):
        tt = torch.full((n,), int(t), device=x.device, dtype=torch.long)
        ii = torch.full((n,), int(i), device=x.device, dtype=torch.long)
        ab = s["alpha_bar"][ii]
        out = model(x, tt)
        x0 = ((x - u3((1 - ab).sqrt()) * out[:, :1]) / u3(ab.sqrt())).clamp(-1, 1)
        beta, alpha = s["beta"][ii], s["alpha"][ii]
        mu = u3(ab.sqrt() * beta / ((1 - ab) * alpha.sqrt())) * x0 + u3((alpha - ab) / ((1 - ab) * alpha.sqrt())) * x
        if out.shape[1] > 1 and not fixed_var:
            frac = (out[:, 1:] + 1) / 2
            std = torch.exp(0.5 * (frac * u3(beta.log()) + (1 - frac) * u3(s["beta_tilde"][ii].log())))
        else:
            std = u3(s["beta_tilde"][ii].sqrt())
        z = torch.randn(x.shape, generator=gen, device=x.device)
        x = mu if i == 0 else mu + std * z
    return x


TRAIN = None


def metrics(X, lab=None):
    global TRAIN
    if TRAIN is None:
        tl = labels.label(np.load(os.path.join(SH, "data", "train.npz"))["X"])
        TRAIN = np.bincount(np.clip(tl["px"].sum(1), 0, 4), minlength=5) / len(tl["px"])
    lab = lab if lab is not None else labels.label(X)
    h = np.bincount(np.clip(lab["px"].sum(1), 0, 4), minlength=5) / len(X)
    return dict(n=len(X), counts=(100 * h).round(2).tolist(), blank=100 * float(lab["blank"].mean()),
                hall=100 * float(lab["hall"].mean()), paper_ratio=100 * float(lab["paper_code_hall"].mean()),
                tv=100 * float(0.5 * np.abs(h - TRAIN).sum()))


def fmt(tag, m):
    c = "/".join(f"{v:.1f}" for v in m["counts"])
    return (f"{tag:28s} n {m['n']:5d} | 0/1/2/3/4+ {c:26s} | blank {m['blank']:5.1f} hall {m['hall']:5.1f} "
            f"paper {m['paper_ratio']:5.1f} | TV {m['tv']:5.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pt"); ap.add_argument("js"); ap.add_argument("out")
    ap.add_argument("--n", type=int, default=1000); ap.add_argument("--batch", type=int, default=250)
    ap.add_argument("--scales", default="1,0"); ap.add_argument("--ema", action="store_true")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--no_score", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    cfg = {**train.DEFAULTS, **json.load(open(a.js))["config"]}
    model = train.make_model(cfg).to(a.device)
    pt = a.pt.replace(".pt", "_ema.pt") if a.ema else a.pt
    model.load_state_dict(torch.load(pt, map_location=a.device))
    diff = GaussianDiffusion(1000, a.device)
    keep_frac = 5000 / 5500
    res, arrays = {}, {}
    for cond in a.scales.split(","):
        fixed = cond.endswith("f")
        c = float(cond.rstrip("f"))
        SCALE["c"] = c
        gx = torch.Generator(device=a.device).manual_seed(a.seed + 10_000)
        gz = torch.Generator(device=a.device).manual_seed(a.seed + 30_000)
        xs = []
        for i in range(0, a.n, a.batch):
            xT = torch.randn(min(a.batch, a.n - i), 1, 64, 64, generator=gx, device=a.device)
            xs.append(to_uint8(sample(model, diff, xT, gz, cfg["steps"], fixed)))
        X = np.concatenate(xs)
        lab = labels.label(X)
        r = {"all": metrics(X, lab)}
        print(fmt(f"c={cond} all", r["all"]), flush=True)
        arrays[f"X_c{cond}"] = X
        if not a.no_score and cfg["model"] == "vnn":
            SCALE["c"] = 1.0  # score with the noise ON
            sc = posthoc.score(model, diff, X, *cfg["posthoc"], K=cfg["K"], seed=a.seed + 20_000, device=a.device)
            idx = np.argsort(sc["spread"], kind="stable")[:int(round(keep_frac * len(X)))]
            sub = {k: v[idx] for k, v in lab.items()}
            r["kept"] = metrics(X[idx], sub)
            print(fmt(f"c={cond} kept (spread)", r["kept"]), flush=True)
            arrays[f"spread_c{cond}"] = sc["spread"]; arrays[f"hal_c{cond}"] = sc["hal"]
        res[f"c{cond}"] = r
    np.savez_compressed(a.out, **arrays)
    with open(a.out.replace(".npz", ".json"), "w") as fh:
        json.dump(dict(pt=pt, n=a.n, seed=a.seed, results=res), fh, indent=1)


if __name__ == "__main__":
    main()

"""Held-out denoising loss for trained SIMPLE SHAPES models, with P forward passes for VNNs.

Every model sees the same evaluation points: each image gets R fixed (t, eps) pairs drawn from one
seeded generator, so det and VNN differ only in the model and, for the VNN, in its noise xi.
Pass p reseeds torch with 1000 + p before running, so the VNN's noise draws are reproducible.
Uses the raw weights (<name>.pt), as sampling does.

Per model and data split (val = data/val.npz, train = the first 1000 training images) it reports
  mse_passes      eps-MSE of each pass (mean over points and pixels), list of length P
  mse_mean_loss   mean of mse_passes, what the training loss estimates
  mse_of_mean     eps-MSE of the prediction averaged over the P passes
  spread          mean over points and pixels of the variance across passes (ddof=0),
                  equal to mse_mean_loss - mse_of_mean
  mse_noise_off   eps-MSE with the VNN noise switched off (VNN only)
  by_t            mse_mean_loss and spread in bins of t
Det gets one pass.

Usage: python eval_loss.py <out_dir> <run_dir>:<name> [<run_dir>:<name> ...]
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/shapes")
import json
import os
import sys

import numpy as np
import torch

SH = os.path.abspath(os.path.join(layout.workdir("overnight/seeds5"), "..", "..", "shapes_study"))
import train  # noqa: E402
from diffusion import GaussianDiffusion  # noqa: E402

R, P, BS, N = 8, 10, 250, 1000
T_BINS = [0, 50, 200, 500, 800, 1000]
DEV = "cuda:0"


def points(path, seed):
    X = np.load(path)["X"][:N]
    x0 = torch.as_tensor(X, dtype=torch.float32)[:, None] / 255.0 * 2 - 1
    g = torch.Generator().manual_seed(seed)
    x0 = x0.repeat_interleave(R, 0)
    t = torch.randint(1000, (len(x0),), generator=g)
    eps = torch.randn(x0.shape, generator=g)
    return x0, t, eps


@torch.no_grad()
def predict(model, diff, x0, t, eps):
    out = []
    for i in range(0, len(x0), BS):
        a, tt, e = x0[i:i + BS].to(DEV), t[i:i + BS].to(DEV), eps[i:i + BS].to(DEV)
        ab = diff.s["alpha_bar"][tt].float().view(-1, 1, 1, 1)
        xt = ab.sqrt() * a + (1 - ab).sqrt() * e
        out.append(model(xt, tt)[:, :1].float().cpu())
    return torch.cat(out)


def evaluate(model, diff, vnn, x0, t, eps):
    se = lambda pred: ((pred - eps) ** 2).flatten(1).mean(1)  # per point
    if not vnn:
        per = se(predict(model, diff, x0, t, eps))
        res = dict(mse_passes=[per.mean().item()], mse_mean_loss=per.mean().item(), mse_of_mean=per.mean().item(),
                   spread=0.0, per_point_loss=per, per_point_spread=torch.zeros_like(per))
    else:
        # float64 sums: in float32, E[x^2] - E[x]^2 bottoms out near 5e-8 for outputs of size 1
        s1 = torch.zeros_like(eps, dtype=torch.float64); s2 = torch.zeros_like(s1); per_pass = []
        for p in range(P):
            torch.manual_seed(1000 + p)
            pred = predict(model, diff, x0, t, eps)
            s1 += pred.double(); s2 += pred.double() ** 2; per_pass.append(se(pred))
        mean = s1 / P
        var = (s2 / P - mean ** 2).clamp_min(0)
        per = torch.stack(per_pass).mean(0)
        model.set_live(False)
        off = se(predict(model, diff, x0, t, eps)).mean().item()
        model.set_live(True)
        res = dict(mse_passes=[x.mean().item() for x in per_pass], mse_mean_loss=per.mean().item(),
                   mse_of_mean=se(mean.float()).mean().item(), spread=var.mean().item(), mse_noise_off=off,
                   per_point_loss=per, per_point_spread=var.flatten(1).mean(1))
    pl, ps = res.pop("per_point_loss"), res.pop("per_point_spread")
    res["by_t"] = [dict(t_lo=lo, t_hi=hi, mse_mean_loss=pl[(t >= lo) & (t < hi)].mean().item(),
                        spread=ps[(t >= lo) & (t < hi)].mean().item()) for lo, hi in zip(T_BINS[:-1], T_BINS[1:])]
    return res


def main():
    out_dir = sys.argv[1]
    os.makedirs(out_dir, exist_ok=True)
    diff = GaussianDiffusion(1000, DEV)
    splits = {"val": points(os.path.join(SH, "data", "val.npz"), 12345),
              "train": points(os.path.join(SH, "data", "train.npz"), 54321)}
    for spec in sys.argv[2:]:
        run_dir, name = spec.split(":")
        cfg = {**train.DEFAULTS, **json.load(open(os.path.join(run_dir, f"{name}.json")))["config"]}
        model = train.make_model(cfg).to(DEV)
        model.load_state_dict(torch.load(os.path.join(run_dir, f"{name}.pt"), map_location=DEV))
        model.eval()
        vnn = cfg["model"] == "vnn"
        rec = dict(name=name, run_dir=run_dir, config=cfg, R=R, P=P if vnn else 1, N=N)
        for split, (x0, t, eps) in splits.items():
            rec[split] = evaluate(model, diff, vnn, x0, t, eps)
            v = rec[split]
            print(f"[{name}] {split}: mean loss {v['mse_mean_loss']:.5f} loss of mean {v['mse_of_mean']:.5f} "
                  f"spread {v['spread']:.2e}" + (f" noise off {v['mse_noise_off']:.5f}" if vnn else ""), flush=True)
        json.dump(rec, open(os.path.join(out_dir, f"{name}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

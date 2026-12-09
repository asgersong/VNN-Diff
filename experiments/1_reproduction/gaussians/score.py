"""Sample a trained deterministic toy DDPM (param_study core.Denoiser, eps, fixed-large variance)
exactly like core.sample, and record per sample:
  x            final sample
  hal_<k>      Hal(x) = population variance of predicted x0 over the last k reverse steps
               (k = 5, 8, 9, 15, 20). Paper windows: 1D last 15 (k=15), 2D t=0..8 (k=9).
  traj         predicted x0 and x_t over the last L steps for every hallucination and a random
               subset of in-support samples (for figures)
Usage: python score.py <model.pt> <run json> <out.npz> <n> [seed] [L]
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/gaussians")
import json
import os
import sys

import numpy as np
import torch

import core  # noqa: E402
import ext  # noqa: E402,F401  (cfg['means'])

KS = (5, 8, 9, 15, 20)
CHUNK = 250_000


@torch.no_grad()
def run_chunk(model, S, n, device, seed, dim, L, modes_t, thr):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(n, dim, generator=g, device=device)
    kmax = max(max(KS), L)
    x0s, xts = [], []
    for ti in range(S.T - 1, -1, -1):
        t = torch.full((n,), ti, device=device, dtype=torch.long)
        f = model(x, t)
        if ti < kmax:
            x0s.append((x - S.ex("sqrt_1mab", t) * f) / S.ex("sqrt_ab", t))
            xts.append(x.clone())
        mu = core.to_mean("eps", f, x, t, S)
        x = mu + S.ex("betas", t).sqrt() * torch.randn(n, dim, generator=g, device=device) if ti > 0 else mu
    x0 = torch.stack(x0s)  # (kmax, n, dim), t = kmax-1 .. 0
    hal = {k: x0[-k:].double().var(0, unbiased=False).mean(1).cpu().numpy() for k in KS}
    d = torch.cdist(x.double(), modes_t).min(1).values
    hall = ~(d < thr)
    gsel = torch.Generator(device="cpu").manual_seed(seed + 99)
    pick = torch.zeros(n, dtype=torch.bool)
    pick[torch.randperm(n, generator=gsel)[:200]] = True
    sel = (hall.cpu() | pick).nonzero().squeeze(1)
    traj_x0 = x0[-L:][:, sel.to(device)].transpose(0, 1).float().cpu().numpy()
    traj_xt = torch.stack(xts)[-L:][:, sel.to(device)].transpose(0, 1).float().cpu().numpy()
    return x.cpu().numpy(), hal, hall.cpu().numpy(), sel.numpy(), traj_x0, traj_xt


def main():
    pt, cfg_path, out = sys.argv[1:4]
    n = int(sys.argv[4])
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 1000
    L = int(sys.argv[6]) if len(sys.argv) > 6 else 100
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    cfg = json.load(open(cfg_path))["config"]
    model = core.make_model(cfg).to(device)
    model.load_state_dict(torch.load(pt, map_location=device))
    model.eval()
    real, modes, _ = core.get_data(cfg)
    sigma = core.empirical_sigma(real, modes)
    S = core.Schedule(T=cfg.get("T", 1000))
    dim = core.data_dim(cfg)
    modes_t = torch.as_tensor(modes, dtype=torch.float64, device=device)
    parts = []
    for k, i in enumerate(range(0, n, CHUNK)):
        m = min(CHUNK, n - i)
        parts.append(run_chunk(model, S, m, device, seed + k, dim, L, modes_t, 6 * sigma))
        print(f"chunk {k}: {m} samples, {int(parts[-1][2].sum())} hallucinations", flush=True)
    off = np.cumsum([0] + [len(p[0]) for p in parts[:-1]])
    res = dict(x=np.concatenate([p[0] for p in parts]).astype(np.float32),
               hall=np.concatenate([p[2] for p in parts]),
               sel=np.concatenate([p[3] + o for p, o in zip(parts, off)]),
               traj_x0=np.concatenate([p[4] for p in parts]), traj_xt=np.concatenate([p[5] for p in parts]),
               modes=modes, sigma=sigma, T=S.T)
    for kk in KS:
        res[f"hal_{kk}"] = np.concatenate([p[1][kk] for p in parts])
    np.savez_compressed(out, **res)
    print(f"done: {n} samples, {int(res['hall'].sum())} hallucinations ({100 * res['hall'].mean():.5f}%)", flush=True)


if __name__ == "__main__":
    main()

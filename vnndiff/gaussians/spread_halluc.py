"""Preliminary: does the VNN's head spread flag hallucinations?

For a trained VNN (trunk ON), run ancestral sampling exactly like core.sample
(one stochastic forward pass drives each step) and, at every step, run K extra
forward passes at the same (x_t, t) to measure the spread of the heads. Per-sample
scores are averaged over timestep windows. Final samples > 6 sigma from every mode
are hallucinations. Reports mean score (hall vs in-support) and AUROC.

Reference scores (also available for deterministic models):
  v_mean      mean learned log-variance ratio (head2) over the window
  aithal_x0   Aithal et al.'s Hal(x): variance of pred-x0 over t<8 (8 steps, our original window) and
              t<=8 (9 steps, the paper's App. A.1 window). See vnndiff/metrics.py.
Every score also gets the paper's "% removed / % kept" pairs (vnndiff.metrics.report).

Usage: python spread_halluc.py <model.pt> <cfg json path> <out json> [n] [K]
"""
import json
import sys

import numpy as np
import torch
import core
from vnndiff import metrics as pm
from vnn_model import make_vnn

WINDOWS = {"t<8": (0, 8), "t<=8": (0, 9), "8-50": (8, 50), "50-200": (50, 200), "200-1000": (200, 1000), "all": (0, 1000)}


auroc = pm.auroc


@torch.no_grad()
def run(model, param, S, n, K, device, seed=0, floor=1e-6, stochastic=True, learned_var=True, k_below=None):
    """k_below: run the K extra passes only for t < k_below (spreads in windows above it are then
    not meaningful); default all steps."""
    k_below = S.T if k_below is None else k_below
    g = torch.Generator(device=device).manual_seed(seed)
    dim = model.dim if hasattr(model, "dim") else 2
    x = torch.randn(n, dim, generator=g, device=device)
    acc = {f"{q}|{w}": torch.zeros(n, device=device) for q in ("eps_spread", "v_spread", "x0_spread", "v_mean")
           for w in WINDOWS}
    cnt = {w: 0 for w in WINDOWS}
    last_x0 = []
    for ti in range(S.T - 1, -1, -1):
        t = torch.full((n,), ti, device=device, dtype=torch.long)
        out = model(x, t)
        f, v = out.chunk(2, dim=1) if learned_var else (out, torch.zeros_like(out))
        sab, s1 = S.ex("sqrt_ab", t), S.ex("sqrt_1mab", t)
        eps_hat = core.mean_to_eps(core.to_mean(param, f, x, t, S), x, t, S)
        x0_hat = (x - s1 * eps_hat) / sab
        if ti < 15:
            last_x0.append(x0_hat)
        if stochastic and K > 1 and ti < k_below:
            outs = torch.stack([model(x, t) for _ in range(K)])  # K,n,4 (K,n,2 with fixed variance)
            fk, vk = outs[..., :dim], (outs[..., dim:] if learned_var else torch.zeros_like(outs))
            ek = torch.stack([core.mean_to_eps(core.to_mean(param, fk[i], x, t, S), x, t, S) for i in range(K)])
            xk = (x[None] - s1[None] * ek) / sab[None]
            spreads = {"eps_spread": ek.std(0).mean(1), "v_spread": vk.std(0).mean(1),
                       "x0_spread": xk.std(0).mean(1)}
        else:
            spreads = {}
        for w, (lo, hi) in WINDOWS.items():
            if lo <= ti < hi:
                cnt[w] += 1
                acc[f"v_mean|{w}"] += v.mean(1)
                for q, val in spreads.items():
                    acc[f"{q}|{w}"] += val
        if learned_var:
            var = floor + torch.exp(S.ex("post_logvar", t)) * torch.exp(v)
        else:
            var = S.ex("betas", t).expand(n, dim)
        mu = core.to_mean(param, f, x, t, S)
        x = mu + var.sqrt() * torch.randn(n, dim, generator=g, device=device) if ti > 0 else mu
    scores = {k: (a / cnt[k.split("|")[1]]).cpu().numpy() for k, a in acc.items()
              if stochastic or k.startswith("v_mean")}
    traj = torch.stack(last_x0)  # t = 14..0
    scores["aithal_x0|t<8"] = traj[-8:].var(0).mean(1).cpu().numpy()  # unbiased, as in the earlier results
    scores["aithal_x0|t<=8"] = pm.hal_score(traj[-9:].cpu().numpy())
    if x.shape[1] == 1:
        scores["aithal_x0|t<15"] = pm.hal_score(traj.cpu().numpy())  # the paper's 1D window
    return x.cpu().numpy(), scores


def main():
    pt, cfg_path, out_path = sys.argv[1:4]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 20000
    K = int(sys.argv[5]) if len(sys.argv) > 5 else 16
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    cfg = json.load(open(cfg_path))["config"]
    vnn = cfg.get("runner") == "vnn"  # otherwise core.Denoiser, the paper's deterministic model
    model = (make_vnn(cfg) if vnn else core.make_model(cfg)).to(device)
    model.load_state_dict(torch.load(pt, map_location=device))
    model.eval()
    real, modes, _ = core.get_data(cfg)
    sigma = core.empirical_sigma(real, modes)
    S = core.Schedule(T=cfg.get("T", 1000))
    res = {"config": cfg, "n": n, "K": K, "runs": {}}
    for seed in (100, 101):
        torch.manual_seed(seed)  # trunk noise uses the global RNG
        x, scores = run(model, cfg["param"], S, n, K, device, seed=seed, stochastic=vnn and cfg["trunk"] == "on",
                        learned_var=cfg.get("learned_var", vnn))
        d = np.sqrt(((x[:, None] - modes[None]) ** 2).sum(-1)).min(1)
        hall = ~(d < 6 * sigma)  # non-finite samples count as hallucinations
        r = {"n_hall": int(hall.sum()), "hall_rate": float(hall.mean()),
             "metrics": core.sample_metrics(x, modes, sigma, real=real), "scores": {}}
        for k, s in scores.items():
            r["scores"][k] = pm.report(s, hall)
        res["runs"][str(seed)] = r
        print(f"seed {seed}: n_hall {r['n_hall']} ({100*r['hall_rate']:.2f}%)", flush=True)
        for k, v in r["scores"].items():
            print(f"  {k:22s} AUROC {v['auroc']:.3f}  mean hall {v['mean_hall']}  in {v['mean_in']:.4g}", flush=True)
    json.dump(res, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main()

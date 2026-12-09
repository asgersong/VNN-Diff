"""Det scoring for Gaussian25 at T = 500.

Samples a det toy model exactly as param_study/spread_halluc.run does for det models (same generator and
seed, so the same x as results/recursive/g0/*_scored.npz up to GPU non-determinism) and records, per sample:
  hal_w{3,5,8,9}    Hal(x), population variance of the driving pred-x0 over the last w steps (w=9 is t<=8,
                    the paper's window used by exp_recursive.py)
  jspread_t<{3,5,9} det jittered-input spread, as unc_guided/ug_toy.py: std over K passes of x0 at
                    x_t + sqrt(beta_t) xi (pass 0 unjittered), averaged over the window. K = 16 over t<=8
                    matches the cost of the VNN spread arm. Jitter noise uses its own generator.
Usage: python g25_score.py <model.pt> <cfg json> <out.npz> [n] [K]
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/gaussians")
import json
import os
import sys

import numpy as np
import torch

HERE = layout.workdir("overnight/compare")
PS = os.path.join(HERE, "..", "..", "param_study")
import core  # noqa: E402
from vnndiff import metrics as pm  # noqa: E402

WINS = (3, 5, 8, 9)
JWINS = (3, 5, 9)


@torch.no_grad()
def run_det(model, param, S, n, K, device, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    gj = torch.Generator(device=device).manual_seed(seed + 777)
    x = torch.randn(n, 2, generator=g, device=device)
    last = []
    jacc = {w: torch.zeros(n, device=device) for w in JWINS}
    for ti in range(S.T - 1, -1, -1):
        t = torch.full((n,), ti, device=device, dtype=torch.long)
        f = model(x, t)
        sab, s1 = S.ex("sqrt_ab", t), S.ex("sqrt_1mab", t)
        eps = core.mean_to_eps(core.to_mean(param, f, x, t, S), x, t, S)
        x0 = (x - s1 * eps) / sab
        if ti < max(WINS):
            last.append(x0)
        if ti < max(JWINS) and K > 1:
            xs = [x0]
            sb = S.ex("betas", t).sqrt()
            for _ in range(K - 1):
                xi = x + sb * torch.randn(x.shape, generator=gj, device=device)
                fk = model(xi, t)
                ek = core.mean_to_eps(core.to_mean(param, fk, xi, t, S), xi, t, S)
                xs.append((xi - s1 * ek) / sab)
            sp = torch.stack(xs).std(0).mean(1)
            for w in JWINS:
                if ti < w:
                    jacc[w] += sp
        var = S.ex("betas", t).expand(n, 2)
        mu = core.to_mean(param, f, x, t, S)
        x = mu + var.sqrt() * torch.randn(n, 2, generator=g, device=device) if ti > 0 else mu
    traj = torch.stack(last).cpu().numpy()  # t = max(WINS)-1 .. 0
    sc = {f"hal_w{w}": pm.hal_score(traj[-w:]) for w in WINS}
    sc.update({f"jspread_t<{w}": (jacc[w] / w).cpu().numpy() for w in JWINS})
    return x.cpu().numpy(), sc


def score(pt, cfg, out_npz, n=102_500, K=16, device="cuda:0"):
    model = core.make_model(cfg).to(device)
    model.load_state_dict(torch.load(pt, map_location=device))
    model.eval()
    real, modes, _ = core.get_data(cfg)
    sigma = core.empirical_sigma(real, modes)
    S = core.Schedule(T=cfg["T"])
    torch.manual_seed(cfg["seed"] + 500)
    x, sc = run_det(model, cfg["param"], S, n, K, device, cfg["seed"] + 500)
    d = np.sqrt(((x[:, None] - modes[None]) ** 2).sum(-1)).min(1)
    hall = ~(d < 6 * sigma)
    np.savez_compressed(out_npz, x=x.astype(np.float32), hall=hall, **sc)
    res = dict(n=int(n), K=K, metrics=core.sample_metrics(x, modes, sigma, real=real), n_hall=int(hall.sum()),
               scores={k: pm.report(v, hall) for k, v in sc.items()})
    json.dump(res, open(out_npz + ".json", "w"), indent=1)
    return res


if __name__ == "__main__":
    pt, js, out = (os.path.abspath(a) for a in sys.argv[1:4])
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 102_500
    K = int(sys.argv[5]) if len(sys.argv) > 5 else 16
    cfg = json.load(open(js))["config"]
    os.chdir(PS)
    r = score(pt, cfg, out, n, K)
    print(r["n_hall"], {k: (round(v["auroc"], 4), round(v["keep95"]["removed"], 1))
                        for k, v in r["scores"].items()}, flush=True)

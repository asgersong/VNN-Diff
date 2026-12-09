"""Experiment C — model-free sensitivity of each mean parameterization to output error.

net_fn = Oracle output (Bayes-optimal, any param) + perturbation, applied at every reverse step:
  rel : f_hat = f + delta * rms_batch(f) * z     (fixed relative precision)
  abs : f_hat = f + delta * z                    (fixed error floor in output units)
z ~ N(0, I) fresh each step, drawn from its own generator (seeded per sampling seed), so
for a given seed the sampler noise AND the perturbation noise are shared across params/deltas
(common random numbers).

Also: analytic amplification of a unit (relative / absolute) error in f into the implied eps, per t.
Run: CUDA_VISIBLE_DEVICES=2 python exp_c_oracle.py
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/gaussians")
import json
import os
import sys
import time

import numpy as np
import torch

import core

OUT = "results/c_oracle_sensitivity"
N = 10000
SEEDS = [0, 1, 2]
DELTAS = [0.0, 1e-4, 3e-4, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
MODELS = ("rel", "abs")


def rms(a):
    return a.pow(2).mean().sqrt()


def make_net(oracle, param, model, delta, zgen):
    def fn(x, t):
        f = oracle.output(param, x, t)
        if delta == 0:
            return f
        z = torch.randn(f.shape, generator=zgen, device=f.device)
        scale = delta * rms(f) if model == "rel" else delta
        return f + scale * z
    return fn


@torch.no_grad()
def amplification(oracle, S, real, device, n=20000, seed=7):
    """Per t: d eps/d f (scalar), rms(f), rms(oracle implied eps), rms(true eps)."""
    g = torch.Generator(device=device).manual_seed(seed)
    x0 = torch.as_tensor(real, device=device)[torch.randint(len(real), (n,), generator=g, device=device)]
    eps = torch.randn(n, 2, generator=g, device=device)
    out = {p: dict(deps_df=np.zeros(S.T), rms_f=np.zeros(S.T)) for p in core.PARAMS}
    rms_eps_or = np.zeros(S.T)
    for ti in range(S.T):
        t = torch.full((n,), ti, device=device, dtype=torch.long)
        xt = S.ex("sqrt_ab", t) * x0 + S.ex("sqrt_1mab", t) * eps
        mu = oracle.mean(xt, t)
        e_or = core.mean_to_eps(mu, xt, t, S)
        rms_eps_or[ti] = rms(e_or).item()
        for p in core.PARAMS:
            f = core.from_mean(p, mu, xt, t, S)
            # d eps/d f: perturb f by a unit vector and push it through to_mean -> mean_to_eps (affine, exact)
            e1 = core.mean_to_eps(core.to_mean(p, f + 1.0, xt, t, S), xt, t, S)
            d = (e1 - e_or).mean().item()
            out[p]["deps_df"][ti] = d
            out[p]["rms_f"][ti] = rms(f).item()
    # cross-check d eps/d f against closed form from the Schedule (float64)
    c = S.c.numpy(); c1 = S.c1.numpy()
    closed = {"eps": np.ones(S.T), "x0": -c1 / c, "mu": -1 / c, "mu_res": -1 / c, "mu_skipA": -1 / c}
    arrs = {"t": np.arange(S.T), "rms_eps_oracle": rms_eps_or, "rms_eps_true": np.ones(S.T)}
    for p in core.PARAMS:
        num = out[p]["deps_df"]
        ok = np.abs(closed[p]) > 1e-3  # float32 numeric derivative is meaningless where c1 ~ 1e-24
        relerr = np.max(np.abs(num[ok] - closed[p][ok]) / np.abs(closed[p][ok]))
        print(f"[amp] {p}: numeric vs closed-form d eps/d f max rel err {relerr:.2e} over {ok.sum()} t")
        arrs[f"{p}_deps_df"] = closed[p]
        arrs[f"{p}_rms_f"] = out[p]["rms_f"]
        arrs[f"{p}_amp_abs"] = np.abs(closed[p])
        arrs[f"{p}_amp_rel"] = np.abs(closed[p]) * out[p]["rms_f"] / rms_eps_or
        arrs[f"{p}_amp_rel_vs_true_eps"] = np.abs(closed[p]) * out[p]["rms_f"]
    return arrs


def main():
    os.chdir(layout.workdir("param_study"))
    os.makedirs(OUT, exist_ok=True)
    device = "cuda:0"
    real, modes, s = core.gaussian8(N, seed=1234)
    sigma = core.empirical_sigma(real, modes)
    S = core.Schedule()
    oracle = core.Oracle(modes, s, S, device)

    t0 = time.time()
    amp = amplification(oracle, S, real, device)
    np.savez(os.path.join(OUT, "amplification.npz"), **amp)
    print(f"[amp] done {time.time()-t0:.1f}s", flush=True)

    deltas = DELTAS if len(sys.argv) < 2 else [float(d) for d in sys.argv[1].split(",")]
    rows, samples = [], {}
    for model in MODELS:
        for param in core.PARAMS:
            for delta in deltas:
                if delta == 0 and model == "abs":
                    continue  # identical to rel delta=0
                for seed in SEEDS:
                    zgen = torch.Generator(device=device).manual_seed(10_000 + seed)
                    x = core.sample(make_net(oracle, param, model, delta, zgen), param, S, N, device,
                                    seed=seed).cpu().numpy()
                    fin = np.isfinite(x).all(1)
                    xm = np.where(fin[:, None], x, 1e6)  # non-finite counted as hallucinated
                    met = core.sample_metrics(xm, modes, sigma, real=real)
                    met.update(param=param, model=model, delta=delta, seed=seed, n_nonfinite=int((~fin).sum()))
                    rows.append(met)
                    if seed == 0:
                        samples[f"{model}_{param}_d{delta:g}"] = x.astype(np.float32)
                ms = [r for r in rows if r["param"] == param and r["model"] == model and r["delta"] == delta]
                print(f"{model:3s} {param:8s} d={delta:<7g} in6 {100*np.mean([r['in6'] for r in ms]):6.2f}% "
                      f"modes {np.mean([r['modes_covered'] for r in ms]):.1f} meanD {np.mean([r['mean_dist'] for r in ms]):.4f} "
                      f"kld {np.mean([r['kld'] for r in ms]):.3f}  ({time.time()-t0:.0f}s)", flush=True)
        with open(os.path.join(OUT, "sensitivity.json"), "w") as fh:
            json.dump(dict(N=N, seeds=SEEDS, deltas=deltas, sigma=sigma, rows=rows), fh, indent=1)
    np.savez_compressed(os.path.join(OUT, "samples_all_seed0.npz"), real=real, modes=modes, **samples)
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()

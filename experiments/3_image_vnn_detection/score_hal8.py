"""Compute-matched detection on SIMPLE SHAPES generation-1 models: post-hoc Hal(x) averaged over D noise draws.
One draw is the released recipe (15 network passes per image, posthoc.score). Here it is repeated D times with
independent forward noise and the per-image scores are averaged, so D = 8 costs 120 passes, the same as a spread
score with K = 8 (the stored runs add the one-draw Hal pass in the same loop, 135 in total). Reports AUROC and removed/kept for the mean of the first 1, 2, 4, 8 draws on the full sample set,
next to the stored one-draw Hal and the stored spread (VNN spread for VNN models, det jitter spread for det models).
Usage: python score_hal8.py <model: det_s0..4 | vnn_mid_s0..4> <out_dir> [draws=8] [n=all]
Writes <out_dir>/<model>_hal8.npz (hal per draw, labels) and <out_dir>/<model>_hal8.json.
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/shapes")
import json
import os
import sys
import time

import numpy as np
import torch

HERE = layout.workdir("overnight/hal8")
RES = os.path.abspath(os.path.join(HERE, "..", ".."))
import posthoc  # noqa: E402
import train  # noqa: E402
from diffusion import GaussianDiffusion  # noqa: E402


def prefix(name):
    kind, s = name.rsplit("_s", 1)
    if int(s) >= 3:
        return f"{RES}/overnight/seeds5/runs/{name}"
    return f"{RES}/shapes_study/runs/{'p3' if kind == 'det' else 'mid'}/{name}"


if __name__ == "__main__":
    name, out = sys.argv[1:3]
    D = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    n = int(sys.argv[4]) if len(sys.argv) > 4 else None
    dev = "cuda:0"
    src = prefix(name)
    rec = json.load(open(src + ".json"))
    cfg = {**train.DEFAULTS, **rec["config"]}
    S = np.load(src + "_samples.npz")
    X, hall = S["X"][:n], S["lab_hall"][:n].astype(bool)
    model = train.make_model(cfg).to(dev)
    model.load_state_dict(torch.load(src + ".pt", map_location=dev))
    diff = GaussianDiffusion(1000, dev)
    lo, hi, n_t = cfg["posthoc"]
    t0, draws = time.time(), []
    for d in range(D):
        r = posthoc.score(model, diff, X, lo, hi, n_t, K=0, seed=cfg["seed"] + 30_000 + 10 * d, device=dev, batch=100)
        draws.append(r["hal"].astype(np.float32))
        print(f"[{name}] draw {d + 1}/{D} AUROC of this draw {train.pm.report(draws[-1], hall)['auroc']:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    H = np.stack(draws)
    rep = {"model": name, "n": int(len(X)), "n_hall": int(hall.sum()), "passes_per_draw": int(n_t), "seconds": time.time() - t0,
           "mean_of_draws": {str(m): train.pm.report(H[:m].mean(0), hall) for m in (1, 2, 4, 8) if m <= D},
           "single_draws_auroc": [train.pm.report(h, hall)["auroc"] for h in H],
           "stored_hal_one_draw": train.pm.report(S["hal"][:n], hall)}
    sp_src = S if "spread" in S else None
    if name.startswith("det"):
        j = f"{RES}/shapes_study/runs/jspread_g0/{name}_samples.npz"
        sp_src = np.load(j) if os.path.exists(j) else None
    if sp_src is not None and "spread" in sp_src:
        rep["stored_spread_K8"] = train.pm.report(sp_src["spread"][:n], hall)
        rep["stored_spread_kind"] = "det jitter spread" if name.startswith("det") else "VNN spread"
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(f"{out}/{name}_hal8.npz", hal_draws=H, lab_hall=hall)
    json.dump(rep, open(f"{out}/{name}_hal8.json", "w"), indent=1)
    f = lambda r: f"AUROC {r['auroc']:.3f} keep95 removes {r['keep95']['removed']:.1f}"
    print(f"[{name}] n {len(X)} hall {hall.sum()} | " + " | ".join(f"mean of {m}: {f(r)}" for m, r in rep["mean_of_draws"].items()) +
          f" | stored one draw: {f(rep['stored_hal_one_draw'])}" +
          (f" | {rep['stored_spread_kind']}: {f(rep['stored_spread_K8'])}" if "stored_spread_K8" in rep else ""), flush=True)

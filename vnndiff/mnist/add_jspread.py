"""Add the det control's post-hoc spread ("jspread": x0 std over K fresh forward-noise draws per t, ddpm.posthoc with
jitter=True) to a finished det train.py run, so it can serve as generation 0 of a det spread arm. Samples, labels, hal
scores and metrics are copied unchanged. Writes <dst>/<name>.json and <dst>/<name>_samples.npz.
Usage: python add_jspread.py <src_prefix> <dst_dir> [K=8] [n=all]   e.g. runs/g0/det_s0 runs/jspread_g0
"""
import json
import os
import sys

import numpy as np
import torch

import train
from ddpm import DDPM

if __name__ == "__main__":
    src, dst = sys.argv[1:3]
    K = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    n = int(sys.argv[4]) if len(sys.argv) > 4 else None
    dev = "cuda:0"
    name = os.path.basename(src)
    rec = json.load(open(src + ".json"))
    cfg = {**train.DEFAULTS, **rec["config"], "K": K, "jitter": True}
    S = dict(np.load(src + "_samples.npz"))
    if n:
        S = {k: v[:n] for k, v in S.items()}
    model = train.make_model(cfg).to(dev)
    model.load_state_dict(torch.load(src + ".pt", map_location=dev))
    ddpm = DDPM(device=dev)
    X, Y = S["X"], S["Y"]
    for key, win in (("", cfg["posthoc"]), ("_paper", cfg["posthoc_paper"])):
        r = ddpm.posthoc(model, X, Y, *win, K=K, seed=cfg["seed"] + 20_000, jitter=True)
        S[f"spread{key}"] = r["spread"]
        # stored hal is kept; a rescore matches it only on the same GPU model (CUDA random draws depend on the card)
        print(f"[{name}] hal{key} rescored vs stored, corr {np.corrcoef(r['hal'], S[f'hal{key}'])[0, 1]:.3f}", flush=True)
    m = min(cfg["n_maps"], len(X))
    if m:
        r = ddpm.posthoc(model, X[:m], Y[:m], *cfg["posthoc"], K=K, seed=cfg["seed"] + 20_000, maps=True, jitter=True)
        S["spread_map"] = r["spread_map"]
    rec["config"] = cfg
    os.makedirs(dst, exist_ok=True)
    np.savez_compressed(os.path.join(dst, f"{name}_samples.npz"), **S)
    with open(os.path.join(dst, f"{name}.json"), "w") as fh:
        json.dump(rec, fh, indent=1)
    print(f"[{name}] jspread K={K} on {len(X)}: mean {S['spread'].mean():.4g}", flush=True)

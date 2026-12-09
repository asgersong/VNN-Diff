"""Add the det control's post-hoc spread ("jspread": x0 std over K fresh forward-noise draws per t, posthoc.py with
jitter=True) to a finished det train.py run, so it can serve as generation 0 of a det spread arm. The samples, labels
and every existing score are copied unchanged. Writes <dst>/<name>.json and <dst>/<name>_samples.npz.
Usage: python add_jspread.py <src_prefix> <dst_dir> [K=8] [n=all]   e.g. runs/p3/det_s0 runs/jspread_g0
"""
import json
import os
import sys

import numpy as np
import torch

import posthoc
import train
from diffusion import GaussianDiffusion

if __name__ == "__main__":
    src, dst = sys.argv[1:3]
    K = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    n = int(sys.argv[4]) if len(sys.argv) > 4 else None
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    name = os.path.basename(src)
    rec = json.load(open(src + ".json"))
    cfg = {**train.DEFAULTS, **rec["config"], "K": K, "traj_K": 0, "jitter": True}
    S = dict(np.load(src + "_samples.npz"))
    if n:
        S = {k: v[:n] if len(v) == len(S["X"]) else v for k, v in S.items()}
    model = train.make_model(cfg).to(dev)
    model.load_state_dict(torch.load(src + ".pt", map_location=dev))
    lo, hi, n_t = cfg["posthoc"]
    res = posthoc.score(model, GaussianDiffusion(1000, dev), S["X"], lo, hi, n_t, K=K, seed=cfg["seed"] + 20_000,
                        device=dev, jitter=True, batch=min(100, len(S["X"])))
    S["spread"], S["spread_map"] = res["spread"].astype(np.float32), res["spread_map"]
    hall = S["lab_hall"].astype(bool)
    rec["config"] = cfg
    rec.setdefault("scores", {})["spread"] = train.pm.report(S["spread"], hall)
    os.makedirs(dst, exist_ok=True)
    np.savez_compressed(os.path.join(dst, f"{name}_samples.npz"), **S)
    with open(os.path.join(dst, f"{name}.json"), "w") as fh:
        json.dump(rec, fh, indent=1)
    print(f"[{name}] jspread K={K} on {len(S['X'])}: {rec['scores']['spread']}", flush=True)

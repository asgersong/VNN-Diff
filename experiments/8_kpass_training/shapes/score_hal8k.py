"""Hal(x) averaged over D noise draws (D = 8 matches the cost of the 8-pass spread) for the K-pass and no-dropout runs on
SIMPLE SHAPES (ledger C10). Same procedure as experiments/3_image_vnn_detection/score_hal8.py (the main generation-1 models): the released
post hoc recipe (15 passes per image, posthoc.score) repeated D times with independent forward noise, per-image scores
averaged. Scores the stored samples of each run with its final weights (<run>.pt, the weights that sampled and scored
them). Eval mode, so dropout is off in every model. Added on 13 December for the no-dropout runs.
Usage: python score_hal8k.py <run prefix, e.g. ../nodrop/runs/knd1_s0> <out_dir> [draws=8] [n=all]
Writes <out_dir>/<run>_hal8.npz and <out_dir>/<run>_hal8.json."""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/shapes")
import json
import os
import sys
import time

import numpy as np
import torch

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
HERE = layout.workdir("overnight/ktrain/hal8k")
RES = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
import posthoc  # noqa: E402
import train  # noqa: E402
from diffusion import GaussianDiffusion  # noqa: E402

if __name__ == "__main__":
    src, out = os.path.abspath(sys.argv[1]), sys.argv[2]
    name = os.path.basename(src)
    D = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    n = int(sys.argv[4]) if len(sys.argv) > 4 else None
    dev = "cuda:0"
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
    rep = {"run": name, "n": int(len(X)), "n_hall": int(hall.sum()), "passes_per_draw": int(n_t), "seconds": time.time() - t0,
           "gpu": torch.cuda.get_device_name(0),
           "mean_of_draws": {str(m): train.pm.report(H[:m].mean(0), hall) for m in (1, 2, 4, 8) if m <= D},
           "single_draws_auroc": [train.pm.report(h, hall)["auroc"] for h in H],
           "stored_hal_one_draw": train.pm.report(S["hal"][:n], hall),
           "stored_spread_K8": train.pm.report(S["spread"][:n], hall)}
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(f"{out}/{name}_hal8.npz", hal_draws=H, lab_hall=hall)
    json.dump(rep, open(f"{out}/{name}_hal8.json", "w"), indent=1)
    f = lambda r: f"AUROC {r['auroc']:.3f}"
    print(f"[{name}] n {len(X)} hall {hall.sum()} | " + " | ".join(f"mean of {m}: {f(r)}" for m, r in rep["mean_of_draws"].items()) +
          f" | stored one draw: {f(rep['stored_hal_one_draw'])} | stored spread: {f(rep['stored_spread_K8'])}", flush=True)

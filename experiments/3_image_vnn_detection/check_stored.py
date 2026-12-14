"""Does the stored one-draw Hal of a generation-1 run reproduce? Reruns posthoc.score with the seed and batch size of
vnndiff/shapes/train.py (seed + 20000, default batch 100) and K = 0, and compares with the hal stored in
<run>_samples.npz. The stored run used K passes after the Hal pass, which only moves the VNN's own noise stream.
Usage: python check_stored.py <run prefix without extension> [more prefixes]   (GPU via CUDA_VISIBLE_DEVICES)"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/shapes")
import json
import os
import sys

import numpy as np
import torch

HERE = layout.workdir("overnight/hal8")
import train  # noqa: E402
import posthoc  # noqa: E402
from vnndiff import metrics as pm  # noqa: E402
from diffusion import GaussianDiffusion  # noqa: E402

for pre in sys.argv[1:]:
    cfg = {**train.DEFAULTS, **json.load(open(pre + ".json"))["config"]}
    S = np.load(pre + "_samples.npz")
    X, lab, stored = S["X"], S["lab_hall"].astype(bool), S["hal"]
    model = train.make_model(cfg).to("cuda:0")
    model.load_state_dict(torch.load(pre + ".pt", map_location="cuda:0"))
    lo, hi, n_t = cfg["posthoc"]
    r = posthoc.score(model, GaussianDiffusion(1000, "cuda:0"), X, lo, hi, n_t, K=0, seed=cfg["seed"] + 20_000,
                      device="cuda:0")["hal"]
    out = dict(run=os.path.basename(pre), stored_auroc=pm.report(stored, lab)["auroc"], rerun_auroc=pm.report(r, lab)["auroc"],
               corr=float(np.corrcoef(stored, r)[0, 1]), max_rel_diff=float(np.abs(r - stored).max() / stored.mean()),
               mean_stored=float(stored.mean()), mean_rerun=float(r.mean()))
    print(json.dumps(out), flush=True)

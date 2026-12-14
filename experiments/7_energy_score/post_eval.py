"""Evaluation of finished SIMPLE SHAPES VNN runs for ledger G (energy-score training) and figure energy_spread_vs_error.

For every run given as <run_dir>:<name>:
  heldout    seeds5/eval_loss.py on the final weights: eps error of the mean of 10 passes, mean one-pass error, variance
             across passes, error with the noise off, on 1000 validation images x 8 (t, eps) points (as ledger C2).
  by_epoch   ktrain.eval_spread on the saved checkpoints (epochs 25, 50, 75 and the final weights = epoch 100):
             variance across K = 8 passes and squared error of their mean, in eps space, on 256 validation images at
             t = 10, 200, 500, 800, 950.
Usage: python post_eval.py <out json> <run_dir>:<name> [...]      (GPU via CUDA_VISIBLE_DEVICES; resumes per run)
Run it on a GPU without TF32 or with NVIDIA_TF32_OVERRIDE=0: TF32 puts a floor of about 1e-9 on the variance (ledger H3).
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/shapes", "experiments/8_kpass_training/shapes", "experiments/3_image_vnn_detection")
import json
import os
import sys

import torch

HERE = layout.workdir("overnight/energy")
SH = os.path.abspath(os.path.join(HERE, "..", "..", "shapes_study"))
import train  # noqa: E402
import train_k as tk  # noqa: E402
import eval_loss as el  # noqa: E402
from diffusion import GaussianDiffusion  # noqa: E402

el.SH = SH
el.BS = int(os.environ.get("PE_BS", el.BS))   # smaller batch for the held-out part on an 11 GB card
DEV = "cuda:0"
out_path = sys.argv[1]
res = json.load(open(out_path)) if os.path.exists(out_path) else {}
diff = GaussianDiffusion(1000, DEV)
val = el.points(os.path.join(SH, "data", "val.npz"), 12345)
for spec in sys.argv[2:]:
    run_dir, name = spec.split(":")
    if name in res:
        continue
    cfg = {**train.DEFAULTS, **json.load(open(os.path.join(run_dir, f"{name}.json")))["config"]}
    model = tk.share_dropout(train.make_model(cfg)).to(DEV)   # as train_es.py and train_k.py build it
    model.noise = cfg["noise"]
    r = {"by_epoch": {}}
    for ep, f in ((25, f"{name}_e25.pt"), (50, f"{name}_e50.pt"), (75, f"{name}_e75.pt"), (100, f"{name}.pt")):
        p = os.path.join(run_dir, f)
        if not os.path.exists(p):
            continue
        model.load_state_dict(torch.load(p, map_location=DEV))
        r["by_epoch"][str(ep)] = tk.eval_spread(model, diff, 8, DEV)
    model.eval()     # the final weights are loaded last
    r["heldout"] = el.evaluate(model, diff, True, *val)
    res[name] = r
    json.dump(res, open(out_path, "w"), indent=1)
    h, e = r["heldout"], r["by_epoch"]
    print(name, "heldout mse_of_mean %.5f one-pass %.5f spread %.2e noise off %.5f" % (
        h["mse_of_mean"], h["mse_mean_loss"], h["spread"], h["mse_noise_off"]), "| var/err at t=200, 800 by epoch:",
        {k: (round(v["200"]["spread"] / v["200"]["mse"], 3), round(v["800"]["spread"] / v["800"]["mse"], 3))
         for k, v in e.items()}, flush=True)

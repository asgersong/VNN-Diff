"""Bottleneck VNN trained on the error of the K-pass mean only (SIMPLE SHAPES, generation 1).

Each training step makes K = 8 noise predictions per noisy image, averages them, and takes the squared error of the
average against the true noise. There is no term on the spread across the passes (var_weight = 0 in train_k.py, so
its Gaussian likelihood is logged and has no gradient). Everything else is the one-pass bottleneck model `vnn_mid`
(vnndiff/shapes/train.py, overnight/seeds5): hybrid loss with the learned-variance term on the K-mean output, prior KL
0.01 with prior std 0.3, AdamW 1e-4, batch 128, 100 epochs, 5,500 samples with 250 steps and one pass per step,
post hoc Hal(x) and VNN spread over 8 passes.

train_k.py is used unchanged. micro_batch 16 (8 accumulation steps per batch of 128) fits K = 8 on an A40.
TF32 is switched off (ledger H3).

Usage: python run_kmean.py <seed>[_smoke] <out_dir>      (GPU via CUDA_VISIBLE_DEVICES)
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import json
import os
import sys

import torch

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
HERE = layout.workdir("overnight/ktrain/kmean")
RES = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
import train_k  # noqa: E402

CFG = dict(epochs=100, batch_size=128, micro_batch=16, lr=1e-4, ema=0.9995, n_samples=5500, sample_batch=200, steps=250,
           window=[700, 850], posthoc=[700, 850, 15], K=8, traj_K=0, model="vnn", noise="middle", learned_var=True,
           vlb_weight=1.0, prior_kl=0.01, prior_std=0.3, save_every=25,
           train_K=8, var_weight=0.0, var_params="stds")
SMOKE = dict(epochs=2, n_samples=40, sample_batch=20, save_every=0)

if __name__ == "__main__":
    arg, out = sys.argv[1], sys.argv[2]
    smoke = arg.endswith("_smoke")
    seed = int(arg.removesuffix("_smoke"))
    cfg = dict(CFG, seed=seed, name=f"kmean8_s{seed}" + ("_smoke" if smoke else ""), **(SMOKE if smoke else {}))
    js = os.path.join(out, cfg["name"] + ".json")
    if os.path.exists(js) and not smoke:
        print("exists, skipping:", js)
        sys.exit(0)
    print(f"[{cfg['name']}] K-mean error only: train_K {cfg['train_K']}, var_weight {cfg['var_weight']}, cudnn.allow_tf32",
          torch.backends.cudnn.allow_tf32, "| GPU", torch.cuda.get_device_name(0), flush=True)
    rec = train_k.run(cfg, out)
    assert all(e["var_weight"] == 0.0 for e in rec["loss_curve"])

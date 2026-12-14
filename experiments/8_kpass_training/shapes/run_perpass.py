"""Bottleneck VNN trained on the per-pass loss averaged over K passes (SIMPLE SHAPES, generation 1).

Each training step makes K = 8 noise predictions per noisy image. The squared error against the true noise and the
learned-variance (vb) term are computed for each pass and averaged over the passes. This is what train_step(samples=K)
of the VNN reference library does (external/variational-nn-pytorch/networks/network.py). There is no term on the
spread across the passes (var_weight = 0). The sister run kmean8 (../kmean/) takes the loss on the K-mean output.
The two differ by the spread: mean over passes of (out_k - eps)^2 = (mean out - eps)^2 + (K - 1) / K * variance.
Everything else is the one-pass bottleneck model `vnn_mid` (vnndiff/shapes/train.py, overnight/seeds5): prior KL 0.01
with prior std 0.3, AdamW 1e-4, batch 128, 100 epochs, 5,500 samples with 250 steps and one pass per step, post hoc
Hal(x) and VNN spread over 8 passes.

train_k.py with per_pass = True. micro_batch 16 (8 accumulation steps per batch of 128). TF32 is switched off
(ledger H3).

Usage: python run_perpass.py <seed>[_smoke] <out_dir>      (GPU via CUDA_VISIBLE_DEVICES)
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import os
import sys

import torch

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
HERE = layout.workdir("overnight/ktrain/perpass")
RES = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
import train_k  # noqa: E402

CFG = dict(epochs=100, batch_size=128, micro_batch=16, lr=1e-4, ema=0.9995, n_samples=5500, sample_batch=200, steps=250,
           window=[700, 850], posthoc=[700, 850, 15], K=8, traj_K=0, model="vnn", noise="middle", learned_var=True,
           vlb_weight=1.0, prior_kl=0.01, prior_std=0.3, save_every=25,
           train_K=8, var_weight=0.0, var_params="stds", per_pass=True)
SMOKE = dict(epochs=2, n_samples=40, sample_batch=20, save_every=0)

if __name__ == "__main__":
    arg, out = sys.argv[1], sys.argv[2]
    smoke = arg.endswith("_smoke")
    seed = int(arg.removesuffix("_smoke"))
    cfg = dict(CFG, seed=seed, name=f"kpp8_s{seed}" + ("_smoke" if smoke else ""), **(SMOKE if smoke else {}))
    js = os.path.join(out, cfg["name"] + ".json")
    if os.path.exists(js) and not smoke:
        print("exists, skipping:", js)
        sys.exit(0)
    print(f"[{cfg['name']}] per-pass loss averaged over K: train_K {cfg['train_K']}, per_pass {cfg['per_pass']}, var_weight "
          f"{cfg['var_weight']}, cudnn.allow_tf32", torch.backends.cudnn.allow_tf32, "| GPU", torch.cuda.get_device_name(0), flush=True)
    rec = train_k.run(cfg, out)
    assert all(e["var_weight"] == 0.0 and "mse_kmean" in e for e in rec["loss_curve"])
    K = cfg["train_K"]                                   # identity between the per-pass and the K-mean squared error
    for e in rec["loss_curve"]:
        assert abs(e["mse"] - e["mse_kmean"] - (K - 1) / K * e["spread"]) <= 1e-4 * e["mse"] + 1e-9, e
    print(f"[{cfg['name']}] identity mse = mse_kmean + (K - 1) / K * spread holds in every epoch", flush=True)

"""Bottleneck VNN trained with K passes and a Gaussian likelihood on the spread (SIMPLE SHAPES, generation 1).

The loss of ledger C6 on the bottleneck model, which had no valid full run (the runs of 29 November stopped with
out-of-memory, earlier ones predate the shared dropout mask). Each training step makes K = 8 noise predictions per
noisy image: mu = their mean, v = their per-pixel variance.
  loss = ||eps - mu||^2 + vb term on mu + 0.01 * prior KL
  and, for the noise-scale parameters only, var_weight * 0.5 * [ r^2 / (v + 1e-6) + log(v + 1e-6) ], r = eps - mu fixed
The likelihood weight is 0 for the first 9 epochs and ramps to 1 over epochs 10 to 19 (train_k defaults, as in the
decoder-noise runs of C6). Everything else is the one-pass bottleneck model `vnn_mid`: prior std 0.3, AdamW 1e-4,
batch 128, 100 epochs, 5,500 samples with 250 steps and one pass per step, post hoc Hal(x) and VNN spread over 8
passes. Sister runs: kmean8 (../kmean/, no spread term) and kpp8 (../perpass/, per-pass loss).

train_k.py unchanged in this mode. micro_batch 16. TF32 is switched off (ledger H3).

Usage: python run_klik.py <seed>[_smoke] <out_dir>      (GPU via CUDA_VISIBLE_DEVICES)
The smoke run has 2 epochs with the likelihood at full weight in the second one.
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import os
import sys

import torch

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
HERE = layout.workdir("overnight/ktrain/klik")
RES = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
import train_k  # noqa: E402

CFG = dict(epochs=100, batch_size=128, micro_batch=16, lr=1e-4, ema=0.9995, n_samples=5500, sample_batch=200, steps=250,
           window=[700, 850], posthoc=[700, 850, 15], K=8, traj_K=0, model="vnn", noise="middle", learned_var=True,
           vlb_weight=1.0, prior_kl=0.01, prior_std=0.3, save_every=25,
           train_K=8, var_weight=1.0, var_floor=1e-6, var_start=10, var_ramp=10, var_params="stds", per_pass=False)
SMOKE = dict(epochs=2, n_samples=40, sample_batch=20, save_every=0, var_start=1, var_ramp=1)

if __name__ == "__main__":
    arg, out = sys.argv[1], sys.argv[2]
    smoke = arg.endswith("_smoke")
    seed = int(arg.removesuffix("_smoke"))
    cfg = dict(CFG, seed=seed, name=f"klik8_s{seed}" + ("_smoke" if smoke else ""), **(SMOKE if smoke else {}))
    js = os.path.join(out, cfg["name"] + ".json")
    if os.path.exists(js) and not smoke:
        print("exists, skipping:", js)
        sys.exit(0)
    print(f"[{cfg['name']}] K-mean error plus likelihood on the spread (gradient to the noise scales): train_K {cfg['train_K']}, "
          f"var_weight {cfg['var_weight']} from epoch {cfg['var_start']} over {cfg['var_ramp']} epochs, cudnn.allow_tf32",
          torch.backends.cudnn.allow_tf32, "| GPU", torch.cuda.get_device_name(0), flush=True)
    rec = train_k.run(cfg, out)
    assert rec["loss_curve"][-1]["var_weight"] == cfg["var_weight"]
    print(f"[{cfg['name']}] peak memory {rec['peak_mem_gb']:.1f} GB", flush=True)

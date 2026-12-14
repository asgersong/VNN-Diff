"""K-mean error training of the bottleneck VNN for a series of K (SIMPLE SHAPES, generation 1): kmean<K>_s<seed>.

The config is that of kmean/run_kmean.py (ledger C10, K = 8) with train_K = K and nothing else changed: loss on the
mean of K passes, no term on the spread (var_weight = 0), hybrid loss, prior KL 0.01 with prior std 0.3, AdamW 1e-4,
batch 128 in micro-batches of 16, 100 epochs, 5,500 samples with one pass per sampling step, post hoc scoring with
8 passes. train_k.py is used unchanged, so attention runs without the gradient checkpoint (the attn_prior setting of
ledger C8), as in every K-pass run. With K = 1 the logged variance across passes is not defined (nan) and the loss
is the one-pass loss. TF32 is switched off (ledger H3).

Usage: python run_kseries.py <K> <seed>[_smoke] <out_dir>      (GPU via CUDA_VISIBLE_DEVICES)
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import os
import sys

import torch

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
HERE = layout.workdir("overnight/ktrain/kseries")
RES = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
import train_k  # noqa: E402
import run_kmean  # noqa: E402

if __name__ == "__main__":
    K, arg, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]
    smoke = arg.endswith("_smoke")
    seed = int(arg.removesuffix("_smoke"))
    cfg = dict(run_kmean.CFG, train_K=K, seed=seed, name=f"kmean{K}_s{seed}" + ("_smoke" if smoke else ""), **(run_kmean.SMOKE if smoke else {}))
    assert {k: v for k, v in cfg.items() if k not in ("train_K", "seed", "name") and k not in run_kmean.SMOKE} == \
           {k: v for k, v in run_kmean.CFG.items() if k != "train_K" and k not in run_kmean.SMOKE}
    js = os.path.join(out, cfg["name"] + ".json")
    if os.path.exists(js) and not smoke:
        print("exists, skipping:", js)
        sys.exit(0)
    print(f"[{cfg['name']}] K-mean error only: train_K {cfg['train_K']}, var_weight {cfg['var_weight']}, micro_batch {cfg['micro_batch']}, "
          f"cudnn.allow_tf32", torch.backends.cudnn.allow_tf32, "| GPU", torch.cuda.get_device_name(0), flush=True)
    rec = train_k.run(cfg, out)
    assert all(e["var_weight"] == 0.0 for e in rec["loss_curve"])
    last = rec["loss_curve"][-1]
    assert last["mse"] == last["mse"] and last["loss"] == last["loss"], "nan in the loss"
    print(f"[{cfg['name']}] finished: last epoch mse {last['mse']:.5f} spread {last.get('spread', float('nan')):.2e} trunk_std {last.get('trunk_std', float('nan')):.4f}", flush=True)

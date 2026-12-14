"""K-mean error training of the bottleneck VNN without dropout, for a series of K (SIMPLE SHAPES, generation 1):
knd<K>_s<seed>. Requested by the supervisor on 12 December ("try removing dropout completely and checking the results
for K = 1, 3, 8").

The config is that of kseries/run_kseries.py (ledger C10, kmean<K>_s<seed>) with one change: every dropout layer of
the UNet (rate 0.1 in the authors' config, one per residual block) is replaced by the identity before training. So
there is no dropout mask to share between the K copies and train_k.set_k has nothing to act on. Everything else is
unchanged: loss on the mean of K passes, no term on the spread (var_weight = 0), hybrid loss, prior KL 0.01 with prior
std 0.3, AdamW 1e-4, batch 128 in micro-batches of 16, 100 epochs, 5,500 samples with one pass per sampling step,
post hoc scoring with 8 passes, attention without the gradient checkpoint (the attn_prior setting of ledger C8).
train_k.py is used unchanged (its share_dropout is replaced here at run time). TF32 is switched off (ledger H3).
Sampling and scoring run in eval mode, where dropout is off in every model, so the change acts in training only.

Usage: python run_nodrop.py <K> <seed>[_smoke] <out_dir>      (GPU via CUDA_VISIBLE_DEVICES)
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import os
import sys

import torch
import torch.nn as nn

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
HERE = layout.workdir("overnight/ktrain/nodrop")
RES = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
import train_k  # noqa: E402
import run_kmean  # noqa: E402


def remove_dropout(model):
    """Replace every dropout layer by the identity. The state dict keeps its keys (dropout has no weights)."""
    n = 0
    for mod in list(model.modules()):
        for name, child in list(mod.named_children()):
            if isinstance(child, (nn.Dropout, train_k.SharedDropout)):
                setattr(mod, name, nn.Identity())
                n += 1
    left = [m for m in model.modules() if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.AlphaDropout, train_k.SharedDropout))]
    assert n > 0 and not left, (n, left)
    print(f"dropout removed: {n} dropout layers replaced by the identity, {len(left)} left", flush=True)
    return model


train_k.share_dropout = remove_dropout      # train_k.run calls share_dropout(make_model(cfg))

if __name__ == "__main__":
    K, arg, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]
    smoke = arg.endswith("_smoke")
    seed = int(arg.removesuffix("_smoke"))
    cfg = dict(run_kmean.CFG, train_K=K, seed=seed, dropout=0.0, name=f"knd{K}_s{seed}" + ("_smoke" if smoke else ""),
               **(run_kmean.SMOKE if smoke else {}))
    assert {k: v for k, v in cfg.items() if k not in ("train_K", "seed", "name", "dropout") and k not in run_kmean.SMOKE} == \
           {k: v for k, v in run_kmean.CFG.items() if k != "train_K" and k not in run_kmean.SMOKE}
    js = os.path.join(out, cfg["name"] + ".json")
    if os.path.exists(js) and not smoke:
        print("exists, skipping:", js)
        sys.exit(0)
    print(f"[{cfg['name']}] K-mean error only, no dropout: train_K {cfg['train_K']}, var_weight {cfg['var_weight']}, "
          f"micro_batch {cfg['micro_batch']}, cudnn.allow_tf32", torch.backends.cudnn.allow_tf32, "| GPU", torch.cuda.get_device_name(0), flush=True)
    rec = train_k.run(cfg, out)
    assert all(e["var_weight"] == 0.0 for e in rec["loss_curve"])
    last = rec["loss_curve"][-1]
    assert last["mse"] == last["mse"] and last["loss"] == last["loss"], "nan in the loss"
    print(f"[{cfg['name']}] finished: last epoch mse {last['mse']:.5f} spread {last.get('spread', float('nan')):.2e} trunk_std {last.get('trunk_std', float('nan')):.4f}", flush=True)

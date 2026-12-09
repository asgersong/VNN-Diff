"""Configs for rec_select.py: the mid_spread arm config of experiments/4_recursive_training/shapes/configs.py with the selection rule swapped.
Generation 1 (g0) is read from selection/g0/vnn_mid_s<n> (copies of the stage-1 runs). micro_batch 64 (32 in recmid),
sample_batch 500 and posthoc_batch 250 (200 and 100 in recmid) only change memory use and speed on the A40 (gradient accumulation gives the same update).
Usage: python configs.py <rule>_s<n>[_smoke]   e.g. strat_train_s3, strat_gen_nb_s3_smoke"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import json
import os
import sys

HERE = layout.workdir("overnight/blank_mitigation/selection")
RES = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
R = f"{RES}/shapes_study"
MID = dict(data=f"{R}/data/train.npz", epochs=100, batch_size=128, micro_batch=64, lr=1e-4, ema=0.9995, n_samples=5500,
           sample_batch=500, posthoc_batch=250, steps=250, window=[700, 850], posthoc=[700, 850, 15], K=8, traj_K=0, model="vnn",
           noise="middle", learned_var=True, vlb_weight=1.0, prior_kl=0.01, prior_std=0.3, save_every=0, generations=5)
SMOKE = dict(generations=2, epochs=1, n_samples=300, keep=250, sample_batch=100)
if __name__ == "__main__":
    name = sys.argv[1]
    smoke = name.endswith("_smoke")
    rule, s = name.removesuffix("_smoke").rsplit("_s", 1)
    seed = int(s)
    cfg = dict(MID, name=name, seed=seed, filter=rule, base="spread", g0=f"{HERE}/g0/vnn_mid_s{seed}",
               **(SMOKE if smoke else {}))
    print(json.dumps(cfg))

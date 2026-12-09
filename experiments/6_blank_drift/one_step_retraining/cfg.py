"""Replicates of the one-step retraining test (blank_mitigation/model_side/step_cfg.py, same configs and data):
retrain generation 3 (file index g2) of the VNN spread arm, seed 0, on its kept set mid_spread_s0_g1_kept.npz
(0.9% blank), changing only the training seed. Existing single runs: original VNN (seed 2000) 12.3% blank,
det (seed 2000) 0.3%, VNN without prior KL (seed 2000) 4.2%.
  mid   bottleneck VNN as in the recursion (learned variance, prior KL 0.01 to std 0.3)
  det   deterministic UNet, fixed variance
  nokl  the VNN with prior_kl = 0
1000 samples from the raw weights, no spread scoring (K=0), as the existing runs.
Usage: python cfg.py <mid|det|nokl> <seed> [tiny]  -> json for vnndiff/shapes/train.py"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import json, os, sys
HERE = layout.workdir("overnight/step_reps")
DATA = os.path.abspath(os.path.join(HERE, "..", "blank_mitigation", "model_side", "data", "mid_spread_s0_g1_kept.npz"))
MID = dict(data=DATA, epochs=100, batch_size=128, micro_batch=32, lr=1e-4, ema=0.9995,
           n_samples=1000, sample_batch=250, steps=250, window=[700, 850], posthoc=[700, 850, 15], K=0, traj_K=0,
           model="vnn", noise="middle", learned_var=True, vlb_weight=1.0, prior_kl=0.01, prior_std=0.3, save_every=0)
DET = dict(MID, model="unet", learned_var=False, prior_kl=0.0)
for k in ("traj_K", "noise"):
    DET.pop(k)
V = dict(mid=MID, det=DET, nokl=dict(MID, prior_kl=0.0))
v, seed = sys.argv[1], int(sys.argv[2])
cfg = dict(V[v], seed=seed, name=f"step_{v}_s0g2_r{seed}")
if len(sys.argv) > 3:
    cfg.update(epochs=1, n_samples=50, sample_batch=50, name=cfg["name"] + "_tiny")
print(json.dumps(cfg))

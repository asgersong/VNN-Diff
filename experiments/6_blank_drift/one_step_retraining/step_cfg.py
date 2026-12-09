"""Configs for the one-step model test: retrain generation 2 of mid_spread_s0 (original: trained on
mid_spread_s0_g1_kept, 0.9% blank, giving 12.3% blank samples) with a changed model, same data and seed 2000.
  det     recmid DET config (UNet, fixed variance, no VNN noise)
  fix     recmid MID config with learned_var=False (VNN bottleneck noise kept, variance head removed)
  mid     recmid MID config unchanged (replicate of the original g2 with a different seed, 2001)
  lvw     recmid MID config with vlb_weight=0.001 (Improved DDPM's lambda)
  nokl    recmid MID config with prior_kl=0 (no prior KL on the noise scales)
  det_s1  DET on mid_spread_s1_g1_kept (0.7% blank; the original VNN step gave mid_spread_s1_g2, 10.3% blank), seed 2001
All sample 1000 images (raw weights, as train.py) with K=0 (no spread scoring), traj_K=0.
Usage: python step_cfg.py <variant> [tiny] -> json for vnndiff/shapes/train.py"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import json, os, sys
HERE = layout.workdir("overnight/blank_mitigation/model_side")
RES = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
R = f"{RES}/shapes_study"
MID = dict(data=f"{HERE}/data/mid_spread_s0_g1_kept.npz", epochs=100, batch_size=128, micro_batch=32, lr=1e-4, ema=0.9995,
           n_samples=1000, sample_batch=250, steps=250, window=[700, 850], posthoc=[700, 850, 15], K=0, traj_K=0,
           model="vnn", noise="middle", learned_var=True, vlb_weight=1.0, prior_kl=0.01, prior_std=0.3, save_every=0)
DET = dict(MID, model="unet", learned_var=False, prior_kl=0.0)
for k in ("traj_K", "noise"):
    DET.pop(k)
V = dict(det=DET, fix=dict(MID, learned_var=False), mid=dict(MID, seed=2001), lvw=dict(MID, vlb_weight=0.001), nokl=dict(MID, prior_kl=0.0),
         det_s1=dict(DET, data=f"{HERE}/data/mid_spread_s1_g1_kept.npz", seed=2001))
v = sys.argv[1]
cfg = dict(dict(seed=2000), **V[v], name=f"step_{v}_s0g2" if not v.endswith("_s1") else f"step_{v[:-3]}_s1g2")
if len(sys.argv) > 2:
    cfg.update(epochs=1, n_samples=50, sample_batch=50, name=cfg["name"] + "_tiny")
print(json.dumps(cfg))

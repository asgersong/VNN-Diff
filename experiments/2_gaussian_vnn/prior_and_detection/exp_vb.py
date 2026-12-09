"""Supervisor request 1: do the VB (true-bound) losses change the results?
Gaussian8, all five parameterisations, 3 seeds, same setup as e3_params / e_onepass.

  vb_fixed  : loss=vlb_weighted, ||mu~ - mu||^2 / (2 beta_t), fixed variance beta_t
  lv_vb     : loss=vlb_weighted for the mean + the hybrid KL for the variance head
  lv_vbfull : loss=vlb_full, Improved DDPM's L_vlb alone (mean and variance trained
              together, no stop-gradient)

Baselines (eps-equivalent loss) already exist: fixed variance in results/e3_params
(mu_skipA in results/d_rescue_mu), learned variance in results/e_onepass. The one
missing baseline, learned-variance x0, is added here as lv_eps_x0.
Usage: python exp_vb.py <gpus, e.g. 0,1> [slots]
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/gaussians")
import sys

from launch import launch

SEEDS = [0, 1, 2]
EVALS = [300, 1000, 3000]
PARAMS = ["eps", "x0", "mu", "mu_res", "mu_skipA"]
OUT = "results/e_vb"

configs = []
for s in SEEDS:
    for p in PARAMS:
        base = dict(param=p, seed=s, evals=EVALS, save_model=True)
        configs.append(dict(base, name=f"vb_fixed_{p}_s{s}", loss="vlb_weighted"))
        configs.append(dict(base, name=f"lv_vb_{p}_s{s}", loss="vlb_weighted", learned_var=True, vlb_weight=1.0))
        configs.append(dict(base, name=f"lv_vbfull_{p}_s{s}", loss="vlb_full", learned_var=True))
        # eps-equivalent learned-variance baseline that e_onepass lacks
        if p == "x0":
            configs.append(dict(base, name=f"lv_eps_{p}_s{s}", loss="eps_space", learned_var=True, vlb_weight=1.0))

if __name__ == "__main__":
    gpus = [int(g) for g in sys.argv[1].split(",")]
    launch(configs, OUT, gpus, slots=int(sys.argv[2]) if len(sys.argv) > 2 else 2)

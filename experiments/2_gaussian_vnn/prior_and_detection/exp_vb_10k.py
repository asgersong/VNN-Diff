"""exp_vb trained to 10,000 epochs, to check whether the VB losses only slow convergence or
change where the parameterisations end up. At 3,000 epochs most VB runs were still improving
steeply. The eps-equivalent baselines are rerun here too (the older 10k baselines in e3_long /
d_rescue_mu cover fixed variance only, 2 seeds and no x0), so every arm shares seeds and code.

  eps_fixed : eps-equivalent loss, fixed variance            (baseline)
  lv_eps    : eps-equivalent loss + hybrid KL variance head  (baseline)
  vb_fixed, lv_vb, lv_vbfull : as in exp_vb
Usage: python exp_vb_10k.py <gpus, e.g. 0,1,2,3> [slots]
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/gaussians")
import sys

from launch import launch

SEEDS = [0, 1, 2]
EVALS = [300, 1000, 3000, 6000, 10000]
PARAMS = ["eps", "x0", "mu", "mu_res", "mu_skipA"]
OUT = "results/e_vb_10k"
ARMS = {
    "eps_fixed": dict(loss="eps_space"),
    "lv_eps": dict(loss="eps_space", learned_var=True, vlb_weight=1.0),
    "vb_fixed": dict(loss="vlb_weighted"),
    "lv_vb": dict(loss="vlb_weighted", learned_var=True, vlb_weight=1.0),
    "lv_vbfull": dict(loss="vlb_full", learned_var=True),
}

configs = [dict(param=p, seed=s, evals=EVALS, save_model=True, name=f"{a}_{p}_s{s}", **kw)
           for s in SEEDS for p in PARAMS for a, kw in ARMS.items()]

if __name__ == "__main__":
    gpus = [int(g) for g in sys.argv[1].split(",")]
    launch(configs, OUT, gpus, slots=int(sys.argv[2]) if len(sys.argv) > 2 else 2)

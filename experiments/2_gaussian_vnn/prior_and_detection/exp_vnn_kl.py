"""Supervisor request 2: the VNN (trunk on) under the diffusion KL losses and a
BBB-style KL to a prior on its activation noise. Gaussian8, 3 seeds.

stage1 : prior_kl = 0, every mean/variance loss
  eps_fixed  : eps-equivalent mean loss, fixed variance (the "previous loss", mean only)
  eps_hybrid : eps-equivalent + hybrid KL head (exists for eps as
               results/e_onepass/vnn/vnn_eps_native_trunkon, so only mu is run here)
  vb_fixed   : loss=vlb_weighted, fixed variance
  vb_hybrid  : loss=vlb_weighted + hybrid KL head
  vbfull     : loss=vlb_full, mean and variance trained together
stage2 : prior_kl sweep on the losses in STAGE2_LOSSES (pick them after stage 1)
stage3 : extended sweep on eps_hybrid / eps, the best stage-2 setting: larger prior_kl
         at sigma_p = 1, and sigma_p in {0.3, 3} around the stage-2 optimum
confirm: eps_hybrid / eps on fresh seeds (CONFIRM_SEEDS, never used for selection). The
         pre-selected setting sigma_p = 0.3, beta = 0.01 against beta = 0 and the stage-2
         best (sigma_p = 1, beta = 0.01), plus a finer grid around it
long   : beta = 0, the pre-selected setting and the stage-2 best trained to 10,000 epochs on
         the fresh seeds (results/e_vnn_kl_10k), to check the prior result holds at convergence

Afterwards, score the spread with spread_halluc.py on each saved .pt.
Usage: python exp_vnn_kl.py stage1|stage2|stage3|confirm|long <gpus, e.g. 0,1> [slots]
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/gaussians")
import sys

from launch import launch

SEEDS = [0, 1, 2]
EVALS = [300, 1000, 3000]
PARAMS = ["eps", "mu"]
OUT = "results/e_vnn_kl"

LOSSES = {
    "eps_fixed": dict(loss="eps_space", learned_var=False),
    "eps_hybrid": dict(loss="eps_space", learned_var=True, vlb_weight=1.0),
    "vb_fixed": dict(loss="vlb_weighted", learned_var=False),
    "vb_hybrid": dict(loss="vlb_weighted", learned_var=True, vlb_weight=1.0),
    "vbfull": dict(loss="vlb_full", learned_var=True),
}
STAGE2_LOSSES = ["eps_hybrid", "vbfull"]
PRIOR_KL = [1e-4, 1e-3, 1e-2]
PRIOR_STD, PRIOR_MODE = 1.0, "std"
STAGE3 = [(b, 1.0) for b in (0.03, 0.1)] + [(b, sp) for sp in (0.3, 3.0) for b in (0.01, 0.03)]
CONFIRM_SEEDS = [10, 11, 12, 13, 14]
CONFIRM_BEST = (0.01, 0.3)
LONG_OUT, LONG_EVALS = "results/e_vnn_kl_10k", [300, 1000, 3000, 6000, 10000]
CONFIRM = [(0.01, 1.0)] + [(b, sp) for sp in (0.1, 0.2, 0.3, 0.5) for b in (0.003, 0.01, 0.02)]


def cfg(p, lname, s, **extra):
    tag = f"_kl{extra['prior_kl']:g}" if "prior_kl" in extra else ""
    if extra.get("prior_std", PRIOR_STD) != PRIOR_STD:
        tag += f"_sp{extra['prior_std']:g}"
    return dict(runner="vnn", trunk="on", param=p, seed=s, evals=EVALS, save_model=True,
                name=f"vnn_{lname}_{p}{tag}_s{s}", **LOSSES[lname], **extra)


stage1 = [cfg(p, l, s) for s in SEEDS for p in PARAMS for l in LOSSES
          if not (l == "eps_hybrid" and p == "eps")]
stage2 = [cfg(p, l, s, prior_kl=b, prior_std=PRIOR_STD, prior_mode=PRIOR_MODE)
          for s in SEEDS for p in PARAMS for l in STAGE2_LOSSES for b in PRIOR_KL]
stage3 = [cfg("eps", "eps_hybrid", s, prior_kl=b, prior_std=sp, prior_mode=PRIOR_MODE)
          for s in SEEDS for b, sp in STAGE3]
confirm = [cfg("eps", "eps_hybrid", s) for s in CONFIRM_SEEDS] + \
          [cfg("eps", "eps_hybrid", s, prior_kl=b, prior_std=sp, prior_mode=PRIOR_MODE)
           for s in CONFIRM_SEEDS for b, sp in CONFIRM]
long = [dict(cfg("eps", "eps_hybrid", s), evals=LONG_EVALS) for s in CONFIRM_SEEDS] + \
       [dict(cfg("eps", "eps_hybrid", s, prior_kl=b, prior_std=sp, prior_mode=PRIOR_MODE), evals=LONG_EVALS)
        for s in CONFIRM_SEEDS for b, sp in (CONFIRM_BEST, (0.01, 1.0))]

if __name__ == "__main__":
    configs = {"stage1": stage1, "stage2": stage2, "stage3": stage3, "confirm": confirm, "long": long}[sys.argv[1]]
    gpus = [int(g) for g in sys.argv[2].split(",")]
    launch(configs, LONG_OUT if sys.argv[1] == "long" else OUT, gpus, slots=int(sys.argv[3]) if len(sys.argv) > 3 else 2)

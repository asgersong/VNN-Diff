"""Phase 1 of the paper-datasets plan: the Gaussian experiments Aithal et al. ran that we had not.
  g25 det     the paper's own model (deterministic ε) on Gaussian25, seeds 3-4 (0-2 exist in results/g25)
  g25 fresh   the ε VNN with and without the σ_p = 0.3 prior on unseen seeds 10-14
  1D          Aithal's 1D mixture (modes 1, 2, 3, std 0.05, 50k points): det, VNN, VNN + prior, 5 seeds
All at the paper recipe (batch 10k, 10,000 epochs) with a 3,000-epoch checkpoint. Every model is then
scored by spread_halluc.py (paper windows: t<=8 in 2D, last 15 steps in 1D) into <out>/spread_paper/.
Run with run_phase1.py.
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("experiments/2_gaussian_vnn/prior_and_detection")
import exp_g25_prior as G
import exp_vnn_kl as E

SPREAD_AT = [3000, 10000]
SPREAD = {"gaussian25": (30000, 16), "gaussian1d": (100000, 16)}  # (n, K); the det models use K = 1
VNN = dict(runner="vnn", trunk="on", param="eps", **E.LOSSES["eps_hybrid"], prior_mode=E.PRIOR_MODE)
PRIOR = dict(prior_kl=0.01, prior_std=0.3)
COMMON = dict(batch_size=10000, evals=[1000, 3000, 10000], save_at=[3000], save_model=True)

g25_det = [dict(dataset="gaussian25", n_samples=100000, param="eps", loss="native", seed=s,
                name=f"g25_det_eps_s{s}", **COMMON) for s in (3, 4)]
g25_fresh = [dict(dataset="gaussian25", n_samples=100000, seed=s, name=f"g25_vnn_eps_hybrid{tag}_s{s}",
                  **VNN, **kw, **COMMON) for tag, kw in (("", {}), ("_kl0.01_sp0.3", PRIOR)) for s in range(10, 15)]
g1d = [dict(dataset="gaussian1d", n_samples=1000000, seed=s, name=f"g1d_{arm}_s{s}", **kw,
            **dict(COMMON, evals=[3000, 10000]))  # 1M-sample evals take ~11 min each on the VNN
       for arm, kw in (("det_eps", dict(param="eps", loss="native")), ("vnn_eps_hybrid", VNN),
                       ("vnn_eps_hybrid_kl0.01_sp0.3", dict(VNN, **PRIOR)))
       for s in range(5)]

JOBS = [("results/g25", g25_det), (G.OUT, g25_fresh), ("results/g1d", g1d)]

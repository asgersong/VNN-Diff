"""The prior-KL VNN on Gaussian25 (paper recipe: 100k points, batch 10k, 10,000 epochs), where a
converged model still makes ~0.2% hallucinations, enough to compare detectors. The ε VNN with the
ε-equivalent loss and KL variance head, without a prior, with the setting chosen on Gaussian8
(σ_p = 0.3, β = 0.01), 5 seeds each, and with the wide prior (σ_p = 1, β = 0.01), 3 seeds. A checkpoint is kept at
3,000 epochs so the spread can be scored mid-training as well as at convergence.
Run with run_g25.py, which adds the spread jobs.
"""
import exp_vnn_kl as E

SEEDS = [0, 1, 2, 3, 4]
OUT = "results/e_g25_prior"
SPREAD_AT = [3000, 10000]
SPREAD_N, SPREAD_K = 30000, 16
SETTINGS = [("", {}, SEEDS), ("_kl0.01_sp0.3", dict(prior_kl=0.01, prior_std=0.3), SEEDS),
            ("_kl0.01", dict(prior_kl=0.01, prior_std=1.0), SEEDS[:3])]

configs = [dict(runner="vnn", trunk="on", param="eps", seed=s, dataset="gaussian25", batch_size=10000,
                n_samples=100000, evals=[1000, 3000, 10000], save_at=[3000], save_model=True,
                name=f"g25_vnn_eps_hybrid{tag}_s{s}", **E.LOSSES["eps_hybrid"], prior_mode=E.PRIOR_MODE, **kw)
           for tag, kw, seeds in SETTINGS for s in seeds]

"""E3 — the controlled experiment. Same data (paired by seed), architecture, sampler,
schedule; only the mean parameterization and the loss vary.

  loss=eps_space : identical objective for every parameterization (isolates the
                   parameterization: what the network must OUTPUT)
  loss=native    : each parameterization's own natural MSE (adds the weighting effect)
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/gaussians")
import sys
from launch import launch

SEEDS = [0, 1, 2]
EVALS = [100, 300, 1000, 3000]
configs = []
for seed in SEEDS:
    for param in ["eps", "x0", "mu", "mu_res"]:
        for loss in (["native"] if param == "eps" else ["native", "eps_space"]):
            configs.append(dict(name=f"{param}_{loss}_s{seed}", param=param, loss=loss, seed=seed,
                                evals=EVALS, save_model=True))

if __name__ == "__main__":
    gpus = [int(g) for g in sys.argv[1].split(",")]
    launch(configs, "results/e3_params", gpus, slots=int(sys.argv[2]) if len(sys.argv) > 2 else 2)

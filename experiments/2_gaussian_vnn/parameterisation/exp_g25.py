"""Gaussian25 at the paper's recipe (100k points, batch 10k, 10,000 epochs, 100k-sample evals), 3 seeds,
logged to wandb project vnn_param_study. Ordered so the working VNN (eps + variance, live noise)
finishes first. Also re-runs the gaussian8 working VNN with wandb for the notebook's curves."""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/gaussians")
import sys
from launch import launch

WB = dict(wandb=True, wandb_project="vnn_param_study", save_model=True)
G25 = dict(dataset="gaussian25", batch_size=10000, n_samples=100000, evals=[1000, 3000, 10000], **WB)
G8 = dict(dataset="gaussian8", batch_size=1000, n_samples=10000, evals=[300, 1000, 3000], **WB)

designs = [  # (short name, overrides) — order = priority
    ("vnn_eps_var_live", dict(runner="vnn", trunk="on", param="eps", loss="native")),
    ("vnn_mu_res_var_live", dict(runner="vnn", trunk="on", param="mu_res", loss="eps_space")),
    ("vnn_eps_var_off", dict(runner="vnn", trunk="off", param="eps", loss="native")),
    ("det_eps_var", dict(param="eps", loss="native", learned_var=True)),
    ("det_eps", dict(param="eps", loss="native")),
    ("det_mu_res", dict(param="mu_res", loss="eps_space")),
    ("det_mu", dict(param="mu", loss="eps_space")),
]
configs = []
for name, ov in designs:
    for seed in [0, 1, 2]:
        configs.append(dict(G25, name=f"g25_{name}_s{seed}", wandb_group=f"gaussian25/{name}", seed=seed, **ov))
    if name == "vnn_eps_var_live":
        for seed in [0, 1, 2]:
            configs.append(dict(G8, name=f"g8_{name}_s{seed}", wandb_group=f"gaussian8/{name}", seed=seed, **ov))

if __name__ == "__main__":
    launch(configs, "results/g25", [int(g) for g in sys.argv[1].split(",")], slots=int(sys.argv[2]))

"""Gaussian8 working VNN (eps + variance) to the paper's full 10,000-epoch budget, both trunk variants,
3 seeds, wandb-logged — does the mode shape reach a proper Gaussian?"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/gaussians")
import sys
from launch import launch

base = dict(dataset="gaussian8", batch_size=1000, n_samples=10000, evals=[1000, 3000, 10000],
            wandb=True, wandb_project="vnn_param_study", save_model=True, runner="vnn", param="eps", loss="native")
configs = [dict(base, name=f"g8long_vnn_eps_var_{tr}_s{s}", wandb_group=f"gaussian8/vnn_eps_var_{tr}_10k",
                trunk="on" if tr == "live" else "off", seed=s) for tr in ["live", "off"] for s in [0, 1, 2]]

if __name__ == "__main__":
    launch(configs, "results/g8_long", [int(g) for g in sys.argv[1].split(",")], slots=int(sys.argv[2]))

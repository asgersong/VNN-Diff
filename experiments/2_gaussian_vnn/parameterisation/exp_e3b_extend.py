"""E3b — strengthen E3: (1) two more seeds for every arm (-> 5 seeds), same evals;
(2) a long horizon for eps and the naive skip, to see whether the skip reaches parity.
Plain mu at long horizon is run by the devil's-advocate investigation (results/d_rescue_mu)."""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/gaussians")
import sys
from launch import launch
from exp_e3_params import configs as e3_configs

more_seeds = []
for seed in [3, 4]:
    for c in e3_configs:
        if c["seed"] == 0:
            more_seeds.append(dict(c, name=c["name"].replace("_s0", f"_s{seed}"), seed=seed))
long = [dict(name=f"{p}_{l}_s{s}_long", param=p, loss=l, seed=s, evals=[3000, 10000], save_model=True)
        for (p, l) in [("eps", "native"), ("mu_res", "eps_space")] for s in [0, 1]]

if __name__ == "__main__":
    gpus = [int(g) for g in sys.argv[1].split(",")]
    launch(long, "results/e3_long", gpus, slots=1)      # longest first, one per GPU
    launch(more_seeds, "results/e3_params", gpus, slots=2)

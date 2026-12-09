"""1D trend runs (Aithal et al. Sec. 4.1 / App. C): the deterministic 1D DDPM at the paper recipe
(batch 10k, 10,000 epochs, eps, fixed-large variance) with a varied training-set size n_data or
number of timesteps T. Reuses param_study core.run unchanged. Evaluates 100k samples at 1k/3k/10k
epochs and saves the 3k and final models for score.py.
Usage: python train_trend.py <n_data> <T> <seed> [epochs] [means, e.g. 1,2,4]
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/gaussians")
import os
import sys

import core  # noqa: E402
import ext  # noqa: E402,F401  (cfg['means'])

OUT = os.path.join(layout.workdir("overnight/repro_gauss"), "out", "trend")

if __name__ == "__main__":
    n_data, T, seed = (int(a) for a in sys.argv[1:4])
    epochs = int(sys.argv[4]) if len(sys.argv) > 4 else 10000
    means = [float(m) for m in sys.argv[5].split(",")] if len(sys.argv) > 5 else None
    cfg = dict(dataset="gaussian1d", n_data=n_data, T=T, seed=seed, param="eps", loss="native",
               batch_size=10000, n_samples=100000, evals=sorted({1000, 3000, epochs} & set(range(epochs + 1))),
               save_at=[3000], save_model=True, name=f"g1d_det_n{n_data // 1000}k_T{T}_s{seed}")
    if means:
        cfg["means"] = means
        cfg["name"] = f"g1d_det_m{'-'.join(f'{m:g}' for m in means)}_n{n_data // 1000}k_T{T}_s{seed}"
    core.run(cfg, OUT)

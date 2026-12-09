"""Post-hoc Hal with many independent noise draws (vnndiff/shapes/posthoc.py, seeds 100..100+D-1) on a subset of one
det run: all hallucinated samples plus n_in random in-support samples. Saves the per-draw Hal matrix.
Usage: RUN_DIR=<dir> python many_draws.py <seed> <D> <n_in>
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/shapes")
import os, sys, time
import numpy as np
import torch
HERE = layout.workdir("overnight/repro_shapes")
R = os.path.join(HERE, "..", "..")
import unets, posthoc
from diffusion import GaussianDiffusion

if __name__ == "__main__":
    seed, D, n_in = map(int, sys.argv[1:4])
    run_dir = os.environ.get("RUN_DIR", os.path.join(R, "shapes_study", "runs", "p3"))
    S = np.load(os.path.join(run_dir, f"det_s{seed}_samples.npz"))
    lab = S["lab_hall"].astype(bool)
    rng = np.random.default_rng(0)
    idx = np.sort(np.concatenate([np.where(lab)[0], rng.choice(np.where(~lab)[0], n_in, replace=False)]))
    model = unets.UNet(image_size=64, in_channels=1, out_channels=1).cuda()
    model.load_state_dict(torch.load(os.path.join(run_dir, f"det_s{seed}.pt"), map_location="cuda:0")); model.eval()
    diff = GaussianDiffusion(1000, "cuda:0")
    H, t0 = [], time.time()
    for d in range(D):
        H.append(posthoc.score(model, diff, S["X"][idx], seed=100 + d, batch=50)["hal"])
        print(f"draw {d + 1}/{D} ({time.time() - t0:.0f}s)", flush=True)
        np.savez(os.path.join(HERE, f"many_draws_s{seed}.npz"), idx=idx, lab=lab[idx], H=np.array(H))
    print("done")

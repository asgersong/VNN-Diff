"""Hallucination rate and post-hoc Hal detection against training length, from the saved det_s1 epoch
checkpoints (raw weights). Samples n images with the shapes_study sampler, labels them (labels.py) and scores
them with vnndiff/shapes/posthoc.py (t = 700..840, 15 steps), one draw and the mean of 4 draws.
Usage: RUN_DIR=<dir> python epoch_trend.py <ckpt name, e.g. det_s1_e50> <n>
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/shapes")
import os, sys, time
import numpy as np
import torch
HERE = layout.workdir("overnight/repro_shapes")
R = os.path.join(HERE, "..", "..")
import unets, labels, posthoc
from diffusion import GaussianDiffusion, to_uint8

if __name__ == "__main__":
    name, n = sys.argv[1], int(sys.argv[2])
    dev = "cuda:0"
    run_dir = os.environ.get("RUN_DIR", os.path.join(HERE, "ckpt"))
    model = unets.UNet(image_size=64, in_channels=1, out_channels=1).to(dev)
    model.load_state_dict(torch.load(os.path.join(run_dir, name + ".pt"), map_location=dev)); model.eval()
    diff = GaussianDiffusion(1000, dev)
    g = torch.Generator(device=dev).manual_seed(4242)
    xs, ht = [], []
    t0 = time.time()
    for i in range(0, n, 100):
        xT = torch.randn(min(100, n - i), 1, 64, 64, generator=g, device=dev)
        x, out = diff.sample(model, xT, 250, (700, 850))
        xs.append(to_uint8(x)); ht.append(out["hal"].cpu().numpy())
        print(f"{name}: {i + len(x)}/{n} ({time.time() - t0:.0f}s)", flush=True)
    X = np.concatenate(xs)
    lab = labels.label(X)
    hs = [posthoc.score(model, diff, X, 700, 850, 15, seed=k, device=dev)["hal"] for k in range(4)]
    np.savez_compressed(os.path.join(HERE, f"epoch_{name}_n{n}.npz"), X=X, hal_traj=np.concatenate(ht), hal=hs[0],
                        hal_avg4=np.mean(hs, 0), **{f"lab_{k}": v for k, v in lab.items()})
    print("done", time.time() - t0, "hall", lab["hall"].mean())

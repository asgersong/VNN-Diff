"""Trajectory Hal(x) over many windows of the 250-step sampler, on fresh samples from a det model.
Same ancestral sampler as vnndiff/shapes/diffusion.py (authors' sample_from_reverse_process), with the clamped x0 of
every step accumulated into per-window Welford variances. Windows are in original t (0..999), inclusive.
Also stores x0 every 5th sampler step for the first 64 samples (figure), the final images and their labels.
Usage: RUN_DIR=<dir> python traj_windows.py <seed> <n> [batch]
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/shapes")
import os, sys, time
import numpy as np
import torch
HERE = layout.workdir("overnight/repro_shapes")
R = os.path.join(HERE, "..", "..")
import unets, labels
from diffusion import GaussianDiffusion, u3, to_uint8
from posthoc_variants import Welford

WINDOWS = {"t0-8": (0, 8), "t0-20": (0, 20), "t0-50": (0, 50), "t0-100": (0, 100), "t100-200": (100, 200),
           "t200-300": (200, 300), "t300-400": (300, 400), "t400-500": (400, 500), "t500-600": (500, 600),
           "t600-700": (600, 700), "t700-850": (700, 850), "t850-1000": (850, 1000), "t0-1000": (0, 1000)}


@torch.no_grad()
def run(seed, n, batch=100, dev="cuda:0"):
    run_dir = os.environ.get("RUN_DIR", os.path.join(R, "shapes_study", "runs", "p3"))
    model = unets.UNet(image_size=64, in_channels=1, out_channels=1).to(dev)
    model.load_state_dict(torch.load(os.path.join(run_dir, f"det_s{seed}.pt"), map_location=dev)); model.eval()
    diff = GaussianDiffusion(1000, dev)
    ts, s = diff.respaced(250)
    g = torch.Generator(device=dev).manual_seed(777 + seed)
    res, Xs, traj = {k: [] for k in WINDOWS}, [], []
    t0 = time.time()
    for b0 in range(0, n, batch):
        x = torch.randn(min(batch, n - b0), 1, 64, 64, generator=g, device=dev)
        W = {k: Welford() for k in WINDOWS}
        tr = []
        for i, t in zip(np.arange(250)[::-1], ts[::-1]):
            tt = torch.full((len(x),), int(t), device=dev, dtype=torch.long)
            ii = torch.full((len(x),), int(i), device=dev, dtype=torch.long)
            ab = s["alpha_bar"][ii]
            x0 = ((x - u3((1 - ab).sqrt()) * model(x, tt)) / u3(ab.sqrt())).clamp(-1, 1)
            for k, (lo, hi) in WINDOWS.items():
                if lo <= t <= hi:
                    W[k].add(x0)
            if b0 == 0 and i % 5 == 0:
                tr.append(to_uint8(x0[:64]))
            beta, alpha = s["beta"][ii], s["alpha"][ii]
            mu = u3(ab.sqrt() * beta / ((1 - ab) * alpha.sqrt())) * x0 + u3((alpha - ab) / ((1 - ab) * alpha.sqrt())) * x
            x = mu if i == 0 else mu + u3(s["beta_tilde"][ii].sqrt()) * torch.randn(x.shape, generator=g, device=dev)
        for k, w in W.items():
            res[k].append(w.var().flatten(1).mean(1).cpu().numpy())
        Xs.append(to_uint8(x))
        if b0 == 0:
            traj = np.stack(tr, 1)
        print(f"seed {seed}: {b0 + len(x)}/{n} ({time.time() - t0:.0f}s, peak {torch.cuda.max_memory_allocated(dev) / 1e9:.2f} GB)", flush=True)
    X = np.concatenate(Xs)
    lab = labels.label(X)
    np.savez_compressed(os.path.join(HERE, f"traj_s{seed}_n{n}.npz"), X=X, traj=traj, traj_steps=np.arange(250)[::-1][::5][:traj.shape[1]],
                        **{f"hal_{k}": np.concatenate(v) for k, v in res.items()}, **{f"lab_{k}": v for k, v in lab.items()})
    print("done", time.time() - t0, "hall", lab["hall"].mean())


if __name__ == "__main__":
    run(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 100)

"""Figure: Gaussian25 samples (seed 0 models) under plain sampling, uncertainty-triggered restart and
uncertainty descent, det and VNN. Hallucinations (>= 6 sigma from every mode) in red. Zoom on the centre."""
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import ug_toy as U

dev = "cuda:0"
N, seed, TC = 100000, 100, 100
rows = []
for name, lam, lab in (("g25_det_eps_s0", 0.3, "det"), ("g25_vnn_eps_hybrid_kl0.01_sp0.3_s0", 3.0, "VNN")):
    toy = U.Toy(name, dev)
    base = dict(W=8, K=8, jspread=not toy.vnn)
    xh, nh = U.head(toy, N, seed, TC)
    SNAP = {20: None}
    pre = U.run_arm(toy, xh, nh, TC, seed, dict(base, torch_out=True, snap=SNAP))
    thr = float(torch.quantile(pre[1]["spread"], 0.95))
    xr = U.run_arm(toy, xh, nh, TC, seed, dict(base, signal="spread", q=0.05, t_r=50, R=3), thr=thr, pre=pre)[0]
    xu = U.run_arm(toy, xh, nh, TC, seed, dict(base, guide="udesc", lam=lam, TG=8, clip=3.0, from_snap=(20, SNAP[20])))[0]
    rows.append((lab, toy, [("plain", pre[0].cpu().numpy()), ("restart (spread, q 5%, t_r 50, R 3)", xr),
                            (f"uncertainty descent (lambda {lam:g})", xu)]))
fig, axs = plt.subplots(2, 3, figsize=(12, 8))
for r, (lab, toy, arms) in enumerate(rows):
    for c, (an, x) in enumerate(arms):
        ax = axs[r, c]
        h = U.is_hall(toy, x)
        ax.scatter(x[~h, 0], x[~h, 1], s=0.3, c="#4a6fa5", alpha=0.25, linewidths=0)
        ax.scatter(x[h, 0], x[h, 1], s=6, c="#d62728", linewidths=0)
        ax.set_xlim(-1.6, 1.6); ax.set_ylim(-1.6, 1.6); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{lab}: {an}\n{h.sum()} hallucinations of {len(x)} ({100 * h.mean():.3f}%)", fontsize=9)
fig.tight_layout()
fig.savefig("figs/g25_samples.png", dpi=130)
print("saved")

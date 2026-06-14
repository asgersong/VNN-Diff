#!/usr/bin/env python
"""Gen-by-gen scatter grid: Baseline vs VNN (2D Gaussian), one filter arm.

Rows = method (Baseline, VNN), columns = generation. In-support points are gray,
hallucinations (final point > N_SIGMA*sigma from the nearest of the 25 modes) are
red, so mode-interpolation "bridges" between modes are visible. Reads the saved
gen_dataset_{g}.npy -- no GPU.

  cd .../gaussian_experiments && python plot_scatter_grid.py --filter variance
"""
import os, re, glob, math, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NOISE = 0.05
SCALE = 2.0


def modes_and_sigma(run_dir):
    real = np.load(os.path.join(run_dir, "real_dataset.npy")).reshape(-1, 2).astype(float)
    factor = math.sqrt(NOISE ** 2 + SCALE ** 2 * 2.0)
    grid = SCALE * np.array([(i, j) for i in range(-2, 3) for j in range(-2, 3)], float) / factor
    nearest = np.argmin(((real[:, None] - grid[None]) ** 2).sum(-1), axis=1)
    return grid, float((real - grid[nearest]).std())


def gens_available(run_dir):
    gs = []
    for f in glob.glob(os.path.join(run_dir, "gen_dataset_*.npy")):
        m = re.fullmatch(r"gen_dataset_(\d+)\.npy", os.path.basename(f))
        if m:
            gs.append(int(m.group(1)))
    return sorted(gs)


def find_run(chkpts, ftype):
    for d in sorted(glob.glob(os.path.join(chkpts, "gaussian25*"))):
        name = os.path.basename(d)
        if not os.path.isdir(d):
            continue
        if ftype == "variance" and "filter_variance" in name:
            return d
        if ftype == "random" and "filter_random" in name:
            return d
        if ftype == "nofilter" and "filter" not in name:
            return d
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--filter", choices=["variance", "random", "nofilter"], default="variance")
    ap.add_argument("--baseline-chkpts",
                    default="/home/ashp/VNN-Diff/external/diffusion-model-hallucination/gaussian_experiments/chkpts")
    ap.add_argument("--vnn-chkpts", default="/home/ashp/VNN-Diff/src/vnn_gaussian_experiments/chkpts")
    ap.add_argument("--out", default="")
    ap.add_argument("--n-sigma", type=float, default=6.0)
    ap.add_argument("--max-points", type=int, default=40000)
    ap.add_argument("--lim", type=float, default=1.7)
    args = ap.parse_args()
    out = args.out or f"hallucination_analysis/scatter_grid_{args.filter}.png"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    rng = np.random.default_rng(0)

    sources = [("Baseline", args.baseline_chkpts), ("VNN", args.vnn_chkpts)]
    runs = {s: find_run(c, args.filter) for s, c in sources}
    gens = sorted(set.intersection(*[set(gens_available(r)) for r in runs.values() if r]))
    if not gens:
        print("no common generations found for", args.filter, runs); return

    fig, axes = plt.subplots(2, len(gens), figsize=(2.6 * len(gens), 5.6), squeeze=False)
    for row, (label, _) in enumerate(sources):
        run_dir = runs[label]
        grid, sigma = modes_and_sigma(run_dir)
        for col, g in enumerate(gens):
            ax = axes[row][col]
            x = np.load(os.path.join(run_dir, f"gen_dataset_{g}.npy")).reshape(-1, 2)
            if len(x) > args.max_points:
                x = x[rng.choice(len(x), args.max_points, replace=False)]
            d = np.sqrt(((x[:, None] - grid[None]) ** 2).sum(-1)).min(axis=1)
            hall = d > args.n_sigma * sigma
            ax.scatter(x[~hall, 0], x[~hall, 1], s=1, c="0.6", linewidths=0, rasterized=True)
            ax.scatter(x[hall, 0], x[hall, 1], s=4, c="tab:red", linewidths=0, rasterized=True)
            ax.set_xlim(-args.lim, args.lim); ax.set_ylim(-args.lim, args.lim)
            ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
            if row == 0:
                ax.set_title(f"Gen {g + 1}")
            if col == 0:
                ax.set_ylabel(label, fontsize=12)
            ax.text(0.03, 0.97, f"{100*hall.mean():.2f}%", transform=ax.transAxes,
                    va="top", ha="left", fontsize=8, color="tab:red")

    fig.suptitle(f"2D Grid of Gaussians — {args.filter} filter — generated samples "
                 f"(red = hallucination >{args.n_sigma:g}$\\sigma$)")
    fig.tight_layout()
    fig.savefig(out, dpi=130); plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    main()

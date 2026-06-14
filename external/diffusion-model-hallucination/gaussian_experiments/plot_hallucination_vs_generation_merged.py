#!/usr/bin/env python
"""Merged % hallucinated vs generation plot: Baseline vs VNN (2D Gaussian).

Overlays the hallucination-rate curves of the baseline (upstream) runs and the
VNN runs, for both the random- and variance-filter arms, so the two methods can
be compared on the same axes. Reads only the saved final samples
(gen_dataset_{g}.npy) -- no GPU / no torch.

  cd .../gaussian_experiments && python plot_hallucination_vs_generation_merged.py
"""
import os, re, glob, math, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NOISE = 0.05
SCALE = 2.0

# (source, filter) -> (color, linestyle, marker, fill)
STYLE = {
    ("Baseline", "random filter"):   ("tab:orange", "-",  "s", True),
    ("Baseline", "variance filter"): ("tab:green",  "-",  "o", True),
    ("VNN",      "random filter"):    ("tab:orange", "--", "s", False),
    ("VNN",      "variance filter"):  ("tab:green",  "--", "o", False),
}
PRETTY = {"random filter": "Random Filtering", "variance filter": "Trajectory Variance Filtering"}


def modes_and_sigma(run_dir):
    real = np.load(os.path.join(run_dir, "real_dataset.npy")).reshape(-1, 2).astype(float)
    factor = math.sqrt(NOISE ** 2 + SCALE ** 2 * 2.0)
    grid = SCALE * np.array([(i, j) for i in range(-2, 3) for j in range(-2, 3)], float) / factor
    nearest = np.argmin(((real[:, None] - grid[None]) ** 2).sum(-1), axis=1)
    return grid, float((real - grid[nearest]).std())


def hall_fraction(samples, grid, sigma, n_sigma):
    X = samples.reshape(len(samples), -1).astype(float)
    d = np.sqrt(((X[:, None] - grid[None]) ** 2).sum(-1)).min(axis=1)
    return float((d > n_sigma * sigma).mean())


def gens_available(run_dir):
    gs = []
    for f in glob.glob(os.path.join(run_dir, "gen_dataset_*.npy")):
        m = re.fullmatch(r"gen_dataset_(\d+)\.npy", os.path.basename(f))
        if m:
            gs.append(int(m.group(1)))
    return sorted(gs)


def classify(name):
    if "filter_variance" in name:
        return "variance filter"
    if "filter_random" in name:
        return "random filter"
    return "no filter"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline-chkpts",
                    default="/home/ashp/VNN-Diff/external/diffusion-model-hallucination/gaussian_experiments/chkpts")
    ap.add_argument("--vnn-chkpts",
                    default="/home/ashp/VNN-Diff/src/vnn_gaussian_experiments/chkpts")
    ap.add_argument("--out", default="hallucination_analysis/hallucination_vs_generation_merged.png")
    ap.add_argument("--n-sigma", type=float, default=6.0)
    ap.add_argument("--max-gen", type=int, default=0, help="cap number of generations (0 = use all available)")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    sources = [("Baseline", args.baseline_chkpts), ("VNN", args.vnn_chkpts)]
    plt.figure(figsize=(7.5, 5))
    all_x = set()
    for source, chkpts in sources:
        for run_dir in sorted(glob.glob(os.path.join(chkpts, "gaussian25*filter_*"))):
            if not (os.path.isdir(run_dir) and os.path.exists(os.path.join(run_dir, "real_dataset.npy"))):
                continue
            ftype = classify(os.path.basename(run_dir))
            grid, sigma = modes_and_sigma(run_dir)
            gs = gens_available(run_dir)
            if args.max_gen:
                gs = [g for g in gs if g < args.max_gen]
            xs = [g + 1 for g in gs]
            ys = [100 * hall_fraction(np.load(os.path.join(run_dir, f"gen_dataset_{g}.npy")),
                                      grid, sigma, args.n_sigma) for g in gs]
            all_x.update(xs)
            color, lsty, mk, fill = STYLE[(source, ftype)]
            plt.plot(xs, ys, linestyle=lsty, marker=mk, color=color, linewidth=2, markersize=7,
                     markerfacecolor=(color if fill else "none"),
                     label=f"{source} – {PRETTY[ftype]}")
            print(f"{source:8s} {ftype:16s}", {x: round(y, 3) for x, y in zip(xs, ys)})

    plt.xlabel("Generation of Recursive Training")
    plt.ylabel("% of Hallucinated Samples")
    plt.title(rf"2D Grid of Gaussians: Baseline vs VNN (>{args.n_sigma:g}$\sigma$)")
    plt.xticks(sorted(all_x))
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(args.out, dpi=130); plt.close()
    print("saved", args.out)


if __name__ == "__main__":
    main()

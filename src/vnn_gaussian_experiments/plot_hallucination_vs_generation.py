#!/usr/bin/env python
"""Plot % hallucinated samples vs generation of recursive training (2D Gaussian).

For each run (no-filter / random-filter / variance-filter) and each generation g,
loads the model's unfiltered generated output gen_dataset_{g}.npy and computes the
fraction of samples that are hallucinations: final point > N_SIGMA*sigma from the
nearest of the 25 grid modes (sigma estimated from real_dataset.npy). One line per
run; x = generation (1..5), y = % hallucinated.

No GPU / no trajectories -- uses only the saved final samples, so it does not import
torch or ddpm_torch. Run from inside the tree:
  cd .../gaussian_experiments && python plot_hallucination_vs_generation.py
"""
import os, re, glob, math, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NOISE = 0.05
SCALE = 2.0
STYLE = {                                  # label -> (color, marker-line, legend order)
    "No Filter":       ("tab:red",   "^-", 0),
    "Random Filtering":   ("tab:orange", "s-", 1),
    "Trajectory Variance Filtering": ("tab:green", "o-", 2),
}


def modes_and_sigma(run_dir):
    real = np.load(os.path.join(run_dir, "real_dataset.npy")).reshape(-1, 2).astype(float)
    factor = math.sqrt(NOISE ** 2 + SCALE ** 2 * 2.0)                  # Gaussian25 normaliser ~2.829
    grid = SCALE * np.array([(i, j) for i in range(-2, 3) for j in range(-2, 3)], float) / factor
    nearest = np.argmin(((real[:, None] - grid[None]) ** 2).sum(-1), axis=1)
    sigma = float((real - grid[nearest]).std())
    return grid, sigma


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
        return "Trajectory Variance Filtering"
    if "filter_random" in name:
        return "Random Filtering"
    return "No Filter"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chkpts", default="chkpts")
    ap.add_argument("--out", default="hallucination_analysis/hallucination_vs_generation.png")
    ap.add_argument("--n-sigma", type=float, default=6.0)
    ap.add_argument("--include-nofilter", action="store_true",
                    help="also plot the no-filter run (excluded by default: not a matched control, "
                         "and the paper does not show it)")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    runs = [d for d in sorted(glob.glob(os.path.join(args.chkpts, "gaussian25*")))
            if os.path.isdir(d) and os.path.exists(os.path.join(d, "real_dataset.npy"))]
    if not args.include_nofilter:
        runs = [d for d in runs if classify(os.path.basename(d)) != "No Filter"]
    runs.sort(key=lambda d: STYLE.get(classify(os.path.basename(d)), ("", "", 9))[2])

    plt.figure(figsize=(6.5, 4.5))
    all_x = set()
    for run_dir in runs:
        label = classify(os.path.basename(run_dir))
        grid, sigma = modes_and_sigma(run_dir)
        gs = gens_available(run_dir)
        xs = [g + 1 for g in gs]                                       # generation 1..5
        ys = [100 * hall_fraction(np.load(os.path.join(run_dir, f"gen_dataset_{g}.npy")),
                                  grid, sigma, args.n_sigma) for g in gs]
        all_x.update(xs)
        color, ls, _ = STYLE.get(label, ("tab:blue", "o-", 9))
        plt.plot(xs, ys, ls, color=color, linewidth=2, markersize=7, label=label)
        print(f"{label:16s}", {x: round(y, 3) for x, y in zip(xs, ys)})

    plt.xlabel("Generation of Recursive Training")
    plt.ylabel("% of Hallucinated Samples")
    plt.title(rf"2D Grid of Gaussians (>{args.n_sigma:g}$\sigma$)")
    plt.xticks(sorted(all_x))
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(args.out, dpi=130); plt.close()
    print("saved", args.out)


if __name__ == "__main__":
    main()

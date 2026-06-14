"""Sanity-check a trajectory shard saved by sample_N_images_traj (main.py).

Each shard (<save_dir>/trajectories/gen{g}_rank{r}_batch{b}.npz) holds the
per-step reverse-process trajectory for one batch of sampled images:

    pred_x0  [T, B, C, H, W]   model's x0 estimate at each saved step
    pred_xt  [T, B, C, H, W]   predicted posterior mean (mu_t)
    pred_eps [T, B, C, H, W]   predicted noise
    x_prev   [T, B, C, H, W]   the actual x_{t-1} produced at each step
    noise    [T-1, B, C, H, W] gaussian noise injected (final step adds none)
    t        [T]               actual diffusion timestep for each saved step
    images   [B, H, W, C]      final generated images, uint8

Usage:
    python inspect_trajectory.py <shard.npz_or_trajectories_dir> [--image 0 --png out.png]
"""
import os
import sys
import glob
import argparse
import numpy as np


def resolve_shard(path):
    if os.path.isdir(path):
        shards = sorted(glob.glob(os.path.join(path, "*.npz")))
        if not shards:
            sys.exit(f"No .npz shards found in {path}")
        print(f"{len(shards)} shard(s) found; inspecting first: {os.path.basename(shards[0])}")
        return shards[0]
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="a shard .npz, or a trajectories/ dir (first shard is used)")
    ap.add_argument("--image", type=int, default=0, help="image index within the batch to visualize")
    ap.add_argument("--png", type=str, default=None, help="optional path to write an x0 trajectory montage")
    args = ap.parse_args()

    shard = resolve_shard(args.path)
    d = np.load(shard)

    print(f"\n=== {shard} ===")
    for k in d.files:
        a = d[k]
        print(f"{k:9s} shape={str(a.shape):24s} dtype={a.dtype}")

    t = d["t"]
    print(f"\nsteps saved (T): {len(t)}")
    print(f"t range: first={t[0]} ... last={t[-1]} (descending={bool(np.all(np.diff(t) <= 0))})")

    for k in ["pred_x0", "pred_xt", "pred_eps", "x_prev"]:
        a = d[k]
        print(f"{k:9s} min={a.min():+.3f} max={a.max():+.3f} mean={a.mean():+.3f}")
    if d["noise"].size:
        n = d["noise"]
        print(f"noise     min={n.min():+.3f} max={n.max():+.3f} mean={n.mean():+.3f} std={n.std():.3f} (expect ~N(0,1))")

    imgs = d["images"]
    print(f"\nfinal images: {imgs.shape} dtype={imgs.dtype} value range [{imgs.min()}, {imgs.max()}]")

    # quick consistency check: x_prev at the last saved step should be close to
    # the final image (modulo the [-1,1] -> [0,255] mapping) when last_k covers step 0
    if t[-1] == 0:
        last = np.clip(127.5 * (d["x_prev"][-1] + 1), 0, 255).astype(np.uint8)
        last = last.transpose(0, 2, 3, 1)
        mae = np.abs(last.astype(np.int16) - imgs.astype(np.int16)).mean()
        print(f"mean|x_prev[-1] - images| = {mae:.2f} (small => final step consistent)")

    if args.png is not None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        x0 = d["pred_x0"][:, args.image, 0]  # [T, H, W], channel 0 (shapes are grayscale)
        T = x0.shape[0]
        cols = min(T, 12)
        idxs = np.linspace(0, T - 1, cols).astype(int)
        fig, axes = plt.subplots(1, cols, figsize=(cols * 1.4, 1.8))
        for ax, j in zip(np.atleast_1d(axes), idxs):
            ax.imshow(np.clip((x0[j] + 1) / 2, 0, 1), cmap="gray", vmin=0, vmax=1)
            ax.set_title(f"t={int(t[j])}", fontsize=7)
            ax.axis("off")
        fig.suptitle(f"pred_x0 trajectory, image {args.image}", fontsize=9)
        fig.tight_layout()
        fig.savefig(args.png, dpi=120)
        print(f"\nwrote {args.png}")


if __name__ == "__main__":
    main()

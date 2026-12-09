"""Bottleneck (middle_block output) analysis of the det UNet, after the paper's Sec. 4.4 / Fig. 10.
Images: training images that hold only a square (one square, at some height) and generated two-square-only
hallucinations (runs/p3/det_s{0,1,2}, labels.py px count). Each image is forward-noised to t (fixed noise
seed) and passed through the seed-1 model; the middle_block output (256 x 8 x 8) is the feature.
Outputs: t-SNE figure coloured by square height, and an interpolation test: for a two-square image with squares
at heights y1 < y2, compare its feature with the mean of the features of the single-square training images
nearest in height to y1 and to y2 (midpoint), with the nearer single-square neighbour alone, and with the
single-square image at the mean height (y1+y2)/2. Controls: midpoint of a random pair of single squares, and
the superposition f(a) + f(b) - f(blank).
Usage: python bottleneck.py
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/shapes")
import os, sys, json
import numpy as np
import torch
import cv2
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
HERE = layout.workdir("overnight/repro_shapes")
R = os.path.join(HERE, "..", "..")
import unets, labels
from diffusion import GaussianDiffusion, u3


def square_heights(img):
    col = (img[:, 21:42] > 127).astype(np.uint8)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(col)
    return sorted(cent[i][1] for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 20)


@torch.no_grad()
def feats(model, diff, X, t, dev, seed=0):
    g = torch.Generator(device=dev).manual_seed(seed)
    out = []
    for i in range(0, len(X), 100):
        x = torch.as_tensor(X[i:i + 100], dtype=torch.float32, device=dev)[:, None] / 255.0 * 2 - 1
        tt = torch.full((len(x),), t, device=dev, dtype=torch.long)
        ab = diff.s["alpha_bar"][tt]
        xt = u3(ab.sqrt()) * x + u3((1 - ab).sqrt()) * torch.randn(x.shape, generator=g, device=dev)
        _, h = model.get_inter_features(xt, tt)
        out.append(h.flatten(1).cpu().numpy())
    return np.concatenate(out)


if __name__ == "__main__":
    dev = "cuda:0"
    tr = np.load(os.path.join(R, "shapes_study", "data", "train.npz"))["X"]
    lt = labels.label(tr)
    sq_only = np.where((lt["px"] == [0, 1, 0]).all(1))[0]
    Xs = tr[sq_only]; ys = np.array([square_heights(x) for x in Xs], dtype=object)
    keep = np.array([len(y) == 1 for y in ys]); Xs = Xs[keep]; ys = np.array([y[0] for y in ys[keep]])
    H, Hy, Hseed = [], [], []
    for s in range(3):
        S = np.load(os.path.join(R, "shapes_study", "runs", "p3", f"det_s{s}_samples.npz"))
        idx = np.where((S["lab_px"] == [0, 2, 0]).all(1))[0]
        for i in idx:
            h = square_heights(S["X"][i])
            if len(h) == 2:
                H.append(S["X"][i]); Hy.append(h); Hseed.append(s)
    H = np.stack(H); Hy = np.array(Hy)
    print("single-square train", len(Xs), "two-square generated", len(H))
    model = unets.UNet(image_size=64, in_channels=1, out_channels=1).to(dev)
    model.load_state_dict(torch.load(os.path.join(R, "shapes_study", "runs", "p3", "det_s1.pt"), map_location=dev)); model.eval()
    diff = GaussianDiffusion(1000, dev)
    res = {}
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.4))
    for ax, t in zip(axes, (0, 100, 300, 700)):
        Fs, Fh = feats(model, diff, Xs, t, dev), feats(model, diff, H, t, dev)
        # interpolation test
        near = lambda y: np.argmin(np.abs(ys - y))
        d_mid, d_one, d_avgh, d_nn, d_rand, d_sum = [], [], [], [], [], []
        rng = np.random.default_rng(t)
        fb = feats(model, diff, np.zeros((1, 64, 64), np.uint8), t, dev)[0]
        for f, (y1, y2) in zip(Fh, Hy):
            r1, r2 = rng.choice(len(Fs), 2, replace=False)
            d_rand.append(np.linalg.norm(f - (Fs[r1] + Fs[r2]) / 2))
            d_sum.append(np.linalg.norm(f - (Fs[near(y1)] + Fs[near(y2)] - fb)))
            a, b = Fs[near(y1)], Fs[near(y2)]
            d_mid.append(np.linalg.norm(f - (a + b) / 2))
            d_one.append(min(np.linalg.norm(f - a), np.linalg.norm(f - b)))
            d_avgh.append(np.linalg.norm(f - Fs[near((y1 + y2) / 2)]))
            d_nn.append(np.min(np.linalg.norm(Fs - f, axis=1)))
        # reference: typical distance between single-square neighbours in height
        o = np.argsort(ys); ref = np.median(np.linalg.norm(Fs[o][1:] - Fs[o][:-1], axis=1))
        res[t] = dict(n=len(H), mid=float(np.median(d_mid)), nearest_single_of_pair=float(np.median(d_one)),
                      single_at_mean_height=float(np.median(d_avgh)), nn_any_single=float(np.median(d_nn)),
                      neighbour_singles=float(ref), frac_mid_closer_than_any_single=float(np.mean(np.array(d_mid) < np.array(d_nn))),
                      mid_of_random_pair=float(np.median(d_rand)), superposition_a_plus_b_minus_blank=float(np.median(d_sum)))
        print(t, res[t], flush=True)
        Z = TSNE(2, perplexity=30, random_state=0).fit_transform(PCA(50, random_state=0).fit_transform(np.concatenate([Fs, Fh])))
        sc = ax.scatter(Z[:len(Fs), 0], Z[:len(Fs), 1], c=ys, cmap="viridis", s=6, label="train: one square (colour = height)")
        ax.scatter(Z[len(Fs):, 0], Z[len(Fs):, 1], c="red", marker="x", s=22, label="generated: two squares")
        ax.set_title(f"bottleneck t-SNE, x_t at t={t}", fontsize=9); ax.set_xticks([]); ax.set_yticks([])
        if t == 0:
            ax.legend(fontsize=7, loc="lower left")
    fig.colorbar(sc, ax=axes, label="square centre row (0 = top)", shrink=0.8)
    fig.savefig(os.path.join(HERE, "fig_bottleneck_tsne.png"), dpi=130, bbox_inches="tight"); plt.close(fig)
    json.dump(dict(res=res, two_square_heights=Hy.tolist(), seeds=Hseed), open(os.path.join(HERE, "bottleneck.json"), "w"), indent=1)

"""Check labels.py on the existing gen-0 samples (runs/p3/{det,vnn}_s0_samples.npz) and on the training data.

Prints, per set: label rates, px/cv agreement, contour-count distribution, the share of
mid-grey pixels (60..180, i.e. not clearly black or white), number of small contours (<15 px area),
and the per-column white-pixel mass. Saves out/grid_<set>_hall.png and _ok.png (32 random each).
Usage: python labeller_check.py
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/shapes")
import os

import cv2
import numpy as np

import ablate
import labels

SETS = {"train": os.path.join(ablate.SS, "data", "train.npz"),
        "det_s0": os.path.join(ablate.RUNS, "det_s0_samples.npz"),
        "vnn_s0": os.path.join(ablate.RUNS, "vnn_s0_samples.npz")}
for extra in ("vnn_s0", "vnn_s0+off", "vnn_s0+fixvar", "vnn_s0+off+fixvar", "det_s0"):
    p = os.path.join(ablate.OUT, extra + ".npz")
    if os.path.exists(p):
        SETS["abl:" + extra] = p


def stats(X):
    lab = labels.label(X)
    th = X > 180
    n_cont, small = [], []
    for im in X:
        _, t = cv2.threshold(np.ascontiguousarray(im), 180, 255, cv2.THRESH_BINARY)
        cs, _ = cv2.findContours(t, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        n_cont.append(len(cs))
        small.append(sum(cv2.contourArea(c) < 15 for c in cs))
    n_cont, small = np.array(n_cont), np.array(small)
    grey = ((X > 60) & (X <= 180)).mean((1, 2))
    col = np.stack([th[:, :63, 21 * i:21 * (i + 1)].sum((1, 2)) / 65 for i in range(3)], 1)
    return lab, dict(n=len(X), hall=lab["hall"].mean(), px_only=(lab["hall_px"] & ~lab["hall_cv"]).mean(),
                     cv_only=(lab["hall_cv"] & ~lab["hall_px"]).mean(), both=(lab["hall_px"] & lab["hall_cv"]).mean(),
                     blank=lab["blank"].mean(), unknown=lab["unknown"].mean(), paper=lab["paper_code_hall"].mean(),
                     contours_mean=n_cont.mean(), contours_hist=np.bincount(n_cont, minlength=8)[:8] / len(X),
                     small_contour_imgs=(small > 0).mean(), grey_frac=grey.mean(),
                     col_mass_mean=col.mean(0), col_mass_q=np.quantile(col, [0.05, 0.5, 0.95], 0).round(2),
                     px_counts=np.unique(lab["px"].max(1), return_counts=True))


rng = np.random.default_rng(0)
for k, p in SETS.items():
    X = np.load(p)["X"]
    if k == "train":
        X = X[rng.choice(len(X), 3000, replace=False)]
    lab, s = stats(X)
    print(f"== {k}")
    for a, b in s.items():
        print(f"   {a}: {np.round(b, 4) if not isinstance(b, tuple) else b}")
    if not k.startswith("abl"):
        for tag, mask in (("hall", lab["hall"]), ("ok", ~lab["hall"])):
            idx = np.flatnonzero(mask)
            if len(idx):
                idx = rng.choice(idx, min(32, len(idx)), replace=False)
                ablate.grid(X[idx], lab["hall"][idx], os.path.join(ablate.OUT, f"grid_{k}_{tag}.png"))

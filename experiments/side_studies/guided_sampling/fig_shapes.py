"""Figure: flagged hallucinated SIMPLE SHAPES images before and after resampling.
Usage: python fig_shapes.py <run stem, e.g. out/shapes_fixmid_s0> <arm> [<arm> ...]"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/shapes")
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import labels as L  # noqa: E402

stem, arms = sys.argv[1], sys.argv[2:]
P = np.load(stem + "_plain.npz")
A = np.load(stem + "_arms.npz")
X = P["X"]
lab = L.label(X)
idx0 = A[arms[0] + "__idx"]
pick = [i for i in idx0 if lab["hall"][i]][:10]
fig, axs = plt.subplots(1 + len(arms), len(pick), figsize=(1.3 * len(pick), 1.45 * (1 + len(arms))), squeeze=False)
for c, i in enumerate(pick):
    rows = [("plain", X[i])]
    for a in arms:
        ids = list(A[a + "__idx"])
        rows.append((a, A[a + "__img"][ids.index(i)] if i in ids else X[i]))
    for r, (name, im) in enumerate(rows):
        h = L.label(im[None])["hall"][0]
        ax = axs[r, c]
        ax.imshow(im, cmap="gray", vmin=0, vmax=255)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#d62728" if h else "#2ca02c"); sp.set_linewidth(2)
        if c == 0:
            ax.set_ylabel(name.replace("_q0.1", "\nq0.1"), fontsize=6)
fig.suptitle(f"{os.path.basename(stem)}: flagged hallucinated images (red frame = hallucination by labels.py)", fontsize=8)
fig.tight_layout()
out = f"figs/{os.path.basename(stem)}_examples.png"
fig.savefig(out, dpi=120)
print(out)

"""Aithal et al. Fig. 9 redrawn with our runs and the VNN arms added: (a) 2D Gaussian grid, (b) SIMPLE SHAPES,
(c) MNIST. x is the generation (1 = trained on real data), y is % hallucinated (a, b) or LeNet FID (c).
Colours follow the paper: orange = Random Filtering, green = Trajectory Variance Filtering (Hal(x)).
Solid filled markers = det (the paper's model), dashed hollow markers = VNN. Blue = VNN spread filtering,
light blue = det spread control (same number of passes as the VNN spread). Lines are means over seeds, bands +-1 sd.
Thin grey lines are the paper's own curves (digitised). An arm is drawn up to the last generation at least 3 of its seeds reached (only those seeds are averaged),
so the running arms (Shapes det spread, MNIST generations 4-5) fill in when this is rerun.
Writes figs/paper_fig9_vnn.png and one png per panel.
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = layout.workdir("supervisor_update")
RES = os.path.dirname(HERE)
OUT = os.path.join(HERE, "figs")
os.makedirs(OUT, exist_ok=True)
PAPER = json.load(open(f"{RES}/overnight/compare/paper_digitised.json"))
OR, GR, BL, SKY = "#D55E00", "#029E73", "#0072B2", "#56B4E9"   # Okabe-Ito, the paper's orange and green
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6})
# key -> (label, colour, linestyle, marker, filled)
STYLE = {"det_random": ("Random Filtering (det)", OR, "-", "s", True),
         "det_hal": ("Trajectory Variance Filtering (det)", GR, "-", "o", True),
         "det_hal5": ("Traj. Variance Filtering (det), last 5 steps, (a) only", GR, ":", "v", True),
         "vnn_random": ("Random Filtering (VNN)", OR, "--", "s", False),
         "vnn_hal": ("Trajectory Variance Filtering (VNN)", GR, "--", "o", False),
         "vnn_spread": ("VNN spread filtering", BL, "-", "D", True),
         "det_spread": ("det spread filtering (control)", SKY, "-", "^", True)}


def draw(ax, data, ylab, paper_key, n_gen_paper, title):
    """data: key -> {seed: [value per generation]}"""
    x = np.arange(1, n_gen_paper + 1)
    ax.plot(x, PAPER[paper_key]["random"], color="#9a9a9a", lw=1, ls=":", label="paper, Random Filtering")
    ax.plot(x, PAPER[paper_key]["variance"], color="#9a9a9a", lw=1, ls="-.", label="paper, Traj. Variance Filtering")
    for key, (lab, col, ls, mk, filled) in STYLE.items():
        S = data.get(key)
        if not S:
            continue
        L = sorted((len(v) for v in S.values()), reverse=True)
        G = L[min(2, len(L) - 1)]   # furthest generation reached by at least 3 seeds (all seeds if fewer)
        if G < 2:
            continue
        A = np.array([v[:G] for v in S.values() if len(v) >= G])
        m, sd = A.mean(0), (A.std(0, ddof=1) if len(A) > 1 else np.zeros(G))
        xs = np.arange(1, G + 1)
        ax.fill_between(xs, m - sd, m + sd, color=col, alpha=0.10, lw=0)
        ax.plot(xs, m, ls=ls, color=col, lw=2, marker=mk, ms=6, mfc=col if filled else "white", mec=col, mew=1.5,
                label=f"{lab}, n={len(A)}")
    ax.set(xlabel="Generation", ylabel=ylab, title=title, xticks=x)
    ax.set_ylim(bottom=0)


# (a) Gaussian25: original arms, same window (t <= 8) for Hal and VNN spread; det spread control t < 3; det Hal with a
# 5-step window added because the paper's window removes only about 18% of hallucinations at T = 500 ---------------------
g25 = json.load(open(f"{RES}/overnight/compare/out/g25_recursive.json"))
A = {k: {s: [g25[src]["hall %"][g][s] for g in range(5)] for s in range(3)}
     for k, src in [("det_random", "det_random"), ("det_hal", "det_hal"), ("vnn_random", "vnn_random"),
                    ("vnn_hal", "vnn_hal"), ("vnn_spread", "vnn_spread"), ("det_spread", "det_jspread3"),
                    ("det_hal5", "det_halw5")]}

# (b) SIMPLE SHAPES ---------------------------------------------------------------------------------------------------
B = {}
names = {"det_random": "det_random", "det_hal": "det_hal", "mid_random": "vnn_random", "mid_hal": "vnn_hal",
         "mid_spread": "vnn_spread", "det_spread": "det_spread"}
for f in (glob.glob(f"{HERE}/data/shapes_scylla/*/*_g?.json") +
          glob.glob(f"{RES}/shapes_study/runs/recursive_mid/*_g?.json")):  # local copies last, so they win
    m = re.match(r"(det_hal|det_random|det_spread|mid_spread|mid_hal|mid_random)_s(\d)_g(\d)\.json$", os.path.basename(f))
    if m:
        d = json.load(open(f))
        B.setdefault(names[m.group(1)], {}).setdefault(int(m.group(2)), {})[int(m.group(3))] = 100 * d["labels"]["hall"]

# (c) MNIST -----------------------------------------------------------------------------------------------------------
C = {}
names_m = {"det_random": "det_random", "det_hal": "det_hal", "vnn_mid_random": "vnn_random", "vnn_mid_hal": "vnn_hal",
           "vnn_mid_spread": "vnn_spread", "det_spread": "det_spread"}
for f in (glob.glob(f"{RES}/mnist_study/runs/recursive*/*_g?.json") +
          glob.glob(f"{HERE}/data/mnist_dtl/recursive*/*_g?.json")):  # A40 copies (generations 4-5) last, so they win
    m = re.match(r"(det_random|det_hal|det_spread|vnn_mid_random|vnn_mid_hal|vnn_mid_spread)_s(\d)_g(\d)\.json$",
                 os.path.basename(f))
    if m:
        d = json.load(open(f))
        if "metrics" in d:
            C.setdefault(names_m[m.group(1)], {}).setdefault(int(m.group(2)), {})[int(m.group(3))] = d["metrics"]["fid"]


def as_lists(D):
    """seed -> {gen: v} to seed -> [v_g0, v_g1, ...] up to the first missing generation"""
    out = {}
    for k, S in D.items():
        out[k] = {}
        for s, g in S.items():
            v = []
            while len(v) in g:
                v.append(g[len(v)])
            out[k][s] = v
    return out


B, C = as_lists(B), as_lists(C)
panels = [(A, "% Hallucinated Samples", "fig9a", 6, "(a) 2D Gaussian grid"),
          (B, "% Hallucinated Samples", "fig9b", 5, "(b) SIMPLE SHAPES"),
          (C, "FID (LeNet)", "fig9c", 5, "(c) MNIST")]
fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
for ax, p in zip(axs, panels):
    draw(ax, *p)
h, lab = axs[0].get_legend_handles_labels()
fig.legend(h, [re.sub(r", n=\d+", "", t) for t in lab], loc="lower center", ncol=4, frameon=False, fontsize=8.5)
fig.tight_layout(rect=(0, 0.13, 1, 1))
fig.savefig(f"{OUT}/paper_fig9_vnn.png", dpi=160)
fig.savefig(f"{OUT}/paper_fig9_vnn.pdf")
for p, tag in zip(panels, "abc"):
    f1, a1 = plt.subplots(figsize=(6, 4.4))
    draw(a1, *p)
    a1.legend(fontsize=7, frameon=False, loc="upper left")
    f1.tight_layout()
    f1.savefig(f"{OUT}/paper_fig9{tag}_vnn.png", dpi=160)
    f1.savefig(f"{OUT}/paper_fig9{tag}_vnn.pdf")
# Variant of panel (b) with the cost-matched Hal(x) filter: det filtered with Hal(x) averaged over 8 noise draws, which
# costs as many network evaluations as the spread filters (ledger D2 and E8). Written as a separate file.
B8 = {}
for f in glob.glob(f"{RES}/overnight/compare/shapes_recursive/det_hal8_s?_g?.json"):
    m = re.match(r"det_hal8_s(\d)_g(\d)\.json$", os.path.basename(f))
    B8.setdefault("det_hal8", {}).setdefault(int(m.group(1)), {})[int(m.group(2))] = 100 * json.load(open(f))["labels"]["hall"]
if B8:
    STYLE["det_hal8"] = ("Traj. Variance Filtering (det), mean of 8 draws", GR, ":", "P", True)
    Bv = {**B, **as_lists(B8)}
    f1, a1 = plt.subplots(figsize=(6, 4.4))
    draw(a1, Bv, "% Hallucinated Samples", "fig9b", 5, "(b) SIMPLE SHAPES")
    a1.legend(fontsize=7, frameon=False, loc="upper left")
    f1.tight_layout()
    f1.savefig(f"{OUT}/paper_fig9b_vnn_hal8.png", dpi=160)
    f1.savefig(f"{OUT}/paper_fig9b_vnn_hal8.pdf")
    print("b with hal8", {k: sorted(len(v) for v in S.values()) for k, S in Bv.items()})
for (D, *_), tag in zip(panels, "abc"):
    print(tag, {k: sorted(len(v) for v in S.values()) for k, S in D.items()})

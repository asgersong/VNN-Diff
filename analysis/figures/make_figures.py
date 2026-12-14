"""Figures for the supervisor update of 7 December 2026. Reads finished results only, writes figs/*.png.
  1 g25_recursive.png      Gaussian25 recursion, hallucination % per generation, matched det control included
  2 shapes_recursive.png   SIMPLE SHAPES recursion, per seed and mean, bottleneck VNN against det
  3 shapes_detect_g0.png   SIMPLE SHAPES generation 0, hallucination rate and detection AUROC per score and seed
  4 mnist_recursive.png    MNIST recursion, LeNet FID of the generated set per generation (g0-g2 so far)
  5 shapes_maps.png        per-pixel spread maps, VNN spread against the det spread control
Shapes arms that ran on the 2080 Ti server are read from data/shapes_scylla (rsync copies of the json files only).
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
BLUE, ORANGE, AQUA, YELLOW, GREY, LGREY = "#257de0", "#f47230", "#00b894", "#f2a600", "#6b6b6b", "#b0b0b0"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "lines.linewidth": 2})


def band(ax, x, Y, col, lab, ls="-", marker="o", dy=0):
    """mean line with the per-seed values as faint dots; Y is a list (per generation) of per-seed lists"""
    m = np.array([np.mean(v) for v in Y])
    for xi, v in zip(x, Y):
        ax.scatter([xi] * len(v), v, s=12, color=col, alpha=0.35, lw=0, zorder=2)
    ax.plot(x, m, ls=ls, marker=marker, ms=5, color=col, label=lab, zorder=3)
    ax.annotate(lab, (x[-1], m[-1]), xytext=(6, dy), textcoords="offset points", va="center", fontsize=7.5,
                color="#333333")


def paper(ax, key, x):
    ax.plot(x, PAPER[key]["random"], ":", color="k", lw=1.2, label="paper, random")
    ax.plot(x, PAPER[key]["variance"], "--", color="k", lw=1.2, label="paper, Hal(x)")


# 1 Gaussian25 -----------------------------------------------------------------------------------------------------
G = json.load(open(f"{RES}/overnight/compare/out/g25_recursive.json"))
fig, ax = plt.subplots(figsize=(7.2, 4))
x = np.arange(1, 6)
for arm, col, ls, lab, dy in [("det_random", GREY, "-", "det random", 0),
                              ("det_hal", BLUE, "--", "det Hal(x), paper window", 0),
                              ("det_halw5", BLUE, "-", "det Hal(x), last 5 steps", 9),
                              ("det_jspread3", AQUA, "-", "det spread (control)", 0),
                              ("vnn_spread5", ORANGE, "-", "VNN spread", -9)]:
    band(ax, x, G[arm]["hall %"], col, lab, ls, dy=dy)
paper(ax, "fig9a", np.arange(1, 7))
ax.set(xlabel="generation (1 = trained on real data)", ylabel="% hallucinated samples", xlim=(0.8, 6.9),
       title="Gaussian25 recursive training (3 seeds, dots are seeds)")
ax.legend(fontsize=7, loc="upper left", frameon=False)
fig.tight_layout()
fig.savefig(f"{OUT}/g25_recursive.png", dpi=160)
fig.savefig(f"{OUT}/g25_recursive.pdf")

# 2 SIMPLE SHAPES recursion ----------------------------------------------------------------------------------------
runs = {}
for f in (glob.glob(f"{HERE}/data/shapes_scylla/*/*_g?.json") +
          glob.glob(f"{RES}/shapes_study/runs/recursive_mid/*_g?.json")):  # local files last, so they win
    m = re.match(r"(det_hal|det_random|mid_spread|mid_hal|mid_random)_s(\d)_g(\d)\.json$", os.path.basename(f))
    if not m:
        continue
    d = json.load(open(f))
    if "kept" in d or int(m.group(3)) == 4:
        runs.setdefault(m.group(1), {}).setdefault(int(m.group(2)), {})[int(m.group(3))] = 100 * d["labels"]["hall"]
shapes_arms = [("det_random", GREY, "-", "det random", 0), ("mid_random", LGREY, "--", "VNN random", 0),
               ("det_hal", BLUE, "-", "det Hal(x)", -5), ("mid_hal", YELLOW, "-", "VNN Hal(x)", 5),
               ("mid_spread", ORANGE, "-", "VNN spread", 0)]
fig, axs = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw=dict(width_ratios=[1.25, 1]))
ax = axs[0]
summary = {}
for arm, col, ls, lab, dy in shapes_arms:
    S = {s: g for s, g in runs.get(arm, {}).items() if len(g) == 5}
    Y = [[S[s][g] for s in sorted(S)] for g in range(5)]
    summary[arm] = {s: S[s][4] for s in sorted(S)}
    band(ax, x, Y, col, f"{lab} (n={len(S)})", ls, dy=dy)
paper(ax, "fig9b", x)
ax.set(xlabel="generation (1 = trained on real data)", ylabel="% hallucinated samples", xlim=(0.8, 6.6),
       title="SIMPLE SHAPES recursive training (mean, dots are seeds)")
ax.legend(fontsize=7, loc="upper left", frameon=False)
ax = axs[1]  # generation 5 per seed, paired by seed
for k, (arm, col, ls, lab, _) in enumerate(shapes_arms):
    v = summary[arm]
    ax.scatter([k] * len(v), list(v.values()), color=col, s=40, zorder=3, edgecolor="white", lw=1)
    for s, y in v.items():
        ax.annotate(f"s{s}", (k, y), xytext=(6, 3 * (int(s) % 2) - 1.5), textcoords="offset points", fontsize=6.5, va="center",
                    color="#555555")
    ax.hlines(np.mean(list(v.values())), k - 0.25, k + 0.25, color="#333333", lw=1.5)
ax.set_xticks(range(len(shapes_arms)), [a[3] for a in shapes_arms], rotation=20)
ax.set(ylabel="% hallucinated at generation 5", title="Generation 5 per seed (bar = mean)")
fig.tight_layout()
fig.savefig(f"{OUT}/shapes_recursive.png", dpi=160)
fig.savefig(f"{OUT}/shapes_recursive.pdf")
json.dump(summary, open(f"{OUT}/shapes_recursive_g5.json", "w"), indent=1)

# 3 SIMPLE SHAPES generation 0 detection ---------------------------------------------------------------------------
S5 = f"{RES}/overnight/seeds5/runs"
det = [f"{RES}/shapes_study/runs/p3/det_s{s}.json" for s in (0, 1, 2)] + [f"{S5}/det_s{s}.json" for s in (3, 4)]
jdet = [f"{RES}/shapes_study/runs/jspread_g0/det_s{s}.json" for s in range(5)]
vnn = [f"{RES}/shapes_study/runs/mid/vnn_mid_s{s}.json" for s in (0, 1, 2)] + [f"{S5}/vnn_mid_s{s}.json" for s in (3, 4)]
ap = [f"{S5}/vnn_mid_ap_s0.json"]
J = lambda fs: [json.load(open(f)) for f in fs if os.path.exists(f)]  # noqa: E731
D, JD, V, AP = J(det), J(jdet), J(vnn), J(ap)
# Hal(x) from fresh noise draws on the same models and samples (overnight/hal8): one draw and the mean of 8 draws,
# the rows of the compute-matched tables in ledger C2. The spread scores are the stored ones.
H8 = lambda fam, key: [json.load(open(f"{RES}/overnight/hal8/out/{fam}_s{s}_hal8.json"))["mean_of_draws"][key]["auroc"]  # noqa: E731
                       for s in range(5)]
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw=dict(width_ratios=[1, 2.3]))
ax = axs[0]
for k, (lab, rs, col) in enumerate([("det", D, BLUE), ("VNN", V, ORANGE), ("VNN, attention\nprior fixed", AP, YELLOW)]):
    v = [100 * r["labels"]["hall"] for r in rs]
    ax.scatter([k] * len(v), v, color=col, s=40, edgecolor="white", lw=1, zorder=3)
    ax.hlines(np.mean(v), k - 0.25, k + 0.25, color="#333333", lw=1.5)
ax.axhline(5, color="k", ls="--", lw=1)
ax.annotate("paper, about 5%", (2.4, 5), xytext=(0, 3), textcoords="offset points", ha="right", fontsize=7)
ax.set_xticks(range(3), ["det", "VNN", "VNN, attention\nprior fixed"])
ax.set(ylabel="% hallucinated (generation 1)", title="Hallucination rate per seed", xlim=(-0.5, 2.5))
ax = axs[1]
# label, AUROC per seed, colour, filled marker (hollow = one noise draw, 15 network evaluations per image;
# filled = 120 evaluations per image)
cols = [("det Hal(x)\n1 draw", H8("det", "1"), BLUE, False),
        ("det Hal(x)\nmean of 8", H8("det", "8"), BLUE, True),
        ("det spread\n(control)", [r["scores"]["spread"]["auroc"] for r in JD], AQUA, True),
        ("VNN Hal(x)\n1 draw", H8("vnn_mid", "1"), YELLOW, False),
        ("VNN Hal(x)\nmean of 8", H8("vnn_mid", "8"), YELLOW, True),
        ("VNN spread", [r["scores"]["spread"]["auroc"] for r in V], ORANGE, True)]
for k, (lab, v, col, filled) in enumerate(cols):
    ax.scatter([k] * len(v), v, facecolor=col if filled else "white", s=40, edgecolor="white" if filled else col,
               lw=1 if filled else 1.6, zorder=3)
    ax.hlines(np.mean(v), k - 0.25, k + 0.25, color="#333333", lw=1.5)
    ax.annotate(f"{np.mean(v):.3f}", (k + 0.27, np.mean(v)), fontsize=7, va="center")
ax.axvline(2.5, color="#b0b0b0", lw=0.8)
ax.set_xticks(range(len(cols)), [c[0] for c in cols], fontsize=8)
ax.set(ylabel="AUROC, hallucinated against in-support", xlim=(-0.5, 5.7),
       title="Detection at generation 1 (5 seeds, bar = mean)")
ax.set_ylim(0.893, 1.001)
ax.text(0.01, 0.02, "hollow: 15 network evaluations per image, filled: 120", transform=ax.transAxes, ha="left",
        va="bottom", fontsize=7, color="#555555")
fig.tight_layout()
fig.savefig(f"{OUT}/shapes_detect_g0.png", dpi=160)
fig.savefig(f"{OUT}/shapes_detect_g0.pdf")

# 4 MNIST recursion ------------------------------------------------------------------------------------------------
M = f"{RES}/mnist_study/runs"
marms = [("det_random", GREY, "-", "det random"), ("vnn_mid_random", LGREY, "--", "VNN random"),
         ("det_hal", BLUE, "-", "det Hal(x)"), ("vnn_mid_hal", YELLOW, "-", "VNN Hal(x)"),
         ("vnn_mid_spread", ORANGE, "-", "VNN spread")]
fig, ax = plt.subplots(figsize=(7.2, 4))
for arm, col, ls, lab in marms:
    Y = []
    for g in range(3):
        v = []
        for s in (0, 1):
            fs = glob.glob(f"{M}/recursive_mid/{arm}_s{s}_g{g}.json") + glob.glob(f"{M}/recursive/{arm}_s{s}_g{g}.json")
            if fs:
                v.append(json.load(open(fs[0]))["metrics"]["fid"])
        Y.append(v)
    band(ax, x[:3], Y, col, lab, ls)
paper(ax, "fig9c", x)
ax.set(xlabel="generation (1 = trained on real data)", ylabel="LeNet FID of generated set (lower is better)",
       xticks=x, xlim=(0.8, 5.2), title="MNIST recursive training (2 seeds, generations 4-5 running)")
ax.legend(fontsize=7, loc="upper left", frameon=False)
fig.tight_layout()
fig.savefig(f"{OUT}/mnist_recursive.png", dpi=160)
fig.savefig(f"{OUT}/mnist_recursive.pdf")

# 5 spread maps ----------------------------------------------------------------------------------------------------
rng = np.random.default_rng(3)
fig, axs = plt.subplots(4, 6, figsize=(9, 6.4))
for r0, (lab, f) in enumerate([("VNN spread", f"{RES}/shapes_study/runs/mid/vnn_mid_s2_samples.npz"),
                               ("det spread (control)", f"{RES}/shapes_study/runs/jspread_g0/det_s0_samples.npz")]):
    Z = np.load(f)
    n = len(Z["spread_map"])
    h = Z["lab_hall"][:n].astype(bool)
    ok = ~h & ~Z["lab_blank"][:n].astype(bool) & ~Z["lab_unknown"][:n].astype(bool)
    idx = list(rng.choice(np.where(h)[0], 3, replace=False)) + list(rng.choice(np.where(ok)[0], 3, replace=False))
    vmax = np.quantile(Z["spread_map"][idx], 0.995)
    for c, i in enumerate(idx):
        axs[2 * r0, c].imshow(Z["X"][i], cmap="gray", vmin=0, vmax=255)
        axs[2 * r0 + 1, c].imshow(Z["spread_map"][i, 0], cmap="magma", vmin=0, vmax=vmax)
        axs[2 * r0, c].set_title(("hallucinated" if c < 3 else "in support"), fontsize=8)
    axs[2 * r0, 0].set_ylabel("sample", fontsize=8)
    axs[2 * r0 + 1, 0].set_ylabel(f"{lab}\nmap", fontsize=8)
for a in axs.ravel():
    a.set_xticks([]), a.set_yticks([]), a.grid(False)
fig.suptitle("Per-pixel x0 spread on SIMPLE SHAPES (rows 1-2 bottleneck VNN, rows 3-4 det control)", fontsize=9)
fig.tight_layout()
fig.savefig(f"{OUT}/shapes_maps.png", dpi=160)
fig.savefig(f"{OUT}/shapes_maps.pdf")
print("written", sorted(os.listdir(OUT)))

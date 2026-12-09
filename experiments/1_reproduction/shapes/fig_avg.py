"""Histograms of single-draw vs 4-draw-mean post-hoc Hal (variants_s*.npz), and within-shape-count AUROCs."""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import os, sys, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = layout.workdir("overnight/repro_shapes"); R = os.path.join(HERE, "..", "..")
from vnndiff import metrics as pm
fig, axes = plt.subplots(2, 3, figsize=(13, 6.4)); out = {}
for s in range(3):
    V = np.load(os.path.join(HERE, f"variants_s{s}.npz")); S = np.load(os.path.join(R, "shapes_study", "runs", "p3", f"det_s{s}_samples.npz"))
    lab = S["lab_hall"].astype(bool); n = S["lab_px"].sum(1)
    for r, (name, h) in enumerate((("one draw (raw_m0)", V["raw_m0"]), ("mean of 4 draws", V["raw_avg4"]))):
        ax = axes[r, s]; thr = pm.at_keep(h, lab)[0]; rep = pm.report(h.astype(float), lab)
        b = np.linspace(np.quantile(h, 0.001), np.quantile(h, 0.999), 80)
        ax.hist(h[~lab], b, density=True, alpha=0.6, label=f"in-support (n={(~lab).sum()})")
        ax.hist(h[lab], b, density=True, alpha=0.6, label=f"hallucinated (n={lab.sum()})")
        ax.axvline(thr, color="k", ls="--", lw=1, label="keep95 threshold")
        ax.set_title(f"det_s{s}, {name}: AUROC {rep['auroc']:.3f}, keep95 removes {rep['keep95']['removed']:.0f}%", fontsize=8)
        ax.legend(fontsize=6); ax.set_xlabel("post-hoc Hal(x)")
        out[f"s{s} {name}"] = {f"n_shapes={k}": round(pm.auroc(h[n == k], lab[n == k]), 3) for k in (2, 3)}
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_hal_hist_avg4.png"), dpi=130)
for k, v in out.items(): print(k, v)
json.dump(out, open(os.path.join(HERE, "within_count_auroc.json"), "w"), indent=1)

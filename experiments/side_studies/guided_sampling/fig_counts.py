"""Figure: shape-count distributions (0..4+ shapes) for plain and Hal/spread filtering at q = 10%, VNN mid s2
(two sampling seeds) and det s0-s2, against the training set."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import ug_shapes as G

_, tl = G.train_stats()
ct = np.bincount(np.clip(tl["px"].sum(1), 0, 4), minlength=5) / len(tl["hall"])
panels = [("VNN mid s2 (seeds 0, 1)", ["out/shapes_vnnmid_s2.json", "out/shapes_vnnmid_s2b.json"],
           ["plain", "filter_hal_q0.1", "filter_spread_q0.1"]),
          ("det e100 (s0, s1, s2)", ["out/shapes_det_s0.json", "out/shapes_det_s1.json", "out/shapes_det_s2.json"],
           ["plain", "filter_hal_q0.1"])]
cols = {"plain": "#7f7f7f", "filter_hal_q0.1": "#d95f02", "filter_spread_q0.1": "#1b9e77"}
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
for ax, (title, files, arms) in zip(axs, panels):
    runs = [json.load(open(f)) for f in files]
    w = 0.8 / (len(arms) + 1)
    ax.bar(np.arange(5) - 0.4 + w / 2, ct, w, color="#333333", label="training")
    for j, a in enumerate(arms):
        h = np.mean([r["arms"][a]["count_hist"] for r in runs], 0)
        tv = np.mean([r["arms"][a]["count_tv"] for r in runs])
        hl = np.mean([r["arms"][a]["hall"] for r in runs])
        ax.bar(np.arange(5) - 0.4 + w * (j + 1.5), h, w, color=cols[a], label=f"{a} (hall {hl:.2f}%, TV {tv:.3f})")
    ax.set_xticks(range(5)); ax.set_xticklabels(["0", "1", "2", "3", "4+"]); ax.set_xlabel("number of shapes")
    ax.set_ylabel("fraction of images"); ax.set_title(title, fontsize=9); ax.legend(fontsize=6.5)
fig.tight_layout()
fig.savefig("figs/shapes_counts.png", dpi=130)
print("saved")

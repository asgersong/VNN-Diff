import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6"})
o = json.load(open("offline_filters.json"))
rows = [r for k, v in o.items() if k.startswith("mid_spread") for r in v]
rules = [("gen", "generated set", "#9c9c9c"), ("base", "spread, lowest 5000", "#f47230"), ("noblank", "drop blanks, then spread", "#257de0"), ("fgmatch", "foreground-matched spread", "#00b894")]
fig, axs = plt.subplots(1, 3, figsize=(11, 3.3))
for ax, key, sc, lab in [(axs[0], "mean", 1, "mean shapes per image"), (axs[1], "blank", 100, "blank images (%)"), (axs[2], "hall", 100, "hallucinations (%)")]:
    for j, (rk, nm, c) in enumerate(rules):
        v = np.array([r[rk][key] for r in rows]) * sc
        ax.bar(j, v.mean(), color=c, yerr=v.std(ddof=1) / np.sqrt(len(v)), capsize=3, label=nm)
    ax.set_xticks([]); ax.set_ylabel(lab); ax.grid(axis="x", visible=False)
axs[2].legend(fontsize=7, loc="lower right")
fig.suptitle("Offline: selection rules applied to the 25 existing mid_spread generated sets (mean +- s.e.)", fontsize=9)
fig.tight_layout(); fig.savefig("fig7_offline_filters.png", dpi=130)

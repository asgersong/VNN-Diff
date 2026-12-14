"""Figure: bottleneck VNN on SIMPLE SHAPES trained on the mean of K passes, with the authors' dropout of 0.1 and without
dropout (ledger C10, bullet "Without dropout"). One dot per run, short bar = mean over the runs.
Panels: (a) spread AUROC (8 passes), (b) Hal AUROC averaged over 8 noise draws (same cost, overnight/ktrain/hal8k),
(c) Hal AUROC with one noise draw per step, (d) hallucination rate. The three AUROC panels share one y axis.
Data: overnight/ktrain/nodrop/nodrop_table.json (no dropout, knd<K>_s<seed>) and overnight/ktrain/kseries/kseries_table.json
(with dropout: vnn_midap and kmean1 for K = 1, kmean3, kmean8), the same sources as nodrop_table.py.
Writes figs/nodrop_dropout.{pdf,png,json}."""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = layout.workdir("report_handover")
ND = os.path.join(HERE, "..", "overnight", "ktrain", "nodrop", "nodrop_table.json")
KS = os.path.join(HERE, "..", "overnight", "ktrain", "kseries", "kseries_table.json")
H8 = os.path.join(HERE, "..", "overnight", "ktrain", "hal8k", "out", "{}_hal8.json")
OUT = os.path.join(HERE, "figs")
os.makedirs(OUT, exist_ok=True)

nd, ref = json.load(open(ND)), json.load(open(KS))
FAMS = {1: ("vnn_midap", "kmean1"), 3: ("kmean3",), 8: ("kmean8",)}
groups = {}
for K, fams in FAMS.items():
    groups[(K, "dropout")] = [r for r in ref if r["family"] in fams and r.get("spread_auroc")]
    groups[(K, "none")] = [r for r in nd if r["K"] == K]
for g in groups.values():
    for r in g:
        r["hal8_auroc"] = json.load(open(H8.format(r["run"])))["mean_of_draws"]["8"]["auroc"]

plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e7e7e7", "grid.linewidth": 0.6, "axes.linewidth": 0.6, "pdf.fonttype": 42,
                     "xtick.color": "#666666", "ytick.color": "#666666", "axes.edgecolor": "#c2c2c2",
                     "axes.labelcolor": "#666666"})
STY = {"dropout": dict(c="#257de0", m="o", lab="with dropout 0.1", dx=-0.17),
       "none": dict(c="#f47230", m="^", lab="without dropout", dx=0.17)}
PAN = [("spread_auroc", "(a) Spread, 8 passes", (0.79, 1.0)),
       ("hal8_auroc", r"(b) $\mathrm{Hal}$, 8 draws", (0.79, 1.0)),
       ("hal_auroc", r"(c) $\mathrm{Hal}$, 1 draw", (0.79, 1.0)), ("hall", "(d) Hallucinations, %", None)]
fig, axes = plt.subplots(1, 4, figsize=(5.5, 2.1))
rng = np.random.default_rng(0)
num = {}
for ax, (key, title, ylim) in zip(axes, PAN):
    for i, K in enumerate(FAMS):
        for d, st in STY.items():
            v = np.array([r[key] for r in groups[(K, d)]])
            x = i + st["dx"] + rng.uniform(-0.06, 0.06, len(v))
            ax.scatter(x, v, s=14, marker=st["m"], color=st["c"], edgecolor="white", linewidth=0.6, zorder=3,
                       label=st["lab"] if (key == "spread_auroc" and i == 0) else None)
            ax.plot([i + st["dx"] - 0.11, i + st["dx"] + 0.11], [v.mean()] * 2, color="#191919", lw=1.2, zorder=4)
            num.setdefault(key, {})[f"K={K} {d}"] = dict(n=len(v), mean=float(v.mean()),
                                                         sd=float(v.std(ddof=1)) if len(v) > 1 else None,
                                                         runs={r["run"]: float(r[key]) for r in groups[(K, d)]})
    ax.set_xticks(range(len(FAMS)), [str(K) for K in FAMS])
    ax.set_xlabel("$K$ in training", labelpad=1)
    ax.set_xlim(-0.55, len(FAMS) - 0.45)
    ax.grid(axis="x", visible=False)
    if ylim:
        ax.set_ylim(*ylim)
        if key != "spread_auroc":
            ax.tick_params(labelleft=False)
    ax.set_title(title, loc="left", fontsize=7.2, pad=3, color="#191919")
axes[0].set_ylabel("AUROC")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=6.8, frameon=False,
           handletextpad=0.2, columnspacing=1.5, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(w_pad=0.6, rect=(0, 0, 1, 0.9))
for ext in ("pdf", "png"):
    fig.savefig(f"{OUT}/nodrop_dropout.{ext}", dpi=300)
json.dump(num, open(f"{OUT}/nodrop_dropout.json", "w"), indent=1)
for k, v in num.items():
    print(k, {g: (x["n"], round(x["mean"], 4)) for g, x in v.items()})

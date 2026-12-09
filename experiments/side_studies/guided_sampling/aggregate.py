"""Aggregate toy results over seeds: mean +- sd per arm and metric, markdown tables and a trade-off figure.
Usage: python aggregate.py <tag> <prefix det> <prefix vnn> <out stem>
e.g. python aggregate.py main g25_det_eps_s g25_vnn_eps_hybrid_kl0.01_sp0.3_s g25
"""
import glob
import json
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

tag, pdet, pvnn, stem = sys.argv[1:5]
KEYS = ["hall", "modes", "kld", "width", "prec", "rec", "occ_cv", "nfe"]
SHOW = ["plain", "filter_spread_q0.02", "filter_hal_q0.02", "filter_spread_q0.05", "filter_hal_q0.05",
        "restart_spread_q0.02_tr50_R3", "restart_hal_q0.02_tr50_R3", "restart_spread_q0.05_tr50_R3",
        "restart_hal_q0.05_tr50_R3", "restart_random_q0.05_tr50_R1", "damp_spread_TU8", "churn1_spread_TU8",
        "medoid_TU8", "udesc_l0.03_TG8", "udesc_l0.1_TG8", "udesc_l0.3_TG8", "udesc_l1_TG8",
        "udesc_l3_TG8", "udesc_l10_TG8", "udesc_l30_TG8", "lss_a0.0025_TG50"]


def load(prefix):
    runs = []
    for f in sorted(glob.glob(f"out/{tag}_{prefix}*.json")):
        r = json.load(open(f))
        if "lss_a0.01_TG50" not in r["arms"]:  # finished runs only
            continue
        fx = f.replace(f"out/{tag}_", "out/extra_")
        try:
            for k, v in json.load(open(fx))["arms"].items():
                r["arms"].setdefault(k, v)
        except FileNotFoundError:
            pass
        runs.append(r)
    return runs


def table(runs, label):
    arms = set().union(*[r["arms"].keys() for r in runs])
    agg = {}
    for a in arms:
        if not all(a in r["arms"] for r in runs):
            continue
        vals = {k: np.array([r["arms"][a][k] for r in runs]) for k in KEYS}
        for k in ("kld", "rec", "hall"):
            vals["d_" + k] = vals[k] - np.array([r["arms"]["plain"][k] for r in runs])
        agg[a] = {k: (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0) for k, v in vals.items()}
    lines = [f"\n### {label} ({len(runs)} seeds)\n",
             "| arm | hall % | modes | hist KL | KL minus plain (paired) | width/sigma | precision | recall | recall minus plain | NFE/sample |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for a in SHOW:
        if a not in agg:
            continue
        m = agg[a]
        lines.append(f"| {a} | {m['hall'][0]:.3f} ± {m['hall'][1]:.3f} | {m['modes'][0]:.1f} | {m['kld'][0]:.3f} | "
                     f"{m['d_kld'][0]:+.3f} ± {m['d_kld'][1]:.3f} | {m['width'][0]:.3f} | {m['prec'][0]:.4f} | {m['rec'][0]:.4f} | "
                     f"{m['d_rec'][0]:+.4f} ± {m['d_rec'][1]:.4f} | {m['nfe'][0]:.0f} |")
    au = [r["arms"]["plain"]["auroc"] for r in runs]
    lines.append("\nAUROC on the plain run: " + ", ".join(
        f"{k} {np.mean([x[k] for x in au]):.3f} ± {np.std([x[k] for x in au], ddof=1):.3f}" for k in au[0]))
    return agg, "\n".join(lines)


out = []
aggs = {}
for prefix, label in ((pdet, "det"), (pvnn, "VNN")):
    runs = load(prefix)
    if not runs:
        continue
    aggs[label], txt = table(runs, f"{stem} {label}")
    out.append(txt)
open(f"out/{stem}_table.md", "w").write("\n".join(out))
print("\n".join(out))

# trade-off figure: hallucination rate vs histogram KL and vs recall, for each family
fam = {"filter": ("filter_", "o"), "restart": ("restart_", "s"), "udesc": ("udesc_", "^"), "lss": ("lss_", "v"),
       "damp/churn/medoid": (("damp", "churn", "medoid"), "x")}
cols = {"det": "#d95f02", "VNN": "#1b9e77"}
fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
for label, agg in aggs.items():
    for fname, (pre, mk) in fam.items():
        pts = [(a, m) for a, m in agg.items() if a.startswith(pre) and "random" not in a]
        if not pts:
            continue
        h = [m["hall"][0] for _, m in pts]
        axs[0].scatter(h, [m["kld"][0] for _, m in pts], marker=mk, c=cols[label], s=22, alpha=0.75,
                       label=f"{label} {fname}")
        axs[1].scatter(h, [m["rec"][0] for _, m in pts], marker=mk, c=cols[label], s=22, alpha=0.75)
    p = agg["plain"]
    for ax, k in ((axs[0], "kld"), (axs[1], "rec")):
        ax.scatter([p["hall"][0]], [p[k][0]], marker="*", s=180, c=cols[label], edgecolors="k", zorder=5)
for ax, yl in ((axs[0], "histogram KL(true || gen)"), (axs[1], "recall (k-NN, k=5)")):
    ax.set_xscale("symlog", linthresh=0.01)
    ax.set_xlabel("hallucination rate (%), symlog")
    ax.set_ylabel(yl)
    ax.grid(alpha=0.3)
axs[0].legend(fontsize=6.5, ncol=2)
fig.suptitle(f"{stem}: hallucinations against distribution fit (mean over seeds, star = plain sampling)", fontsize=10)
fig.tight_layout()
fig.savefig(f"figs/{stem}_tradeoff.png", dpi=130)
json.dump(aggs, open(f"out/{stem}_agg.json", "w"), indent=1)

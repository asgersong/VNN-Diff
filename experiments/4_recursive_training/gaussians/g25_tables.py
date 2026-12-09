"""Tables and Fig. 9a-style figure for the Gaussian25 recursive arms.
Reads param_study/results/recursive/<arm>_s<seed>.json (5 original arms) and compare/recursive/det_*_s*.json
(the new strong det-score arms, possibly unfinished). Writes out/g25_recursive_table.md, out/g25_recursive.json,
figs/g25_recursive.png. Also the g0 rescoring table (rescore/det_s*_g0.npz.json) -> out/g25_g0_rescore_table.md.
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = layout.workdir("overnight/compare")
ORIG = os.path.join(HERE, "..", "..", "param_study", "results", "recursive")
NEW = os.path.join(HERE, "recursive")
ARMS = [("det_random", ORIG, "det random"), ("det_hal", ORIG, "det Hal t<=8 (paper)"),
        ("det_halw5", NEW, "det Hal last 5"), ("det_jspread3", NEW, "det jitter spread t<3"),
        ("vnn_random", ORIG, "VNN random"), ("vnn_hal", ORIG, "VNN Hal t<=8"), ("vnn_spread", ORIG, "VNN spread t<=8"), ("vnn_spread5", NEW, "VNN spread t<5")]
os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
os.makedirs(os.path.join(HERE, "figs"), exist_ok=True)


def load(arm, d):
    out = {}
    for s in range(3):
        p = os.path.join(d, f"{arm}_s{s}.json")
        if os.path.exists(p):
            out[s] = json.load(open(p))["generations"]
    return out


def ms(v):
    v = np.asarray(v, float)
    return f"{v.mean():.3f} ± {v.std(ddof=1):.3f}" if len(v) > 1 else (f"{v[0]:.3f}" if len(v) else "")


rows, summ = [], {}
qty = [("hall %", lambda g: 100 * g["metrics"]["hall"]), ("kept hall %", lambda g: 100 * g["kept"]["metrics"]["hall"]),
       ("removed %", lambda g: 100 * g["kept"]["removed"]), ("hist KL", lambda g: g["metrics"]["kld"]),
       ("modes", lambda g: g["metrics"]["modes_covered"]),
       ("occ min/max", lambda g: g["metrics"]["occ_min"] / g["metrics"]["occ_max"]),
       ("mean dist", lambda g: g["metrics"]["mean_dist"])]
lines = ["# Gaussian25 recursive training, per generation (mean ± sd over the seeds available, n in brackets)", ""]
for arm, d, lab in ARMS:
    R = load(arm, d)
    if not R:
        continue
    summ[arm] = {}
    G = max(len(v) for v in R.values())
    lines += [f"## {lab} (`{arm}`, seeds {sorted(R)})", "", "| quantity | " + " | ".join(f"g{g}" for g in range(G)) + " |",
              "|---|" + "---|" * G]
    for name, f in qty:
        cells = []
        for g in range(G):
            v = [f(R[s][g]) for s in R if len(R[s]) > g]
            cells.append(ms(v) + ("" if len(v) == len(R) else f" (n={len(v)})"))
            summ[arm].setdefault(name, []).append(v)
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines.append("")
open(os.path.join(HERE, "out", "g25_recursive_table.md"), "w").write("\n".join(lines))
json.dump(summ, open(os.path.join(HERE, "out", "g25_recursive.json"), "w"), indent=1)

pap = os.path.join(HERE, "paper_digitised.json")
pap = json.load(open(pap)).get("fig9a") if os.path.exists(pap) else None
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
cols = dict(det_random="#888888", det_hal="#1f77b4", det_halw5="#17becf", det_jspread3="#2ca02c",
            vnn_random="#d62728", vnn_hal="#ff7f0e", vnn_spread="#9467bd", vnn_spread5="#e377c2")
for arm, d, lab in ARMS:
    if arm not in summ:
        continue
    for k, key in enumerate(["hall %", "hist KL"]):
        v = summ[arm][key]
        m = [np.mean(x) for x in v]
        e = [np.std(x, ddof=1) if len(x) > 1 else 0 for x in v]
        ax[k].errorbar(np.arange(1, len(m) + 1), m, yerr=e, label=lab, color=cols[arm], marker="o", capsize=3,
                       ls="--" if arm.startswith("vnn") else "-")
if pap:
    for k, ls in (("random", ":"), ("variance", "-.")):
        ax[0].plot(np.arange(1, len(pap[k]) + 1), pap[k], color="k", ls=ls, label=f"paper Fig. 9a {k}")
ax[0].set(xlabel="generation (1 = trained on real data)", ylabel="% hallucinated (generated set)",
          title="Gaussian25, T = 500, 3 seeds")
ax[1].set(xlabel="generation", ylabel="histogram KL to true mixture", title="Generation quality")
ax[0].legend(fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "figs", "g25_recursive.png"), dpi=130)

# g0 rescoring table
L = ["| score | AUROC | removed at keep95 | Youden removed/kept | hallucinations left in the kept 100k (of n) |", "|---|---|---|---|---|"]
recs = [json.load(open(os.path.join(HERE, "rescore", f"det_s{s}_g0.npz.json"))) for s in range(3)]
for k in recs[0]["scores"]:
    a = [r["scores"][k]["auroc"] for r in recs]
    kr = [r["scores"][k]["keep95"]["removed"] for r in recs]
    yr = [r["scores"][k]["youden"]["removed"] for r in recs]
    yk = [r["scores"][k]["youden"]["kept"] for r in recs]
    left = []
    for s in range(3):
        S = np.load(os.path.join(HERE, "rescore", f"det_s{s}_g0.npz"))
        idx = np.argsort(S[k], kind="stable")[:100000]
        left.append(f"{int(S['hall'][idx].sum())}/{int(S['hall'].sum())}")
    L.append(f"| {k} | {ms(a)} | {np.mean(kr):.1f} ± {np.std(kr, ddof=1):.1f} | {np.mean(yr):.1f}/{np.mean(yk):.1f} | "
             + ", ".join(left) + " |")
open(os.path.join(HERE, "out", "g25_g0_rescore_table.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))

# VNN g0 rescoring (g25_score_vnn.py)
L = ["| VNN score | AUROC | removed at keep95 | Youden removed/kept | hallucinations left in the kept 100k (of n) |", "|---|---|---|---|---|"]
recs = [json.load(open(os.path.join(HERE, "rescore", f"vnn_s{s}_g0.npz.json"))) for s in range(3)]
for k in recs[0]["scores"]:
    a = [r["scores"][k]["auroc"] for r in recs]
    kr = [r["scores"][k]["keep95"]["removed"] for r in recs]
    yr = [r["scores"][k]["youden"]["removed"] for r in recs]
    yk = [r["scores"][k]["youden"]["kept"] for r in recs]
    L.append(f"| {k} | {ms(a)} | {np.mean(kr):.1f} ± {np.std(kr, ddof=1):.1f} | {np.mean(yr):.1f}/{np.mean(yk):.1f} | "
             + ", ".join(f"{r['scores'][k]['left_in_kept']}/{r['n_hall']}" for r in recs) + " |")
open(os.path.join(HERE, "out", "g25_g0_rescore_vnn_table.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))

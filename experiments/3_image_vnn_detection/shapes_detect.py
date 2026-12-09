"""SIMPLE SHAPES detection table, raw and stratified by shape count.
Stratified AUROC as layer_unc/stratified.py: within the 2- and 3-shape strata (contour count, lab_cv[:, :3]),
weighted by hallucinations. Sources (all read only):
  det one draw          shapes_study/runs/p3/det_s{0,1,2}_samples.npz (hal)
  det mean of D draws   overnight/repro_shapes/many_draws_s{0,1}.npz (all hallucinations + 1200 random in-support)
  VNN bottleneck        shapes_study/runs/mid/vnn_mid_s*_samples.npz (hal one draw, spread K=8 one draw)
  VNN all layers        shapes_study/runs/p3/vnn_s0_samples.npz (broken backbone, for reference)
Writes out/shapes_detect.json and out/shapes_detect_table.md.
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import json
import os
import sys

import numpy as np

HERE = layout.workdir("overnight/compare")
R = os.path.abspath(os.path.join(HERE, "..", ".."))
from vnndiff import metrics as pm  # noqa: E402


def strat(score, h, n):
    a, w = [], []
    for k in (2, 3):
        m = n == k
        if h[m].sum() >= 3 and (~h[m]).sum() >= 3:
            a.append(pm.auroc(score[m], h[m]))
            w.append(h[m].sum())
    return float(np.average(a, weights=w)) if a else float("nan")


def row(model, score_name, sc, h, n, note=""):
    r = pm.report(sc.astype(np.float64), h)
    return dict(model=model, score=score_name, n=int(len(h)), n_hall=int(h.sum()), hall_pct=100 * float(h.mean()),
                auroc=r["auroc"], strat=strat(sc, h, n), keep95=r["keep95"]["removed"],
                youden=(r["youden"]["removed"], r["youden"]["kept"]), note=note)


rows = []
for s in range(3):
    S = np.load(os.path.join(R, "shapes_study", "runs", "p3", f"det_s{s}_samples.npz"))
    h, n = S["lab_hall"].astype(bool), S["lab_cv"][:, :3].sum(1)
    rows.append(row(f"det_s{s}", "Hal, 1 draw (15 NFE)", S["hal"], h, n))
    p = os.path.join(R, "overnight", "repro_shapes", f"many_draws_s{s}.npz")
    if os.path.exists(p):
        M = np.load(p)
        idx = M["idx"]
        for D in (4, 8, 16):
            rows.append(row(f"det_s{s}", f"Hal, mean of {D} draws ({15 * D} NFE)", M["H"][:D].mean(0), h[idx], n[idx],
                            "subset: all hallucinations + 1200 in-support"))
for s in range(3):
    p = os.path.join(R, "shapes_study", "runs", "mid", f"vnn_mid_s{s}_samples.npz")
    if not os.path.exists(p):
        continue
    S = np.load(p)
    h, n = S["lab_hall"].astype(bool), S["lab_cv"][:, :3].sum(1)
    rows.append(row(f"vnn_mid_s{s}", "Hal, 1 draw (15 NFE)", S["hal"], h, n))
    rows.append(row(f"vnn_mid_s{s}", "VNN spread, K=8, 1 draw (135 NFE)", S["spread"], h, n))
S = np.load(os.path.join(R, "shapes_study", "runs", "p3", "vnn_s0_samples.npz"))
h, n = S["lab_hall"].astype(bool), S["lab_cv"][:, :3].sum(1)
rows.append(row("vnn_s0 (all layers, broken)", "Hal, 1 draw", S["hal"], h, n))
rows.append(row("vnn_s0 (all layers, broken)", "VNN spread, K=8", S["spread"], h, n))

json.dump(rows, open(os.path.join(HERE, "out", "shapes_detect.json"), "w"), indent=1)
L = ["| model | score | hall % (n) | AUROC | AUROC within 2/3-shape strata | removed at keep95 | Youden removed/kept |",
     "|---|---|---|---|---|---|---|"]
for r in rows:
    L.append(f"| {r['model']} | {r['score']} | {r['hall_pct']:.2f} ({r['n_hall']}/{r['n']}) | {r['auroc']:.3f} | "
             f"{r['strat']:.3f} | {r['keep95']:.1f} | {r['youden'][0]:.1f}/{r['youden'][1]:.1f} |")
open(os.path.join(HERE, "out", "shapes_detect_table.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))

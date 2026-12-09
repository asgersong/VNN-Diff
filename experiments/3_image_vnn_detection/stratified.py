"""Shape-count control for Shapes AUROCs. A hallucinated image holds more shapes than a typical in-support image, so any
score that tracks the amount of foreground separates the classes. Here the AUROC is computed within strata of the
contour shape count (2 and 3 shapes, the only counts with both classes) and averaged with weights = number of
hallucinated images in the stratum.

Usage: python stratified.py ph <tag> | tr <tag> [t_lo t_hi]
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import os
import sys

import numpy as np

HERE = layout.workdir("overnight/layer_unc")
from vnndiff import metrics as pm  # noqa: E402

FEATS = ("an_s", "an_r", "emp")


def strat(score, h, n):
    a, w = [], []
    for k in (2, 3):
        m = n == k
        if h[m].sum() >= 3 and (~h[m]).sum() >= 3:
            a.append(pm.auroc(score[m], h[m]))
            w.append(h[m].sum())
    return float(np.average(a, weights=w)) if a else float("nan"), int(sum(w))


def main():
    mode, tag = sys.argv[1:3]
    d = np.load(os.path.join(HERE, "out", f"{mode}_{tag}.npz"))
    h = d["lab_hall"]
    n = d["lab_cv"][:, :3].sum(1)
    if mode == "sattr":
        M = d["maps"].astype(np.float32).reshape(len(d["groups"]), len(h), -1).mean(2)
        print(f"sattr {tag}: hall {h.sum()}/{len(h)}; strata hold {strat(np.zeros(len(h)), h, n)[1]}")
        for g, v in zip(d["groups"], M):
            print(f"  {g:40s} raw {pm.auroc(v, h):6.3f} strat {strat(v, h, n)[0]:6.3f}")
        return
    names = list(d["names"])
    L = len(names)
    if mode == "ph":
        sc = d["sc"]
        refs = {"Hal (post hoc)": d["hal"], "x0 spread": d["x0sp_map"].reshape(len(h), -1).astype(np.float32).mean(1)}
    else:
        lo, hi = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 100)
        s = d["sc"].astype(np.float32)
        sel = (d["ts"] >= lo) & (d["ts"] < hi)
        sc = s[:, sel, :3 * L].reshape(len(h), sel.sum(), L, 3).mean(1)
        refs = {"Hal (trajectory 700-850)": d["hal_traj"], f"x0 spread t {lo}-{hi - 1}": s[:, sel, 3 * L].mean(1)}
    print(f"{mode} {tag}: hall {h.sum()}/{len(h)}; strata 2/3 shapes hold {strat(np.zeros(len(h)), h, n)[1]} hallucinations")
    print(f"  {'score':40s} {'raw':>6s} {'strat':>6s}")
    for k, v in refs.items():
        print(f"  {k:40s} {pm.auroc(v, h):6.3f} {strat(v, h, n)[0]:6.3f}")
    rows = []
    for l in range(L):
        for f in range(3):
            rows.append((names[l], FEATS[f], pm.auroc(sc[:, l, f], h), strat(sc[:, l, f], h, n)[0]))
    rows.sort(key=lambda r: -abs(r[2] - 0.5))
    for r in rows[:8]:
        print(f"  {r[1] + '|' + r[0]:40s} {r[2]:6.3f} {r[3]:6.3f}")
    rows.sort(key=lambda r: -abs(r[3] - 0.5) if np.isfinite(r[3]) else 0)
    print("  best after stratification:")
    for r in rows[:5]:
        print(f"  {r[1] + '|' + r[0]:40s} {r[2]:6.3f} {r[3]:6.3f}")


if __name__ == "__main__":
    main()

"""Held-out-threshold detection on Gaussian25 (T = 1000, 10k epochs).
The threshold is the 95th percentile of the in-support score pooled over calibration seeds, applied unchanged
to held-out seeds (no labels used on them). Reports removed/kept on the held-out seeds and their AUROC.
  VNN (sigma_p 0.3 prior): layer_unc/out/g25_e10000_s{0,1,2} calibrate, s{10..14} test. Scores x0 spread t<8
    (mean of x0_sp bins 0..5, as layer_unc) and Hal t<8.
  det: repro_gauss/out/g25_det_s{0,1,2}_e10000 calibrate, s{3,4} test. Scores Hal last 5 and last 8.
Writes out/heldout.json and prints a table.
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import json, os, sys
import numpy as np
HERE = layout.workdir("overnight/compare")
O = os.path.join(HERE, "..")
from vnndiff import metrics as pm

def go(files_cal, files_test, getters):
    res = {}
    cal = [np.load(f) for f in files_cal]; test = [np.load(f) for f in files_test]
    for name, g in getters.items():
        thr = np.quantile(np.concatenate([g(d)[~d["hall"].astype(bool)] for d in cal]), 0.95)
        rk, au = [], []
        for d in test:
            h = d["hall"].astype(bool); s = g(d)
            rk.append(pm.removed_kept(s, h, thr)); au.append(pm.auroc(s, h))
        rk = np.array(rk)
        res[name] = dict(thr=float(thr), removed=rk[:, 0].tolist(), kept=rk[:, 1].tolist(), auroc=au,
                         n_hall=[int(d["hall"].sum()) for d in test])
        print(f"{name:28s} AUROC {np.mean(au):.3f} ± {np.std(au, ddof=1):.3f} removed {rk[:,0].mean():.1f} ± {rk[:,0].std(ddof=1):.1f}"
              f" kept {rk[:,1].mean():.1f} ± {rk[:,1].std(ddof=1):.1f}  n_hall {res[name]['n_hall']}")
    return res

L = os.path.join(O, "layer_unc", "out"); G = os.path.join(O, "repro_gauss", "out")
out = {"vnn_g25": go([f"{L}/g25_e10000_s{s}.npz" for s in (0, 1, 2)], [f"{L}/g25_e10000_s{s}.npz" for s in range(10, 15)],
                     {"VNN x0 spread t<8": lambda d: d["x0_sp"][:, :6].mean(1), "VNN Hal t<8": lambda d: d["hal_t<8"]}),
       "det_g25": go([f"{G}/g25_det_s{s}_e10000.npz" for s in (0, 1, 2)], [f"{G}/g25_det_s{s}_e10000.npz" for s in (3, 4)],
                     {"det Hal last 5": lambda d: d["hal_5"], "det Hal last 8": lambda d: d["hal_8"]})}
json.dump(out, open(os.path.join(HERE, "out", "heldout.json"), "w"), indent=1)

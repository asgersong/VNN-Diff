"""Tables and figures from posthoc_variants.py and traj_windows.py outputs."""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import os, sys, json, glob
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = layout.workdir("overnight/repro_shapes")
R = os.path.join(HERE, "..", "..")
from vnndiff import metrics as pm


def row(h, lab):
    r = pm.report(np.asarray(h, float), lab)
    return dict(auroc=round(r["auroc"], 3), keep95=round(r["keep95"]["removed"], 1),
                youden=(round(r["youden"]["removed"], 1), round(r["youden"]["kept"], 1)))


if __name__ == "__main__":
    out = {}
    for s in range(3):
        f = os.path.join(HERE, f"variants_s{s}.npz")
        if not os.path.exists(f):
            continue
        V = np.load(f); S = np.load(os.path.join(R, "shapes_study", "runs", "p3", f"det_s{s}_samples.npz"))
        lab = S["lab_hall"].astype(bool)
        out[f"s{s}"] = {"stored_hal (train.py)": row(S["hal"], lab)}
        for k in V.files:
            out[f"s{s}"][k] = row(V[k], lab)
        # avg of stored + 4 new draws (5 draws)
        out[f"s{s}"]["avg5 (stored+4)"] = row((V["raw_avg4"] * 4 + S["hal"]) / 5, lab)
        out[f"s{s}"]["avg2"] = row((V["raw_m0"] + V["raw_m1"]) / 2, lab)
        out[f"s{s}"]["corr_between_draws"] = float(np.mean([np.corrcoef(V[f"raw_m{a}"], V[f"raw_m{b}"])[0, 1] for a in range(4) for b in range(a + 1, 4)]))
        out[f"s{s}"]["mean_hal_raw_vs_ema"] = (float(V["raw_m0"].mean()), float(V["ema"].mean()))
    for s, d in out.items():
        print(s)
        for k, v in d.items():
            print(f"   {k:24s} {v}")
    T = {}
    for f in sorted(glob.glob(os.path.join(HERE, "traj_s*_n*.npz"))):
        D = np.load(f); lab = D["lab_hall"].astype(bool)
        name = os.path.basename(f)[:-4]
        T[name] = {"n": int(len(lab)), "n_hall": int(lab.sum())}
        for k in D.files:
            if k.startswith("hal_"):
                T[name][k[4:]] = row(D[k], lab)
        print(name, json.dumps(T[name], indent=0))
    json.dump(dict(variants=out, traj=T), open(os.path.join(HERE, "results.json"), "w"), indent=1)

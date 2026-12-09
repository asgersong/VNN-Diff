"""Collect per arm/seed/generation shape-count stats of generated and kept sets (CPU only, read-only inputs).
Writes stats.json in this directory. Kept indices are recomputed exactly as recursive.py does."""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/shapes")
import json, os, sys, glob
import numpy as np
R = layout.RESULTS
OUT = layout.workdir("overnight/blank_mitigation/mechanism")
G0 = {("det", s): (f"{R}/shapes_study/runs/p3/det_s{s}" if s < 3 else f"{R}/overnight/seeds5/runs/det_s{s}") for s in range(5)}
G0.update({("vnn", s): (f"{R}/shapes_study/runs/mid/vnn_mid_s{s}" if s < 3 else f"{R}/overnight/seeds5/runs/vnn_mid_s{s}") for s in range(5)})
G0.update({("detj", s): f"{R}/shapes_study/runs/jspread_g0/det_s{s}" for s in range(5)})
DIRS = [f"{R}/shapes_study/runs/recursive_mid", f"{R}/overnight/blank_mitigation/data/scylla_npz/recursive_mid",
        f"{R}/overnight/blank_mitigation/data/scylla_npz/recursive"]
ARMS = ["det_hal", "det_random", "det_spread", "mid_hal", "mid_random", "mid_spread"]


def find(arm, s, g):
    if g == 0:
        kind = "detj" if arm == "det_spread" else ("det" if arm.startswith("det") else "vnn")
        return G0[(kind, s)] + "_samples.npz"
    for d in DIRS:
        p = f"{d}/{arm}_s{s}_g{g}_samples.npz"
        if os.path.exists(p):
            return p


def nshape(S):
    n = S["lab_px"].sum(1)
    n = np.where(S["lab_blank"], 0, n)  # cv-blank images count as 0
    return n


def kept_idx(S, filt, seed, g, keep=5000):
    if filt == "random":
        return np.random.default_rng(seed + 1000 * g).choice(len(S["lab_px"]), keep, replace=False)
    return np.argsort(S[filt], kind="stable")[:keep]


def dist(n):
    return [float((np.minimum(n, 4) == k).mean()) for k in range(5)]


def fg(X):
    return (X > 180).reshape(len(X), -1).sum(1)


def main():
    import labels
    T = np.load(f"{R}/shapes_study/data/train.npz")["X"]
    LT = labels.label(T)
    nT = np.where(LT["blank"], 0, LT["px"].sum(1))
    out = {"train": dict(dist=dist(nT), mean=float(nT.mean()), raw_px_dist=dist(LT["px"].sum(1)),
                         fg=float(fg(T).mean()), hall=float(LT["hall"].mean())), "arms": {}}
    for arm in ARMS:
        filt = arm.split("_")[1]
        for s in range(5):
            gens = []
            for g in range(5):
                p = find(arm, s, g)
                if p is None or not os.path.exists(p):
                    break
                S = np.load(p)
                n = nshape(S)
                idx = kept_idx(S, filt, s, g)
                X = S["X"]
                f = fg(X)
                sc = S[filt] if filt != "random" else None
                rec = dict(path=p, gen=dist(n), gen_mean=float(n.mean()), kept=dist(n[idx]), kept_mean=float(n[idx].mean()),
                           blank=float(S["lab_blank"].mean()), kept_blank=float(S["lab_blank"][idx].mean()),
                           hall=float(S["lab_hall"].mean()), kept_hall=float(S["lab_hall"][idx].mean()),
                           fg=float(f.mean()), kept_fg=float(f[idx].mean()), unknown=float(S["lab_unknown"].mean()))
                if sc is not None:
                    from scipy.stats import spearmanr
                    rec["rho_score_n"] = float(spearmanr(sc, n).correlation)
                    rec["rho_score_fg"] = float(spearmanr(sc, f).correlation)
                    # mean score per shape count
                    rec["score_by_n"] = {int(k): float(np.median(sc[np.minimum(n, 4) == k])) for k in range(5) if (np.minimum(n, 4) == k).sum() >= 5}
                    rec["keep_rate_by_n"] = {int(k): float(np.isin(np.where(np.minimum(n, 4) == k)[0], idx).mean()) for k in range(5) if (np.minimum(n, 4) == k).sum() >= 5}
                gens.append(rec)
            if gens:
                out["arms"][f"{arm}_s{s}"] = gens
                print(arm, s, len(gens), [round(r["gen_mean"], 3) for r in gens], flush=True)
    json.dump(out, open(f"{OUT}/stats.json", "w"), indent=1)


if __name__ == "__main__":
    main()

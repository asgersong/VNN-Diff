"""Analyse out/attr_<tag>_s*.npz from gauss_attrib.py: per-site AUROC of the output x0 spread produced by each
noise site alone, per t (0..15) and in the window t<8; held-out logistic combination of the per-site
attributions (train seeds -> test seeds) against the all-sites x0 spread and Hal.

Usage: python attr_analyse.py <tag> [train] [test]
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import json
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

warnings.filterwarnings("ignore")
HERE = layout.workdir("overnight/layer_unc")
from vnndiff import metrics as pm  # noqa: E402

OUT, FIG = os.path.join(HERE, "out"), os.path.join(HERE, "figs")
SITES = ['t_proj', 'in_fc', 'Lfc1#1', 'Lenc#1', 'Lfc2#1', 'Lfc1#2', 'Lenc#2', 'Lfc2#2', 'Lfc1#3', 'Lenc#3', 'Lfc2#3',
         'all sites']


def main():
    tag = sys.argv[1]
    train = [int(s) for s in (sys.argv[2] if len(sys.argv) > 2 else "0,1,2").split(",")]
    test = [int(s) for s in (sys.argv[3] if len(sys.argv) > 3 else "10,11,12,13,14").split(",")]
    D = {}
    for s in sorted(set(train + test)):
        p = os.path.join(OUT, f"attr_{tag}_s{s}.npz")
        if os.path.exists(p):
            D[s] = dict(np.load(p))
    print("seeds", list(D), {s: int(d["hall"].sum()) for s, d in D.items()})
    nt = D[next(iter(D))]["att"].shape[1]
    A = np.array([[[pm.auroc(d["att"][:, t, j], d["hall"]) for t in range(nt)] for j in range(len(SITES))]
                  for d in D.values()])  # seeds, sites, t
    W = np.array([[pm.auroc(d["att"][:, :8, j].mean(1), d["hall"]) for j in range(len(SITES))] for d in D.values()])
    hal = np.array([pm.auroc(d["hal_t8"], d["hall"]) for d in D.values()])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    M = A.mean(0)
    im = ax.imshow(M, cmap="RdBu_r", vmin=0, vmax=1, aspect="auto")
    for (r, c), v in np.ndenumerate(M):
        ax.text(c, r, f"{v:.2f}"[1:] if v < 1 else "1", ha="center", va="center", fontsize=5.5)
    ax.set_yticks(range(len(SITES)))
    ax.set_yticklabels([f"{s}  (t<8: {w:.3f})" for s, w in zip(SITES, W.mean(0))], fontsize=7)
    ax.set_xticks(range(nt))
    ax.set_xlabel("t")
    ax.set_title(f"{tag}: AUROC of the x0 spread produced by one noise site alone\n"
                 f"({len(D)} seeds, mean; Hal t<8 {hal.mean():.3f})", fontsize=9)
    fig.colorbar(im, ax=ax, shrink=0.8)
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, f"attr_{tag}_heatmap.png"), dpi=140, bbox_inches="tight")
    plt.close(fig)
    res = {"seeds": list(D), "n_hall": {s: int(d["hall"].sum()) for s, d in D.items()},
           "auroc_t<8_mean": dict(zip(SITES, W.mean(0).tolist())), "auroc_t<8_sd": dict(zip(SITES, W.std(0).tolist())),
           "hal_t<8": [float(hal.mean()), float(hal.std())], "auroc_by_t": M.tolist()}
    tr, te = [s for s in train if s in D], [s for s in test if s in D]
    if tr and te:
        def X(d, cols):
            return np.log(np.maximum(d["att"][:, :8][:, :, cols].reshape(len(d["hall"]), -1), 1e-12))
        for name, cols in (("11 sites x 8 steps", list(range(11))), ("11 sites + all, x 8 steps", list(range(12))),
                           ("best single site t<8 (chosen on train)", None)):
            if cols is None:
                wtr = np.array([[pm.auroc(D[s]["att"][:, :8, j].mean(1), D[s]["hall"]) for j in range(11)] for s in tr]).mean(0)
                j = int(np.argmax(wtr))
                sc = {s: pm.report(D[s]["att"][:, :8, j].mean(1), D[s]["hall"]) for s in te}
                name = f"best single site t<8 (chosen on train: {SITES[j]})"
            else:
                Xtr = np.concatenate([X(D[s], cols) for s in tr])
                ytr = np.concatenate([D[s]["hall"] for s in tr])
                scl = StandardScaler().fit(Xtr)
                clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000).fit(scl.transform(Xtr), ytr)
                sc = {s: pm.report(clf.decision_function(scl.transform(X(D[s], cols))), D[s]["hall"]) for s in te}
            res[f"combo|{name}"] = {s: v for s, v in sc.items()}
            a = [v["auroc"] for v in sc.values()]
            k = [v["keep95"]["removed"] for v in sc.values()]
            print(f"{name:55s} test AUROC {np.mean(a):.4f} +- {np.std(a):.4f} keep95 removed {np.mean(k):.1f}")
        for name, f in (("all-sites x0 spread t<8", lambda d: d["att"][:, :8, 11].mean(1)), ("Hal t<8", lambda d: d["hal_t8"])):
            sc = {s: pm.report(f(D[s]), D[s]["hall"]) for s in te}
            res[f"ref|{name}"] = sc
            a = [v["auroc"] for v in sc.values()]
            k = [v["keep95"]["removed"] for v in sc.values()]
            print(f"{name:55s} test AUROC {np.mean(a):.4f} +- {np.std(a):.4f} keep95 removed {np.mean(k):.1f}")
    for s, w, sd in zip(SITES, W.mean(0), W.std(0)):
        print(f"  {s:10s} t<8 AUROC {w:.3f} +- {sd:.3f}")
    json.dump(res, open(os.path.join(OUT, f"attr_{tag}_analysis.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()

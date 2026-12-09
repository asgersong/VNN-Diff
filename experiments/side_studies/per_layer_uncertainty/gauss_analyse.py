"""Analyse out/<tag>_s*.npz from gauss_layers.py.

1. Per-layer AUROC over layer x t-bin for an_s, an_r, emp (and the output x0 spread), mean over seeds -> heatmap.
2. Window scores (t<8, t<16, t<64), per layer, against x0 spread t<8 and Hal.
3. Learned combination: logistic regression on log features, trained on TRAIN seeds, tested on TEST seeds.
4. Trajectories of hallucinated samples: per-layer emp relative to in-support median, against the moment the
   predicted x0 last switches its nearest mode.

Usage: python gauss_analyse.py <tag> [train seeds comma] [test seeds comma]
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import json
import warnings
warnings.filterwarnings('ignore')
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

HERE = layout.workdir("overnight/layer_unc")
from vnndiff import metrics as pm  # noqa: E402

OUT, FIG = os.path.join(HERE, "out"), os.path.join(HERE, "figs")
FEATS = ("an_s", "an_r", "emp")


def load(tag, seeds):
    D = {}
    for s in seeds:
        p = os.path.join(OUT, f"{tag}_s{s}.npz")
        if os.path.exists(p):
            D[s] = dict(np.load(p))
    return D


def window(d, key, hi, field="feats"):
    """Step-weighted mean over the bins with t < hi. feats: (n, L, nb, 3) -> (n, L, 3). x0_sp: (n, nb) -> (n,).
    emp and x0_sp use the steps that had K passes (all steps below 64), so for hi <= 64 the weights are widths."""
    e = d["edges"]
    nb = np.searchsorted(e, hi) if hi in e else None
    assert nb is not None, hi
    w = np.diff(e)[:nb].astype(float)
    w /= w.sum()
    x = d[field]
    return (x[:, :, :nb] * w[None, None, :, None]).sum(2) if x.ndim == 4 else (x[:, :nb] * w[None]).sum(1)


def heatmap(D, tag):
    names = list(D[next(iter(D))]["names"])
    edges = D[next(iter(D))]["edges"]
    A = np.full((len(D), 4, len(names), len(edges) - 1), np.nan)
    for i, (s, d) in enumerate(D.items()):
        h = d["hall"]
        for f in range(3):
            for L in range(len(names)):
                for b in range(len(edges) - 1):
                    A[i, f, L, b] = pm.auroc(d["feats"][:, L, b, f], h)
        for b in range(len(edges) - 1):
            A[i, 3, 0, b] = pm.auroc(d["x0_sp"][:, b], h)
    M = np.nanmean(A, 0)
    fig, axs = plt.subplots(1, 4, figsize=(19, 4.2), gridspec_kw=dict(width_ratios=[1, 1, 1, 1]))
    labs = [f"{a}-{b - 1}" if b - a > 1 else f"{a}" for a, b in zip(edges[:-1], edges[1:])]
    for f, ax in enumerate(axs):
        m = M[f] if f < 3 else M[3, :1]
        im = ax.imshow(m, cmap="RdBu_r", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(labs)))
        ax.set_xticklabels(labs, rotation=90, fontsize=7)
        ax.set_yticks(range(len(names) if f < 3 else 1))
        ax.set_yticklabels(names if f < 3 else ["x0 spread"], fontsize=8)
        ax.set_title((FEATS[f] if f < 3 else "output x0 spread") + f" (mean of {len(D)} seeds)", fontsize=9)
        ax.set_xlabel("t bin")
        for (r, c), v in np.ndenumerate(m):
            if np.isfinite(v) and (v > 0.8 or v < 0.2):
                ax.text(c, r, f"{v:.2f}"[1:], ha="center", va="center", fontsize=5.5, color="w")
    fig.colorbar(im, ax=axs, shrink=0.8, label="AUROC (hallucinated vs in-support)")
    fig.savefig(os.path.join(FIG, f"{tag}_auroc_heatmap.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)
    return A, names, labs


def design(d, his=(8, 16, 64, 1000)):
    """Feature matrix: log of every per-layer feature in each bin below 1000 plus log x0 spread bins."""
    n = len(d["hall"])
    f = np.log(np.maximum(d["feats"], 1e-12)).reshape(n, -1)
    o = np.log(np.maximum(d["x0_sp"], 1e-12))
    return np.concatenate([f, o], 1)


def design_window(d, hi):
    w = window(d, None, hi)
    return np.log(np.maximum(w.reshape(len(w), -1), 1e-12))


def combo(D, train, test, kind):
    tr = [s for s in train if s in D]
    te = [s for s in test if s in D]
    if not tr or not te:
        return None
    mk = {"all bins": design, "t<8 per layer": lambda d: design_window(d, 8),
          "t<16 per layer": lambda d: design_window(d, 16), "t<64 per layer": lambda d: design_window(d, 64),
          "emp t<8 per layer": lambda d: design_window(d, 8).reshape(len(d["hall"]), -1, 3)[:, :, 2],
          "an_s t<8 per layer": lambda d: design_window(d, 8).reshape(len(d["hall"]), -1, 3)[:, :, 0]}[kind]
    Xtr = np.concatenate([mk(D[s]) for s in tr])
    ytr = np.concatenate([D[s]["hall"] for s in tr])
    keep = np.isfinite(Xtr).all(0) & (Xtr.std(0) > 1e-9)
    sc = StandardScaler().fit(Xtr[:, keep])
    clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000).fit(sc.transform(Xtr[:, keep]), ytr)
    out = {}
    for s in te:
        p = clf.decision_function(sc.transform(mk(D[s])[:, keep]))
        out[s] = pm.report(p, D[s]["hall"])
    return out


def trajectories(D, tag):
    """Per-layer emp along the trajectory, normalised by the in-support median at each t."""
    d0 = D[next(iter(D))]
    names = list(d0["names"])
    L = len(names)
    T = d0["traj"].shape[1]
    tk = np.array([t for t in range(T) if t < 64 or t % 8 == 0])
    rel, last_switch, peak, ex, far, switch_normal = [], [], [], [], [], []
    for s, d in D.items():
        tr = d["traj"].astype(np.float32)
        th = d["traj_hall"]
        dim = d["x"].shape[1]
        emp = tr[:, :, 2:3 * L:3][:, tk]  # n, tk, L
        x0sp = tr[:, tk, 3 * L]
        x0h = tr[:, :, 3 * L + 1:3 * L + 1 + dim]
        med = np.nanmedian(emp[~th], 0)
        medx = np.nanmedian(x0sp[~th], 0)
        r = np.concatenate([emp[th] / med[None], (x0sp[th] / medx[None])[..., None]], 2)
        r = np.where(np.isfinite(r), r, np.nan)
        rel.append(r)
        modes = d["modes"]
        nm = np.sqrt(((x0h[th][:, :, None] - modes[None, None]) ** 2).sum(-1)).argmin(-1)  # nh, T
        dm = np.sqrt(((x0h[th][:, :, None] - modes[None, None]) ** 2).sum(-1)).min(-1) / d["sigma"]
        nmn = np.sqrt(((x0h[~th][:, :, None] - modes[None, None]) ** 2).sum(-1)).argmin(-1)
        for j in range(len(nmn)):
            ch = np.where(nmn[j, 1:] != nmn[j, :-1])[0]
            switch_normal.append(ch.min() + 1 if len(ch) else 0)
        for j in range(len(nm)):
            ch = np.where(nm[j, 1:] != nm[j, :-1])[0]
            last_switch.append(ch.min() + 1 if len(ch) else 0)  # latest switch in reverse time (smallest t)
            far.append(int(np.argmax(dm[j, :200])))  # t < 200 at which pred. x0 is farthest from every mode
        peak.append(tk[np.nanargmax(np.where((tk[None, :, None] < 200) & np.isfinite(r), r, -np.inf), 1)])  # nh, L+1
        if not ex:
            ex = [(r[j, :, :L], dm[j], r[j, :, L]) for j in range(min(4, len(r)))]
    rel = np.concatenate(rel)
    peak = np.concatenate(peak)
    last_switch = np.array(last_switch)
    far = np.array(far)
    # figure: median relative emp per layer against t, hallucinated samples
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.2))
    cm = plt.get_cmap("viridis")
    for l in range(L):
        axs[0].plot(tk + 1, np.nanmedian(rel[:, :, l], 0), color=cm(l / max(L - 1, 1)), label=names[l], lw=1)
    axs[0].plot(tk + 1, np.nanmedian(rel[:, :, L], 0), "k--", lw=2, label="output x0 spread")
    axs[0].set_xscale("log")
    axs[0].set_yscale("log")
    axs[0].axhline(1, color="grey", lw=0.5)
    axs[0].set_xlabel("t + 1")
    axs[0].set_ylabel("emp std / in-support median at the same t")
    axs[0].set_title(f"{tag}: hallucinated samples (n={len(rel)}), median over samples", fontsize=9)
    axs[0].legend(fontsize=6, ncol=2)
    axs[1].hist(last_switch, bins=np.arange(0, 120, 4), alpha=0.6, label="last nearest-mode switch of pred. x0")
    axs[1].hist(peak[:, -1], bins=np.arange(0, 120, 4), alpha=0.6, label="peak of rel. output x0 spread")
    axs[1].set_xlabel("t")
    axs[1].set_ylabel("hallucinated samples")
    axs[1].legend(fontsize=7)
    fig.savefig(os.path.join(FIG, f"{tag}_traj.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)
    # examples
    if ex:
        fig, axs = plt.subplots(1, len(ex), figsize=(4 * len(ex), 3.4))
        for ax, (r, dm, xr) in zip(np.atleast_1d(axs), ex):
            for l in range(L):
                ax.plot(tk + 1, r[:, l], color=cm(l / max(L - 1, 1)), lw=0.8)
            ax.plot(tk + 1, xr, "k--", lw=1.5)
            ax2 = ax.twinx()
            ax2.plot(np.arange(T) + 1, dm, color="red", lw=1)
            ax2.set_yscale("log")
            ax2.set_ylabel("dist. of pred. x0 to nearest mode / sigma", color="red", fontsize=7)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(1, 1000)
            ax.set_xlabel("t + 1")
        fig.suptitle(f"{tag}: example hallucinated trajectories (colour = layer, black = x0 spread)", fontsize=9)
        fig.savefig(os.path.join(FIG, f"{tag}_traj_examples.png"), dpi=130, bbox_inches="tight")
        plt.close(fig)
    nm2 = names + ["x0_sp"]
    corr = {nm2[l]: float(np.corrcoef(peak[:, l], last_switch)[0, 1]) for l in range(L + 1)}
    sp = {}
    from scipy.stats import spearmanr
    for l in range(L + 1):
        sp[nm2[l]] = float(spearmanr(peak[:, l], last_switch).correlation)
    corr_far = {nm2[l]: float(np.corrcoef(peak[:, l], far)[0, 1]) for l in range(L + 1)}
    return dict(n_hall=int(len(rel)), last_switch_median=float(np.median(last_switch)),
                last_switch_quartiles=np.percentile(last_switch, [25, 50, 75]).tolist(),
                last_switch_normal_quartiles=np.percentile(switch_normal, [25, 50, 75]).tolist(),
                far_median=float(np.median(far)), corr_peak_far=corr_far,
                rel_median_by_t={names[l] if l < L else "x0_sp": np.nanmedian(rel[:, :, l], 0).tolist()
                                 for l in range(L + 1)}, tk=tk.tolist(),
                peak_median={names[l]: float(np.median(peak[:, l])) for l in range(L)},
                peak_median_x0sp=float(np.median(peak[:, L])),
                corr_peak_switch=corr, spearman_peak_switch=sp, frac_peak_within_8_of_switch={
                    nm2[l]: float(np.mean(np.abs(peak[:, l] - last_switch) <= 8)) for l in range(L + 1)},
                frac_peak_within_2_of_switch={nm2[l]: float(np.mean(np.abs(peak[:, l] - last_switch) <= 2)) for l in range(L + 1)})


def main():
    tag = sys.argv[1]
    train = [int(s) for s in (sys.argv[2] if len(sys.argv) > 2 else "0,1,2").split(",")]
    test = [int(s) for s in (sys.argv[3] if len(sys.argv) > 3 else "10,11,12,13,14").split(",")]
    os.makedirs(FIG, exist_ok=True)
    D = load(tag, sorted(set(train + test)))
    print("seeds", list(D), "n_hall", {s: int(d["hall"].sum()) for s, d in D.items()})
    A, names, labs = heatmap(D, tag)
    res = {"seeds": list(D), "n": {s: int(len(d["hall"])) for s, d in D.items()},
           "n_hall": {s: int(d["hall"].sum()) for s, d in D.items()}, "names": names, "bins": labs,
           "auroc_mean": np.nanmean(A, 0).tolist(), "auroc_sd": np.nanstd(A, 0).tolist()}
    win = {}
    for hi in (8, 16, 64):
        for f in range(3):
            for L, nm in enumerate(names):
                v = [pm.auroc(window(d, None, hi)[:, L, f], d["hall"]) for d in D.values()]
                win[f"{FEATS[f]}|{nm}|t<{hi}"] = (float(np.mean(v)), float(np.std(v)))
        v = [pm.auroc(window(d, None, hi, "x0_sp"), d["hall"]) for d in D.values()]
        win[f"x0_sp|t<{hi}"] = (float(np.mean(v)), float(np.std(v)))
    for k in ("hal_t<8", "hal_t<=8", "hal_t<15"):
        v = [pm.auroc(d[k], d["hall"]) for d in D.values()]
        win[k] = (float(np.mean(v)), float(np.std(v)))
    res["window_auroc"] = win
    # per test seed references
    ref = {}
    for s in test:
        if s in D:
            d = D[s]
            ref[s] = {"x0_sp|t<8": pm.report(window(d, None, 8, "x0_sp"), d["hall"]),
                      "hal_t<8": pm.report(d["hal_t<8"], d["hall"]), "hal_t<15": pm.report(d["hal_t<15"], d["hall"])}
    res["ref_test"] = ref
    res["combo"] = {}
    for kind in ("an_s t<8 per layer", "emp t<8 per layer", "t<8 per layer", "t<16 per layer", "t<64 per layer",
                 "all bins"):
        c = combo(D, train, test, kind)
        if c:
            res["combo"][kind] = c
    res["traj"] = trajectories(D, tag)
    json.dump(res, open(os.path.join(OUT, f"{tag}_analysis.json"), "w"), indent=1, default=float)
    # print summary
    best = sorted(((v[0], k) for k, v in win.items()), key=lambda z: -abs(z[0] - 0.5))[:14]
    print("top window AUROCs:", *[f"{k} {v:.3f}" for v, k in best], sep="\n  ")
    for k in ("x0_sp|t<8", "hal_t<8", "hal_t<15"):
        print(k, win[k])
    for kind, c in res["combo"].items():
        a = [c[s]["auroc"] for s in c]
        print(f"combo {kind:22s} test AUROC {np.mean(a):.4f} +- {np.std(a):.4f}  per seed " +
              " ".join(f"{x:.3f}" for x in a))
    for k in ("x0_sp|t<8", "hal_t<8"):
        a = [ref[s][k]["auroc"] for s in ref]
        if a:
            print(f"ref   {k:22s} test AUROC {np.mean(a):.4f} +- {np.std(a):.4f}  per seed " + " ".join(f"{x:.3f}" for x in a))
    print(json.dumps(res["traj"], indent=1)[:1500])


if __name__ == "__main__":
    main()

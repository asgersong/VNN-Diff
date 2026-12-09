"""Hallucination rate trends (paper Sec. 4.1, App. C): 1D rate vs training-set size and vs T, both at
3k and 10k epochs, and Gaussian25 rate vs training epochs (T = 1000) plus T = 500 (recursive g0).
Rates use the largest sample available per model (score.py files when present, else the 100k or 1M
training-time evaluation). Writes out/trend.json and fig_trends.png. CPU only.
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = layout.workdir("overnight/repro_gauss")
OUT = os.path.join(HERE, "out")
PS = os.path.join(HERE, "..", "..", "param_study", "results")


def rate_entry(n, k):
    return dict(n=int(n), n_hall=int(k), rate=k / n)


def collect():
    pts = []  # dict(n_data, T, seed, epoch, n, n_hall, rate, src)
    # baseline 50k, T=1000: training-time evals (1M samples) and score.py files
    for s in range(5):
        j = json.load(open(os.path.join(PS, "g1d", f"g1d_det_eps_s{s}.json")))
        for e in j["evals"]:
            pts.append(dict(n_data=50000, T=1000, seed=s, epoch=e["epoch"], src="train-eval 1M",
                            **rate_entry(1_000_000, round(e["metrics"]["hall"] * 1_000_000))))
        for ep in (3000, 10000):
            f = os.path.join(OUT, f"g1d_det_s{s}_e{ep}.npz")
            if os.path.exists(f):
                h = np.load(f)["hall"]
                pts.append(dict(n_data=50000, T=1000, seed=s, epoch=ep, src="score.py", **rate_entry(len(h), h.sum())))
    # trend runs
    for f in sorted(glob.glob(os.path.join(OUT, "trend", "*.json"))):
        j = json.load(open(f))
        c = j["config"]
        if c.get("means"):
            continue  # mode-distance runs, see means()
        for e in j["evals"]:
            pts.append(dict(n_data=c["n_data"], T=c["T"], seed=c["seed"], epoch=e["epoch"], src="train-eval 100k",
                            **rate_entry(c["n_samples"], round(e["metrics"]["hall"] * c["n_samples"]))))
    for f in sorted(glob.glob(os.path.join(OUT, "trend_*.npz"))):
        m = re.search(r"n(\d+)k_T(\d+)_s(\d+)_e(\d+)", f)
        h = np.load(f)["hall"]
        pts.append(dict(n_data=int(m[1]) * 1000, T=int(m[2]), seed=int(m[3]), epoch=int(m[4]), src="score.py",
                        **rate_entry(len(h), h.sum())))
    # Gaussian25
    g25 = []
    for s in range(5):
        j = json.load(open(os.path.join(PS, "g25", f"g25_det_eps_s{s}.json")))
        for e in j["evals"]:
            n = j["config"].get("n_samples", 10000)
            g25.append(dict(T=1000, seed=s, epoch=e["epoch"], src="train-eval", **rate_entry(n, round(e["metrics"]["hall"] * n))))
        f = os.path.join(OUT, f"g25_det_s{s}_e10000.npz")
        if os.path.exists(f):
            h = np.load(f)["hall"]
            g25.append(dict(T=1000, seed=s, epoch=10000, src="score.py", **rate_entry(len(h), h.sum())))
    for f in sorted(glob.glob(os.path.join(PS, "recursive", "g0", "det_s?_g0_scored.npz.json"))):
        j = json.load(open(f))
        g25.append(dict(T=500, seed=int(re.search(r"det_s(\d)", f)[1]), epoch=10000, src="recursive g0",
                        **rate_entry(j["n"], j["n_hall"])))
    return pts, g25


def best(pts, **kw):
    """Per seed, the entry with the most samples matching kw."""
    sel = [p for p in pts if all(p[k] == v for k, v in kw.items())]
    by = {}
    for p in sel:
        if p["seed"] not in by or p["n"] > by[p["seed"]]["n"]:
            by[p["seed"]] = p
    return sorted(by.values(), key=lambda p: p["seed"])


def means():
    """Paper Sec. 4.1: with means 1, 2, 4 the 2-4 gap should hold far fewer interpolated samples."""
    from where import where_1d
    res = {}
    for f in sorted(glob.glob(os.path.join(OUT, "means_*.npz"))):
        d = np.load(f)
        r, _ = where_1d(d["x"], d["modes"], float(d["sigma"]))
        res[os.path.basename(f)[6:-4]] = r
        print(os.path.basename(f), r)
    return res


def main():
    pts, g25 = collect()
    mres = means()
    fig, ax = plt.subplots(1, 4, figsize=(20, 4.3))
    table = {}
    for ep, mk, col in ((3000, "s", "#e3a248"), (10000, "o", "#2a78d6")):
        for nd in (25000, 50000, 100000, 200000):
            b = best(pts, n_data=nd, T=1000, epoch=ep)
            if not b:
                continue
            r = [100 * p["rate"] for p in b]
            table[f"1d_n{nd // 1000}k_T1000_e{ep}"] = b
            ax[0].scatter([nd] * len(r), np.maximum(r, 1e-5), marker=mk, color=col, alpha=0.7,
                          label=f"{ep} epochs" if nd == 50000 else None)
            ax[0].plot(nd, np.mean(r), "_", color="k", ms=14)
        for T in (250, 500, 1000):
            b = best(pts, n_data=50000, T=T, epoch=ep)
            if not b:
                continue
            r = [100 * p["rate"] for p in b]
            table[f"1d_n50k_T{T}_e{ep}"] = b
            ax[1].scatter([T] * len(r), np.maximum(r, 1e-5), marker=mk, color=col, alpha=0.7,
                          label=f"{ep} epochs" if T == 1000 else None)
            ax[1].plot(T, np.mean(r), "_", color="k", ms=14)
    for T, ep_list in ((1000, (1000, 3000, 10000)), (500, (10000,))):
        for ep in ep_list:
            b = best(g25, T=T, epoch=ep)
            if not b:
                continue
            r = [100 * p["rate"] for p in b]
            table[f"g25_T{T}_e{ep}"] = b
            ax[2].scatter([ep] * len(r), r, color="#2a78d6" if T == 1000 else "#e34948", alpha=0.7,
                          label=f"T = {T}" if ep == 10000 else None)
            ax[2].plot(ep, np.mean(r), "_", color="k", ms=14)
    # same 1D runs against optimiser steps (epochs x batches per epoch, batch 10k)
    cols = {25000: "#e3a248", 50000: "#2a78d6", 100000: "#3aa365", 200000: "#8e5bd0"}
    for nd, col in cols.items():
        for ep, mk in ((3000, "s"), (10000, "o")):
            b = best(pts, n_data=nd, T=1000, epoch=ep)
            if b:
                steps = ep * -(-nd // 10000)
                r = [100 * p["rate"] for p in b]
                ax[3].scatter([steps] * len(r), r, marker=mk, color=col, alpha=0.75,
                              label=f"{nd // 1000}k points" if ep == 3000 or nd == 25000 and ep == 10000 and False else None)
                table.setdefault("steps", []).append(dict(n_data=nd, epoch=ep, steps=steps, mean_rate=float(np.mean(r)),
                                                          median_rate=float(np.median(r)), seeds=len(r)))
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=f"{nd // 1000}k points") for nd, c in cols.items()]
    ax[3].legend(handles=handles, fontsize=8)
    ax[3].set_xscale("log"); ax[3].set_yscale("log"); ax[3].set_xlabel("optimiser steps (square = 3k, circle = 10k epochs)")
    ax[3].set_title("1D, T = 1000: same runs against optimiser steps", fontsize=9)
    ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("training-set size")
    ax[0].set_ylabel("hallucination rate (%)"); ax[0].set_title("1D, T = 1000 (bar = mean over seeds)", fontsize=9)
    ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlabel("diffusion steps T")
    ax[1].set_title("1D, 50k training points", fontsize=9)
    ax[2].set_xscale("log"); ax[2].set_yscale("log"); ax[2].set_xlabel("training epochs")
    ax[2].set_title("Gaussian25, 100k training points", fontsize=9)
    for a in ax[:3]:
        a.legend(fontsize=8)
    fig.suptitle("Hallucination rate (> 6σ from every mode); points = seeds", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_trends.png"), dpi=130)
    json.dump(dict(points=pts, g25=g25, table=table, means=mres), open(os.path.join(OUT, "trend.json"), "w"), indent=1, default=int)
    for k, b in table.items():
        if k == "steps":
            for e in b:
                print(f"steps {e['steps']:>7d} n{e['n_data'] // 1000}k e{e['epoch']}: mean {e['mean_rate']:.4f}% median {e['median_rate']:.4f}% ({e['seeds']} seeds)")
            continue
        print(f"{k:24s} " + "  ".join(f"s{p['seed']}:{p['n_hall']}/{p['n']}={100 * p['rate']:.4f}%" for p in b))


if __name__ == "__main__":
    main()

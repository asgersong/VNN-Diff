"""Tables and figures for the Gaussian reproduction gate (REPORT.md). CPU only.
Reads score.py outputs in out/, the existing param_study sample files, and the VNN spread_paper JSONs.
Writes out/summary.json and fig_*.png.
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/gaussians")
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = layout.workdir("overnight/repro_gauss")
import core  # noqa: E402
from vnndiff import metrics as pm  # noqa: E402
from where import where_1d, where_2d  # noqa: E402

PS = os.path.join(HERE, "..", "..", "param_study", "results")
OUT = os.path.join(HERE, "out")
BLUE, RED, GREY = "#2a78d6", "#e34948", "#888888"


def at_removed(score, label, rem=0.95):
    """Fraction of in-support kept when the threshold removes `rem` of the hallucinations."""
    thr = float(np.quantile(score[label], 1 - rem))
    return pm.removed_kept(score, label, thr)


def youden_fast(score, label):
    """Exact Youden-optimal threshold (flag score > thr) via one sort; same definition as
    vnndiff.metrics.youden but O(n log n), for millions of samples."""
    o = np.argsort(score, kind="stable")
    s, l = score[o], label[o]
    npos, nneg = l.sum(), (~l).sum()
    pos_flag = npos - np.concatenate([[0], np.cumsum(l)])       # hallucinations above a cut before i
    neg_kept = np.concatenate([[0], np.cumsum(~l)])             # in-support below that cut
    valid = np.concatenate([[True], s[1:] != s[:-1], [True]])   # only cut between distinct values
    j = pos_flag / npos + neg_kept / nneg
    j[~valid] = -1
    i = int(np.argmax(j))
    thr = s[0] - 1 if i == 0 else (s[i - 1] + s[i]) / 2 if i < len(s) else s[-1]
    return (float(thr), *pm.removed_kept(score, label, thr))


def detect(score, hall):
    score = np.where(np.isfinite(score), score, np.inf)
    r = dict(auroc=pm.auroc(score, hall), median_hall=float(np.median(score[hall])) if hall.any() else None,
             median_in=float(np.median(score[~hall])))
    if hall.any():
        for name, (thr, rem, kept) in (("keep95", pm.at_keep(score, hall)), ("youden", youden_fast(score, hall))):
            r[name] = dict(thr=thr, removed=rem, kept=kept)
    if hall.sum() >= 2:
        r["rem95"] = dict(zip(("removed", "kept"), at_removed(score, hall)))
    return r


def ms(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], dtype=float)
    return (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0, len(v))


def score_file(f, dim):
    d = np.load(f)
    x, modes, sigma = d["x"], d["modes"], float(d["sigma"])
    loc, hall = (where_1d if dim == 1 else where_2d)(x, modes, sigma)
    assert (hall == d["hall"]).all()
    det = {f"k{k}": detect(d[f"hal_{k}"], hall) for k in (5, 8, 9, 15, 20)}
    return dict(file=os.path.relpath(f, HERE), n=int(len(x)), n_hall=int(hall.sum()),
                rate=float(hall.mean()), where=loc, detect=det)


def summarise(rows, k):
    keys = [("rate", lambda r: 100 * r["rate"]), ("auroc", lambda r: r["detect"][k]["auroc"])]
    for thr in ("keep95", "youden", "rem95"):
        for q in ("removed", "kept"):
            keys.append((f"{thr}_{q}", lambda r, thr=thr, q=q: r["detect"][k].get(thr, {}).get(q)))
    return {name: ms([fn(r) for r in rows]) for name, fn in keys}


# ----------------------------------------------------------------------------- figures
def fig_1d(f, png, title):
    d = np.load(f)
    x, hall, sel = d["x"][:, 0], d["hall"], d["sel"]
    modes, sigma = d["modes"][:, 0], float(d["sigma"])
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    bins = np.linspace(0.6, 3.4, 561)
    ax[0].hist(x[~hall], bins=bins, color=BLUE, label="in support (< 6σ)")
    ax[0].hist(x[hall], bins=bins, color=RED, label=f"hallucination ({hall.sum()})")
    ax[0].set_yscale("log")
    for m in modes:
        ax[0].axvspan(m - 6 * sigma, m + 6 * sigma, color=GREY, alpha=0.15, lw=0)
    for mid in (modes[:-1] + modes[1:]) / 2:
        ax[0].axvline(mid, color="k", ls=":", lw=0.8)
    ax[0].set_xlabel("x"); ax[0].set_ylabel("count (log)")
    ax[0].set_title("samples; grey = 6σ bands, dotted = midpoints", fontsize=9)
    ax[0].legend(fontsize=8)
    tx = d["traj_x0"][..., 0]  # (n_sel, L, ) t = L-1 .. 0
    L = tx.shape[1]
    ts = np.arange(L - 1, -1, -1)
    hs = np.isin(sel, np.nonzero(hall)[0])
    rng = np.random.default_rng(0)
    ih = rng.choice(np.nonzero(hs)[0], min(12, hs.sum()), replace=False)
    ii = rng.choice(np.nonzero(~hs)[0], 12, replace=False)
    for i in ii:
        ax[1].plot(ts, tx[i], color=BLUE, lw=0.8, alpha=0.7)
    for i in ih:
        ax[1].plot(ts, tx[i], color=RED, lw=0.9, alpha=0.9)
    ax[1].axvspan(-0.5, 14.5, color=GREY, alpha=0.15, lw=0)
    ax[1].set_xlim(L - 1, 0)
    for mid in (modes[:-1] + modes[1:]) / 2:
        ax[1].axhline(mid, color="k", ls=":", lw=0.8)
    ax[1].set_xlabel("timestep t (reverse →)"); ax[1].set_ylabel(r"predicted $\hat x_0$")
    ax[1].set_title("x0-hat trajectories: red = hallucinated, blue = in support;\nshaded = Hal window (last 15)",
                    fontsize=9)
    s = d["hal_15"]
    lb = np.logspace(np.log10(max(s.min(), 1e-9)), np.log10(s.max()), 80)
    ax[2].hist(s[~hall], bins=lb, color=BLUE, alpha=0.7, label="in support")
    ax[2].hist(s[hall], bins=lb, color=RED, alpha=0.9, label="hallucination")
    ax[2].set_xscale("log"); ax[2].set_yscale("log")
    ax[2].set_xlabel("Hal(x), last 15 steps"); ax[2].set_ylabel("count (log)")
    ax[2].legend(fontsize=8); ax[2].set_title("trajectory variance", fontsize=9)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(png, dpi=130)
    plt.close(fig)


def fig_2d(f, png, title):
    d = np.load(f)
    x, hall, sel = d["x"], d["hall"], d["sel"]
    modes, sigma = d["modes"], float(d["sigma"])
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 5))
    ax[0].scatter(x[~hall, 0], x[~hall, 1], s=0.2, c=BLUE, alpha=0.3, lw=0, label="in support")
    ax[0].scatter(x[hall, 0], x[hall, 1], s=3, c=RED, lw=0, label=f"hallucination ({hall.sum()})")
    u = np.abs(modes).max() / 2
    mids = [(a + 0.5) * u for a in range(-2, 2)]
    grid = [a * u for a in range(-2, 3)]
    mx = [(p, q) for p in mids for q in grid] + [(q, p) for p in mids for q in grid]
    mx = np.array(mx)
    ax[0].scatter(mx[:, 0], mx[:, 1], marker="x", s=14, c="k", lw=0.8, label="adjacent-mode midpoints")
    ax[0].set_aspect("equal"); ax[0].legend(fontsize=7, loc="upper right", markerscale=3)
    ax[0].set_title("samples", fontsize=9)
    tx = d["traj_x0"]  # (n_sel, L, 2)
    hs = np.isin(sel, np.nonzero(hall)[0])
    rng = np.random.default_rng(1)
    ih = rng.choice(np.nonzero(hs)[0], min(10, hs.sum()), replace=False)
    ii = rng.choice(np.nonzero(~hs)[0], 10, replace=False)
    ax[1].scatter(modes[:, 0], modes[:, 1], s=40, c=GREY, alpha=0.5)
    for i in ii:
        ax[1].plot(tx[i, -30:, 0], tx[i, -30:, 1], color=BLUE, lw=0.7, alpha=0.8)
        ax[1].plot(tx[i, -1, 0], tx[i, -1, 1], "o", color=BLUE, ms=3)
    for i in ih:
        ax[1].plot(tx[i, -30:, 0], tx[i, -30:, 1], color=RED, lw=0.8, alpha=0.9)
        ax[1].plot(tx[i, -1, 0], tx[i, -1, 1], "o", color=RED, ms=3)
    ax[1].set_aspect("equal")
    ax[1].set_title("x0-hat paths over the last 30 steps (dot = final sample)", fontsize=9)
    L = tx.shape[1]
    ts = np.arange(L - 1, -1, -1)
    for i in ii[:6]:
        ax[2].plot(ts, tx[i, :, 0] / u, color=BLUE, lw=0.7, alpha=0.8)
    for i in ih[:6]:
        ax[2].plot(ts, tx[i, :, 0] / u, color=RED, lw=0.8)
        ax[2].plot(ts, tx[i, :, 1] / u, color=RED, lw=0.8, ls="--")
    ax[2].axvspan(-0.5, 8.5, color=GREY, alpha=0.15, lw=0)
    ax[2].set_xlim(L - 1, 0)
    ax[2].set_xlabel("timestep t"); ax[2].set_ylabel("x0-hat coordinate / mode spacing")
    ax[2].set_title("coordinates (red solid x, dashed y); shaded = Hal window t=0..8", fontsize=9)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(png, dpi=130)
    plt.close(fig)


def main():
    S = {}
    # 1D, det, paper recipe (10k epochs) and 3k-epoch checkpoints
    for tag, dim, pat in (("g1d_e10000", 1, "g1d_det_s?_e10000.npz"), ("g1d_e3000", 1, "g1d_det_s?_e3000.npz"),
                          ("g25_e10000", 2, "g25_det_s?_e10000.npz")):
        rows = [score_file(f, dim) for f in sorted(glob.glob(os.path.join(OUT, pat)))]
        if rows:
            S[tag] = dict(runs=rows, k15=summarise(rows, "k15"), k9=summarise(rows, "k9"), k8=summarise(rows, "k8"),
                          k5=summarise(rows, "k5"), k20=summarise(rows, "k20"))
    # location of hallucinations in the existing training-time evaluations (sample seed 0)
    loc = {}
    for ep in (3000, 10000):
        loc[f"g1d_e{ep}"] = []
        for s in range(5):
            x = np.load(os.path.join(PS, "g1d", f"g1d_det_eps_s{s}_e{ep}.npz"))["x"]
            loc[f"g1d_e{ep}"].append(where_1d(x, np.array([[1.], [2.], [3.]]), 0.05007062980734241)[0])
    real, modes, _ = core.get_data(dict(dataset="gaussian25", seed=0))
    sig = core.empirical_sigma(real, modes)
    for ep in (1000, 3000, 10000):
        loc[f"g25_e{ep}"] = [where_2d(np.load(os.path.join(PS, "g25", f"g25_det_eps_s{s}_e{ep}.npz"))["x"], modes, sig)[0]
                             for s in range(5)]
    S["where_trainingeval"] = loc
    # recursive g0 (T = 500) deterministic, already scored at t <= 8
    S["recursive_g0_T500"] = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(PS, "recursive", "g0", "det_s?_g0_scored.npz.json")))]
    # trend runs
    tr = {}
    for f in sorted(glob.glob(os.path.join(OUT, "trend", "*.json"))):
        r = json.load(open(f))
        tr[r["config"]["name"]] = dict(evals={e["epoch"]: e["metrics"]["hall"] for e in r["evals"]})
    for f in sorted(glob.glob(os.path.join(OUT, "trend_*.npz"))):
        name = os.path.basename(f)[len("trend_"):-4]
        base, ep = name.rsplit("_e", 1)
        r = score_file(f, 1)
        tr.setdefault(base, {}).setdefault("big", {})[ep] = dict(n=r["n"], n_hall=r["n_hall"], rate=r["rate"],
                                                                 where=r["where"], k15=r["detect"]["k15"])
    S["trend"] = tr
    # VNN (finished) from the phase-1 spread JSONs
    vnn = {}
    for f in sorted(glob.glob(os.path.join(PS, "g1d", "spread_paper", "g1d_vnn*.json")) +
                    glob.glob(os.path.join(PS, "e_g25_prior", "spread_paper", "g25_vnn_eps_hybrid_s[0-9]*.json"))):
        j = json.load(open(f))
        vnn[os.path.basename(f)[:-5]] = {sd: dict(n=r["n_hall"], rate=r["hall_rate"],
                                                 **{k: r["scores"][k] for k in r["scores"] if k.startswith("aithal") or k.startswith("x0_spread|t<=8") or k.startswith("x0_spread|t<15")})
                                         for sd, r in j["runs"].items()}
    S["vnn"] = vnn
    json.dump(S, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=float)
    # figures
    for f, png, title in ((os.path.join(OUT, "g1d_det_s0_e10000.npz"), "fig_1d_samples_traj.png",
                           "1D det DDPM, seed 0, 10k epochs (paper recipe)"),
                          (os.path.join(OUT, "g1d_det_s0_e3000.npz"), "fig_1d_samples_traj_e3000.png",
                           "1D det DDPM, seed 0, 3k-epoch checkpoint")):
        if os.path.exists(f):
            fig_1d(f, os.path.join(HERE, png), title)
    f = os.path.join(OUT, "g25_det_s0_e10000.npz")
    if os.path.exists(f):
        fig_2d(f, os.path.join(HERE, "fig_2d_samples_traj.png"), "Gaussian25 det DDPM, seed 0, 10k epochs")
    return S


if __name__ == "__main__":
    S = main()
    for tag in ("g1d_e10000", "g1d_e3000", "g25_e10000"):
        if tag in S:
            for k in ("k15", "k9", "k5", "k20"):
                print(tag, k, {a: tuple(round(v, 2) for v in b[:2]) + (b[2],) for a, b in S[tag][k].items()})

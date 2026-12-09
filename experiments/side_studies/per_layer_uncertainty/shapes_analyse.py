"""Analyse shapes_layers.py outputs.

posthoc <tag> : out/ph_<tag>.npz -> per-layer AUROC (an_s, an_r, emp) bar/heatmap, localisation of the duplicated shape
                by the per-layer maps, example map grids.
traj <tag>    : out/tr_<tag>.npz -> per-layer AUROC over layer x t-window heatmap, trajectory curves, window maps.

Localisation. For a hallucinated image the contours (threshold 180, as labels.count_cv) are classified by vertex count.
The duplicated type is the one with two or more contours. Masks are the filled contours dilated by 2 px. For each
map (upsampled to 64x64, nearest) we report
  ratio_dup_other  mean map value on the duplicated-type masks / mean on the other shapes' masks (images with both)
  top_dup_frac     fraction of the top-5% pixels (205) that fall on duplicated-type masks
  top_dup_chance   area fraction of the duplicated-type masks (the expected top_dup_frac with no localisation)
  top_shape_frac   fraction of the top-5% pixels on any shape mask
Baseline: in-support images with two or more shapes, with one present type picked at random as "duplicated".
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import json
import os
import sys
import warnings

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

warnings.filterwarnings("ignore")
HERE = layout.workdir("overnight/layer_unc")
from vnndiff import metrics as pm  # noqa: E402

OUT, FIG = os.path.join(HERE, "out"), os.path.join(HERE, "figs")
FEATS = ("an_s", "an_r", "emp")
TYPES = {3: 0, 4: 1, 5: 2}
KER = np.ones((5, 5), np.uint8)


def shape_masks(img):
    _, th = cv2.threshold(np.ascontiguousarray(img, dtype=np.uint8), 180, 255, cv2.THRESH_BINARY)
    cs, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cs:
        v = len(cv2.approxPolyDP(c, 0.04 * cv2.arcLength(c, True), True))
        m = np.zeros((64, 64), np.uint8)
        cv2.drawContours(m, [c], -1, 1, thickness=-1)
        out.append((TYPES.get(v, 3), cv2.dilate(m, KER) > 0))
    return out


def up(m):
    m = np.asarray(m, dtype=np.float32)
    if m.shape[-1] == 64:
        return m
    r = 64 // m.shape[-1]
    return np.kron(m, np.ones((r, r), np.float32))


def localise_one(mp, masks, dup_type):
    dup = np.zeros((64, 64), bool)
    oth = np.zeros((64, 64), bool)
    for ty, m in masks:
        if ty == dup_type:
            dup |= m
        else:
            oth |= m
    top = mp >= np.quantile(mp, 0.95)
    r = dict(top_dup_frac=float((top & dup).sum() / top.sum()), top_dup_chance=float(dup.mean()),
             top_shape_frac=float((top & (dup | oth)).sum() / top.sum()), shape_chance=float((dup | oth).mean()),
             dup_share_top=float((top & dup).sum() / max((top & (dup | oth)).sum(), 1)),
             dup_share_area=float(dup.sum() / max((dup | oth).sum(), 1)))
    if oth.any():
        r["ratio_dup_other"] = float(mp[dup].mean() / max(mp[oth].mean(), 1e-12))
    return r


def localisation(X, hall, maps, rng):
    """maps: dict name -> (N, h, w). Returns per-map summary for hallucinated images and the baseline."""
    hall_items, base_items = [], []
    for i in range(len(X)):
        masks = shape_masks(X[i])
        types = [t for t, _ in masks if t < 3]
        cnt = np.bincount(types, minlength=3) if types else np.zeros(3, int)
        if hall[i] and cnt.max() >= 2:
            hall_items.append((i, masks, int(cnt.argmax())))
        elif not hall[i] and (cnt > 0).sum() >= 2 and cnt.max() == 1:
            base_items.append((i, masks, int(rng.choice(np.where(cnt > 0)[0]))))
    res = {}
    for name, M in maps.items():
        out = {}
        for lab, items in (("hall", hall_items), ("base", base_items)):
            rs = [localise_one(up(M[i]), masks, d) for i, masks, d in items]
            if not rs:
                continue
            o = {"n": len(rs)}
            for k in ("top_dup_frac", "top_dup_chance", "top_shape_frac", "shape_chance", "dup_share_top", "dup_share_area"):
                o[k] = float(np.mean([r[k] for r in rs]))
            rr = [r["ratio_dup_other"] for r in rs if "ratio_dup_other" in r]
            if rr:
                o["ratio_dup_other_median"] = float(np.median(rr))
                o["frac_dup_gt_other"] = float(np.mean(np.array(rr) > 1))
                o["n_ratio"] = len(rr)
            out[lab] = o
        res[name] = out
    return res, hall_items


def posthoc(tag):
    d = dict(np.load(os.path.join(OUT, f"ph_{tag}.npz")))
    names, keys = list(d["names"]), list(d["map_keys"])
    h = d["lab_hall"]
    X = d["X"]
    N = len(X)
    au = np.array([[pm.auroc(d["sc"][:, L, f], h) for f in range(3)] for L in range(len(names))])
    ref = {"hal (mean of D draws)": pm.report(d["hal"], h),
           "x0 spread": pm.report(d["x0sp_map"].reshape(N, -1).astype(np.float32).mean(1), h)}
    # per-layer heatmap
    fig, ax = plt.subplots(figsize=(max(4, 0.12 * len(names) + 2), 3.2) if len(names) > 16 else (6, 3.5))
    im = ax.imshow(au.T, cmap="RdBu_r", vmin=0, vmax=1, aspect="auto")
    ax.set_yticks(range(3))
    ax.set_yticklabels(FEATS)
    if len(names) <= 16:
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([n.replace("middle_block.", "mb.") for n in names], rotation=90, fontsize=7)
        for (r, c), v in np.ndenumerate(au.T):
            ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=6)
    else:
        blocks = [n.split(".")[0][:3] + (n.split(".")[1] if n.split(".")[0] in ("input_blocks", "output_blocks") else "")
                  for n in names]
        tick = [i for i in range(len(names)) if i == 0 or blocks[i] != blocks[i - 1]]
        ax.set_xticks(tick)
        ax.set_xticklabels([blocks[i] for i in tick], rotation=90, fontsize=6)
        ax.set_xlabel("noisy layer (input blocks, middle, output blocks)")
    ax.set_title(f"{tag}: per-layer AUROC, post hoc t=700..840 "
                 f"(hall {int(h.sum())}/{N}; Hal {ref['hal (mean of D draws)']['auroc']:.3f}, "
                 f"x0 spread {ref['x0 spread']['auroc']:.3f})", fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.savefig(os.path.join(FIG, f"ph_{tag}_auroc_layers.png"), dpi=140, bbox_inches="tight")
    plt.close(fig)
    # localisation
    maps = {"x0 spread": d["x0sp_map"]}
    for f in FEATS:
        for j, k in enumerate(keys):
            maps[f"{f}|{k}"] = d[f"map_{f}_{j}"]
    loc, items = localisation(X, h, maps, np.random.default_rng(0))
    # example grid: 6 hallucinated + 3 in-support
    show = [k for k in maps if k == "x0 spread" or k.startswith("emp|") or k.startswith("an_s|")]
    if len(show) > 13:
        show = ["x0 spread"] + [k for k in show if "middle" in k][:8] + [k for k in show if k.startswith("emp|output_blocks.11")][:1]
    rows = [i for i, _, _ in items[:6]] + list(np.where(~h)[0][:3])
    fig, axs = plt.subplots(len(rows), len(show) + 1, figsize=(1.45 * (len(show) + 1), 1.5 * len(rows)))
    for r, i in enumerate(rows):
        axs[r, 0].imshow(X[i], cmap="gray", vmin=0, vmax=255)
        axs[r, 0].set_ylabel("hall" if h[i] else "ok", fontsize=7)
        for c, k in enumerate(show):
            axs[r, c + 1].imshow(up(maps[k][i]), cmap="magma")
            axs[r, c + 1].contour(X[i] > 180, levels=[0.5], colors="cyan", linewidths=0.4)
            if r == 0:
                axs[r, c + 1].set_title(k.replace("middle_block.", "mb.").replace("|", "\n"), fontsize=5.5)
    for a in axs.flat:
        a.set_xticks([])
        a.set_yticks([])
    fig.suptitle(f"{tag}: post-hoc uncertainty maps (cyan = shape outlines)", fontsize=8)
    fig.savefig(os.path.join(FIG, f"ph_{tag}_maps.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    res = {"n": N, "n_hall": int(h.sum()), "ref": ref,
           "layer_auroc": {n: dict(zip(FEATS, map(float, au[L]))) for L, n in enumerate(names)},
           "localisation": loc}
    json.dump(res, open(os.path.join(OUT, f"ph_{tag}_analysis.json"), "w"), indent=1)
    print(f"{tag}: hall {int(h.sum())}/{N}; Hal {ref['hal (mean of D draws)']['auroc']:.3f} x0sp {ref['x0 spread']['auroc']:.3f}")
    order = np.argsort(-np.abs(au - 0.5).max(1))[:12]
    for L in order:
        print(f"  {names[L]:42s} " + " ".join(f"{f} {au[L, i]:.3f}" for i, f in enumerate(FEATS)))
    for k, v in loc.items():
        if k == "x0 spread" or "middle" in k or len(loc) < 40:
            hh, bb = v.get("hall", {}), v.get("base", {})
            print(f"  loc {k:45s} hall top_dup {hh.get('top_dup_frac', np.nan):.3f} (chance {hh.get('top_dup_chance', np.nan):.3f})"
                  f" ratio {hh.get('ratio_dup_other_median', np.nan):.2f} n{hh.get('n_ratio', 0)} share {hh.get('dup_share_top', np.nan):.2f}/{hh.get('dup_share_area', np.nan):.2f} | base top_dup "
                  f"{bb.get('top_dup_frac', np.nan):.3f} (chance {bb.get('top_dup_chance', np.nan):.3f}) ratio "
                  f"{bb.get('ratio_dup_other_median', np.nan):.2f} share {bb.get('dup_share_top', np.nan):.2f}/{bb.get('dup_share_area', np.nan):.2f}")


def traj(tag):
    d = dict(np.load(os.path.join(OUT, f"tr_{tag}.npz")))
    names, keys = list(d["names"]), list(d["map_keys"])
    L = len(names)
    h = d["lab_hall"]
    sc = d["sc"].astype(np.float32)  # N, steps, 3L+1 (t descending)
    ts = d["ts"]
    N = len(h)
    feat = sc[:, :, :3 * L].reshape(N, len(ts), L, 3)
    x0sp = sc[:, :, 3 * L]
    W = d["windows"]
    au = np.full((3, L + 1, len(W)), np.nan)
    for w, (lo, hi) in enumerate(W):
        sel = (ts >= lo) & (ts < hi)
        for f in range(3):
            for l in range(L):
                au[f, l, w] = pm.auroc(feat[:, sel, l, f].mean(1), h)
        au[0, L, w] = pm.auroc(x0sp[:, sel].mean(1), h)
    wl = [f"{lo}-{hi - 1}" for lo, hi in W]
    fig, axs = plt.subplots(1, 3, figsize=(15, 0.25 * L + 2.5))
    for f, ax in enumerate(axs):
        m = au[f] if f == 0 else au[f, :L]
        im = ax.imshow(m, cmap="RdBu_r", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(W)))
        ax.set_xticklabels(wl, rotation=45, fontsize=7)
        lab = names + ["output x0 spread"] if f == 0 else names
        ax.set_yticks(range(len(lab)) if len(lab) <= 20 else [])
        if len(lab) <= 20:
            ax.set_yticklabels([n.replace("middle_block.", "mb.") for n in lab], fontsize=7)
            for (r, c), v in np.ndenumerate(m):
                ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=6)
        ax.set_title(f"{FEATS[f]}", fontsize=9)
        ax.set_xlabel("original t window")
    fig.suptitle(f"{tag}: per-layer AUROC along the sampling trajectory (hall {int(h.sum())}/{N}; "
                 f"trajectory Hal {pm.auroc(d['hal_traj'], h):.3f})", fontsize=9)
    fig.colorbar(im, ax=axs, shrink=0.8)
    fig.savefig(os.path.join(FIG, f"tr_{tag}_auroc_heatmap.png"), dpi=140, bbox_inches="tight")
    plt.close(fig)
    # curves: per layer emp and an_s, hall vs normal medians over t
    fig, axs = plt.subplots(1, 3, figsize=(15, 3.6))
    cm = plt.get_cmap("viridis")
    for f, ax in enumerate(axs):
        for l in range(min(L, 12)):
            ll = l if L <= 12 else int(l * (L - 1) / 11)
            if h.any():
                ax.plot(ts, np.median(feat[h, :, ll, f], 0) / np.median(feat[~h, :, ll, f], 0),
                        color=cm(l / 11), lw=1, label=names[ll].replace("middle_block.", "mb."))
        if f == 2 and h.any():
            ax.plot(ts, np.median(x0sp[h], 0) / np.median(x0sp[~h], 0), "k--", lw=1.5, label="x0 spread")
        ax.axhline(1, color="grey", lw=0.5)
        ax.set_xlabel("t")
        ax.set_title(f"{FEATS[f]}: median hall / median in-support", fontsize=9)
    axs[2].legend(fontsize=6)
    fig.savefig(os.path.join(FIG, f"tr_{tag}_curves.png"), dpi=140, bbox_inches="tight")
    plt.close(fig)
    loc = {}
    for w in range(len(W)):
        maps = {"x0 spread": d[f"map_w{w}_x0sp"]}
        for f in FEATS:
            for j, k in enumerate(keys):
                maps[f"{f}|{k}"] = d[f"map_w{w}_{f}_{j}"]
        loc[wl[w]], _ = localisation(d["X"], h, maps, np.random.default_rng(0))
    res = {"n": int(N), "n_hall": int(h.sum()), "hal_traj": pm.report(d["hal_traj"], h),
           "auroc": au.tolist(), "names": names, "windows": wl, "localisation": loc,
           "labels": {k[4:]: float(d[k].mean()) for k in d if k.startswith("lab_") and d[k].dtype == bool}}
    json.dump(res, open(os.path.join(OUT, f"tr_{tag}_analysis.json"), "w"), indent=1)
    print(f"{tag}: hall {int(h.sum())}/{N}, labels {res['labels']}")
    for w, wn in enumerate(wl):
        if not h.any():
            break
        print(f"  window {wn}: x0sp {au[0, L, w]:.3f} | best layer " +
              " ".join(f"{FEATS[f]} {names[int(np.nanargmax(np.abs(au[f, :L, w] - 0.5)))]} "
                       f"{au[f, int(np.nanargmax(np.abs(au[f, :L, w] - 0.5))), w]:.3f}" for f in range(3)))




def sattr(tag):
    """out/sattr_<tag>.npz from shapes_attr.py: per-group AUROC and localisation of the 64x64 attribution maps."""
    d = dict(np.load(os.path.join(OUT, f"sattr_{tag}.npz")))
    G = list(d["groups"])
    M = d["maps"].astype(np.float32)
    h = d["lab_hall"]
    X = d["X"]
    N = len(X)
    au = {g: pm.auroc(M[i].reshape(N, -1).mean(1), h) for i, g in enumerate(G)}
    loc, items = localisation(X, h, {g: M[i] for i, g in enumerate(G)}, np.random.default_rng(0))
    res = {"n": N, "n_hall": int(h.sum()), "auroc": au, "localisation": loc}
    json.dump(res, open(os.path.join(OUT, f"sattr_{tag}_analysis.json"), "w"), indent=1)
    print(f"{tag}: hall {int(h.sum())}/{N}")
    for g in G:
        hh, bb = loc[g].get("hall", {}), loc[g].get("base", {})
        print(f"  {g:34s} AUROC {au[g]:.3f} | hall share {hh.get('dup_share_top', np.nan):.2f}/{hh.get('dup_share_area', np.nan):.2f}"
              f" ratio {hh.get('ratio_dup_other_median', np.nan):.2f} gt1 {hh.get('frac_dup_gt_other', np.nan):.2f} "
              f"n{hh.get('n_ratio', 0)} top_shape {hh.get('top_shape_frac', np.nan):.2f} | base share "
              f"{bb.get('dup_share_top', np.nan):.2f}/{bb.get('dup_share_area', np.nan):.2f} ratio "
              f"{bb.get('ratio_dup_other_median', np.nan):.2f} gt1 {bb.get('frac_dup_gt_other', np.nan):.2f}")
    show = G if len(G) <= 10 else [g for g in G if g in ("input_blocks.1", "input_blocks.4", "input_blocks.8",
                                                         "middle_block", "output_blocks.3", "output_blocks.7",
                                                         "output_blocks.11", "output_blocks.14", "all")]
    rows = [i for i, _, _ in items[:6]] + list(np.where(~h)[0][:3])
    fig, axs = plt.subplots(len(rows), len(show) + 1, figsize=(1.45 * (len(show) + 1), 1.5 * len(rows)))
    for r, i in enumerate(rows):
        axs[r, 0].imshow(X[i], cmap="gray", vmin=0, vmax=255)
        axs[r, 0].set_ylabel("hall" if h[i] else "ok", fontsize=7)
        for c, g in enumerate(show):
            axs[r, c + 1].imshow(M[G.index(g)][i], cmap="magma")
            axs[r, c + 1].contour(X[i] > 180, levels=[0.5], colors="cyan", linewidths=0.4)
            if r == 0:
                axs[r, c + 1].set_title(g.replace("middle_block.", "mb.").replace("_blocks", ""), fontsize=5.5)
    for a in axs.flat:
        a.set_xticks([])
        a.set_yticks([])
    fig.suptitle(f"{tag}: x0 std when only one layer is noisy (post hoc, t=700..820)", fontsize=8, y=1.0)
    fig.savefig(os.path.join(FIG, f"sattr_{tag}_maps.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


MODES = {"posthoc": posthoc, "traj": traj, "sattr": sattr}


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    MODES[sys.argv[1]](sys.argv[2])

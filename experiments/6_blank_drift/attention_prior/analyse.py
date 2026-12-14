"""Per-generation metrics for the mid_ap_spread arm (mirrored from the A40 server into ap_recursion/mirror/) and the mid_spread
seeds 0-4 at the same generation. g0 is generation 1 in the paper's counting (the model trained on real data).
Metrics: our hallucination label, the authors' logged ratio (lab_paper_code_hall, counts blanks), blank rate,
0/1/2/3/4+ shape-count distribution (sum of lab_px, as blank_mitigation/data/shape_counts.json), TV to training
(0/42/44/14/0 %, computed from train.npz), and the same distribution for the 5000 kept by the spread filter.
Usage: python analyse.py  -> writes metrics.json and prints markdown tables."""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/shapes")
import glob, json, os
import numpy as np
H = layout.workdir("overnight/blank_mitigation/ap_recursion")
R = os.path.abspath(os.path.join(H, "..", "..", ".."))
import sys


def counts(px):
    n = np.minimum(px.sum(1), 4)
    return np.array([np.mean(n == k) for k in range(5)]) * 100


tr_path = os.path.join(H, "train_counts.json")
if not os.path.exists(tr_path):
    import labels
    X = np.load(os.path.join(R, "shapes_study", "data", "train.npz"))["X"]
    json.dump(counts(labels.label(X)["px"]).tolist(), open(tr_path, "w"))
TRAIN = np.array(json.load(open(tr_path)))


def metrics(f, keep=5000):
    S = np.load(f)
    c = counts(S["lab_px"])
    out = dict(hall=100 * S["lab_hall"].mean(), paper=100 * S["lab_paper_code_hall"].mean(),
               blank=100 * S["lab_blank"].mean(), counts=c.tolist(), tv=0.5 * np.abs(c - TRAIN).sum(), n=len(S["X"]))
    if "spread" in S.files and len(S["X"]) > keep:
        idx = np.argsort(S["spread"], kind="stable")[:keep]
        ck = counts(S["lab_px"][idx])
        out.update(kept_counts=ck.tolist(), kept_blank=100 * S["lab_blank"][idx].mean(),
                   kept_hall=100 * S["lab_hall"][idx].mean(), kept_tv=0.5 * np.abs(ck - TRAIN).sum())
    return out


def files_mid_spread(s, g):
    if g == 0:
        return (f"{R}/shapes_study/runs/mid/vnn_mid_s{s}_samples.npz" if s < 3 else
                f"{R}/overnight/seeds5/runs/vnn_mid_s{s}_samples.npz")
    for d in (f"{R}/shapes_study/runs/recursive_mid", f"{R}/overnight/blank_mitigation/data/scylla_npz/recursive_mid"):
        p = f"{d}/mid_spread_s{s}_g{g}_samples.npz"
        if os.path.exists(p):
            return p


res = {"train_counts": TRAIN.tolist(), "mid_ap_spread": {}, "mid_spread": {}}
cache = os.path.join(H, "mid_spread_metrics.json")
if os.path.exists(cache):
    res["mid_spread"] = json.load(open(cache))
else:
    for s in range(5):
        res["mid_spread"][str(s)] = {str(g): metrics(files_mid_spread(s, g)) for g in range(5) if files_mid_spread(s, g)}
    json.dump(res["mid_spread"], open(cache, "w"), indent=1)
for sd in sorted(glob.glob(os.path.join(H, "mirror", "s*"))):
    s = sd.rsplit("s", 1)[1]
    res["mid_ap_spread"][s] = {}
    for g in range(5):
        f = (f"{H}/g0/vnn_mid_ap_s{s}_samples.npz" if g == 0 else f"{sd}/mid_ap_spread_s{s}_g{g}_samples.npz")
        if os.path.exists(f):
            res["mid_ap_spread"][s][str(g)] = metrics(f)
json.dump(res, open(os.path.join(H, "metrics.json"), "w"), indent=1)

fmt = lambda c: "/".join(f"{x:.0f}" for x in c)
print(f"training counts 0/1/2/3/4+: {fmt(TRAIN)}\n")
print("| arm | seed | gen | hall % | authors' ratio % | blank % | 0/1/2/3/4+ % | TV | kept 0/1/2/3/4+ % | kept TV |")
print("|---|---|---|---|---|---|---|---|---|---|")
for g in range(5):
    for arm in ("mid_ap_spread", "mid_spread"):
        for s, d in sorted(res[arm].items()):
            m = d.get(str(g))
            if m:
                k = f"{fmt(m['kept_counts'])} | {m['kept_tv']:.1f}" if "kept_counts" in m else "- | -"
                print(f"| {arm} | {s} | {g + 1} | {m['hall']:.1f} | {m['paper']:.1f} | {m['blank']:.1f} | "
                      f"{fmt(m['counts'])} | {m['tv']:.1f} | {k} |")

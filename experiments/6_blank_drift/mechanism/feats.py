"""Per arm/seed/generation: presence of each shape type (pixel counter columns), and kept-vs-dropped image features."""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/shapes")
import json, numpy as np, sys
from collect import kept_idx
d = json.load(open("stats.json"))
import labels
T = np.load(layout.RESULTS + "/shapes_study/data/train.npz")["X"]
LT = labels.label(T)
print("train presence tri/sq/pent", (LT["px"] > 0).mean(0).round(3), "count>=1 per type mean", LT["px"].mean(0).round(3))
out = {}
for k, gens in d["arms"].items():
    if len(gens) < 2: continue
    filt = k.split("_")[1]; s = int(k.rsplit("_s", 1)[1])
    rec = []
    for g, r in enumerate(gens):
        S = np.load(r["path"]); X = S["X"].astype(np.float32); n = len(X)
        idx = kept_idx(S, filt, s, g); m = np.zeros(n, bool); m[idx] = True
        px = np.where(S["lab_blank"][:, None], 0, S["lab_px"])
        pres = (px > 0).mean(0)
        hi = (X > 180).reshape(n, -1).sum(1); nn = np.maximum(px.sum(1), 1)
        gray = ((X > 40) & (X <= 180)).reshape(n, -1).sum(1)
        bg = np.median(X.reshape(n, -1), 1)
        f = dict(pres=pres.round(3).tolist(), kept_pres=(px[m] > 0).mean(0).round(3).tolist(),
                 size_kept=float((hi / nn)[m].mean()), size_drop=float((hi / nn)[~m].mean()),
                 gray_kept=float(gray[m].mean()), gray_drop=float(gray[~m].mean()), bg=float(bg.mean()))
        rec.append(f)
    out[k] = rec
    print(k)
    for g, f in enumerate(rec):
        print(f"  g{g} presence {f['pres']} kept {f['kept_pres']} | px/shape kept {f['size_kept']:.0f} drop {f['size_drop']:.0f} | gray kept {f['gray_kept']:.0f} drop {f['gray_drop']:.0f} | bg {f['bg']:.1f}")
json.dump(out, open("feats.json", "w"), indent=1)

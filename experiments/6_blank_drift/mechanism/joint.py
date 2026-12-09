"""Do the models keep the training set's joint constraint (every image has >= 1 shape, types negatively correlated)?
Compare the blank rate with the independence prediction prod(1 - p_i) and the mean pairwise phi of type presence."""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/shapes")
import json, numpy as np
d = json.load(open("stats.json"))
import sys
import labels

def joint(px, blank):
    P = np.where(blank[:, None], 0, px) > 0
    p = P.mean(0); ind = np.prod(1 - p)
    phi = np.mean([np.corrcoef(P[:, i], P[:, j])[0, 1] for i, j in ((0, 1), (0, 2), (1, 2))])
    return dict(p=p.round(3).tolist(), blank=float(blank.mean()), indep=float(ind), phi=float(phi))

T = np.load(layout.RESULTS + "/shapes_study/data/train.npz")["X"]; L = labels.label(T)
out = {"train": joint(L["px"], L["blank"])}
print("train", out["train"])
for k, gens in d["arms"].items():
    if len(gens) < 2 and not k.startswith("det_spread"): continue
    rec = []
    for r in gens:
        S = np.load(r["path"]); rec.append(joint(S["lab_px"], S["lab_blank"]))
    out[k] = rec
    print(f"{k:16s} blank/indep: " + "  ".join(f"{100*x['blank']:.1f}/{100*x['indep']:.1f}" for x in rec) + " | phi " + " ".join(f"{x['phi']:+.2f}" for x in rec))
json.dump(out, open("joint.json", "w"), indent=1)

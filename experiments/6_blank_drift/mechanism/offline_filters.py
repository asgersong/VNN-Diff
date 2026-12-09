"""Offline: what would alternative selection rules keep from the SAME generated sets?
  base      the arm's rule (lowest 5000 scores)
  noblank   drop images with no foreground pixel > 180, then lowest scores
  fgmatch   label-free stratified selection: 10 bins of foreground area (pixels > 180) at the training set's deciles,
            quota per bin = 5000 x training share, lowest score inside each bin, shortfall filled by lowest score overall
Reports kept mean shapes, blank %, hallucination %, 3+ share, and shift against the generated set."""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import json, numpy as np
from collect import kept_idx
R = layout.RESULTS
d = json.load(open("stats.json"))
T = np.load(f"{R}/shapes_study/data/train.npz")["X"]
fgT = (T > 180).reshape(len(T), -1).sum(1)
edges = np.unique(np.quantile(fgT, np.linspace(0, 1, 11)))
edges[0], edges[-1] = -1, 1e9
shareT = np.histogram(fgT, edges)[0] / len(fgT)

def fgmatch(sc, fg, keep=5000):
    b = np.clip(np.searchsorted(edges, fg, side="right") - 1, 0, len(shareT) - 1)
    chosen = []
    for k, sh in enumerate(shareT):
        ids = np.where(b == k)[0]; q = int(round(keep * sh))
        chosen += list(ids[np.argsort(sc[ids], kind="stable")[:q]])
    chosen = np.array(chosen[:keep])
    if len(chosen) < keep:
        rest = np.setdiff1d(np.arange(len(sc)), chosen)
        chosen = np.concatenate([chosen, rest[np.argsort(sc[rest], kind="stable")[:keep - len(chosen)]]])
    return chosen

out = {}
for k, gens in d["arms"].items():
    filt = k.split("_")[1]
    if filt == "random" or len(gens) < 2: continue
    s = int(k.rsplit("_s", 1)[1]); out[k] = []
    for g, r in enumerate(gens):
        S = np.load(r["path"]); X = S["X"]; sc = S[filt].astype(float)
        n = np.where(S["lab_blank"], 0, S["lab_px"].sum(1)); fg = (X > 180).reshape(len(X), -1).sum(1)
        hall, blank = S["lab_hall"], S["lab_blank"]
        rules = {"base": kept_idx(S, filt, s, g)}
        nb = np.where(fg > 0)[0]; rules["noblank"] = nb[np.argsort(sc[nb], kind="stable")[:5000]]
        rules["fgmatch"] = fgmatch(sc, fg)
        row = {"gen": dict(mean=float(n.mean()), blank=float(blank.mean()), hall=float(hall.mean()))}
        for nm, idx in rules.items():
            row[nm] = dict(mean=float(n[idx].mean()), blank=float(blank[idx].mean()), hall=float(hall[idx].mean()),
                           three=float((n[idx] >= 3).mean()), n=len(idx))
        out[k].append(row)
json.dump(out, open("offline_filters.json", "w"), indent=1)
print(f"train mean {d['train']['mean']:.3f}")
for fam in ["det_hal", "mid_hal", "mid_spread"]:
    rows = [r for k, v in out.items() if k.startswith(fam) for r in v]
    def avg(rule, key): return np.mean([r[rule][key] - r["gen"][key] for r in rows])
    def lv(rule, key): return np.mean([r[rule][key] for r in rows])
    print(fam, len(rows), "  ".join(f"{rule}: dmean {avg(rule,'mean'):+.3f} dblank {100*avg(rule,'blank'):+.2f}pt hall {100*lv(rule,'hall'):.2f}% (gen {100*lv('gen','hall'):.2f}%)" for rule in ["base", "noblank", "fgmatch"]))

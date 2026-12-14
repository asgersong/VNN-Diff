"""Per-generation summary of the Shapes recursion with the reference last-step term (`disc_spread_s<seed>`, RESULTS
D2 and H2). Reads runs/disc_spread_s<seed>_g<k>.json and _samples.npz (k = 0..4 are generations 1..5; generation 1
is the vnn_disc run, samples in g0/). Writes rec_disc_summary.json and prints a table.
Usage: python summarise_rd.py"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import json, os
import numpy as np

HERE = layout.workdir("loss_audit/rec_disc")
TRAIN_MIX = np.array([0, 42, 44, 14, 0.0])
out = {}
for seed in range(5):
    arm = f"disc_spread_s{seed}"
    for k in range(0, 5):
        js = f"{HERE}/runs/{arm}_g{k}.json"
        npz = f"{HERE}/g0/vnn_disc_s{seed}_samples.npz" if k == 0 else js[:-5] + "_samples.npz"
        if not (os.path.exists(js) and os.path.exists(npz)):
            continue
        d = json.load(open(js)); L = d["labels"]; S = np.load(npz)
        n = S["lab_px"].sum(1); c = np.bincount(np.clip(n, 0, 4), minlength=5) / len(n) * 100
        y = S["lab_hall"].astype(bool); sp = S["spread"].astype(float); h = S["hal"].astype(float)
        from scipy.stats import rankdata
        au = lambda s_: (rankdata(s_)[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (len(y) - y.sum()))
        out.setdefault(seed, {})[k + 1] = dict(
            hall=100 * float(y.mean()), blank=100 * float(S["lab_blank"].mean()), ratio=100 * float(S["lab_paper_code_hall"].mean()),
            tv=float(0.5 * np.abs(c - TRAIN_MIX).sum()), counts=[round(float(x), 1) for x in c], spread_auroc=float(au(sp)), hal_auroc=float(au(h)),
            spread_in=float(sp[~y].mean()), json_hall=100 * L["hall"],
            kept_hall=100 * d["kept"]["hall_rate"] if "kept" in d else None, kept_blank=100 * d["kept"]["blank"] if "kept" in d else None)
json.dump(out, open(f"{HERE}/rec_disc_summary.json", "w"), indent=1)
for seed, g in out.items():
    print("seed", seed)
    for k, d in sorted(g.items()):
        print(f"  gen {k}: {d['hall']:.1f} / {d['blank']:.1f} / {d['ratio']:.1f} / {d['tv']:.0f} | counts {d['counts']} | spread AUROC {d['spread_auroc']:.3f} "
              f"Hal AUROC {d['hal_auroc']:.3f} | in-support spread {d['spread_in']:.2e} | json hall {d['json_hall']:.2f}")
g5 = [g[5] for g in out.values() if 5 in g]
if g5:
    for key in ("hall", "ratio", "blank", "tv"):
        v = [d[key] for d in g5]; print(key, "gen 5:", np.round(v, 1), "mean %.1f sd %.1f n %d" % (np.mean(v), np.std(v, ddof=1) if len(v) > 1 else 0, len(v)))

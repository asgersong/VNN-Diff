"""Per-generation summary of the replicates of the original VNN spread recursion arm on the 1080 Ti server (ledger D2, E3):
spread_s<seed>_rc against the original mid_spread_s<seed>. Reads runs/<arm>/<arm>_g<k>.json and _samples.npz
(k = 1..4 are generations 2..5) and the originals from recursion_tables.json. Writes rep_cerb_summary.json.
Usage: python summarise_rc.py"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import json, os
import numpy as np

HERE = layout.workdir("overnight/blank_mitigation/rep_cerb")
TRAIN_MIX = np.array([0, 42, 44, 14, 0.0])
ORIG = json.load(open(os.path.join(layout.workdir("tables"), "recursion_tables.json")))["shapes"]["mid_spread"]
out = {}
for seed in (0, 1, 2):
    arm = f"spread_s{seed}_rc"
    for k in range(1, 5):
        js = f"{HERE}/runs/{arm}/{arm}_g{k}.json"
        if not os.path.exists(js):
            continue
        d = json.load(open(js)); L = d["labels"]; S = np.load(js[:-5] + "_samples.npz")
        n = S["lab_px"].sum(1); c = np.bincount(np.clip(n, 0, 4), minlength=5) / len(n) * 100
        o = ORIG[str(seed)][str(k)]
        out.setdefault(arm, {})[k + 1] = dict(
            hall=100 * L["hall"], blank=100 * L["blank"], ratio=100 * L["paper_code_hall"], tv=float(0.5 * np.abs(c - TRAIN_MIX).sum()),
            counts=[round(float(x), 1) for x in c], spread_auroc=d["scores"]["spread"]["auroc"], hal_auroc=d["scores"]["hal"]["auroc"],
            kept_hall=100 * d["kept"]["hall_rate"], kept_blank=100 * d["kept"]["blank"],
            orig=dict(hall=o["hall"], blank=o["blank"], ratio=o["ratio"], tv=o.get("tv")))
json.dump(out, open(f"{HERE}/rep_cerb_summary.json", "w"), indent=1)
for arm, g in out.items():
    print(arm, "(hall / blank / authors' ratio / count TV)")
    for k, d in sorted(g.items()):
        o = d["orig"]
        print(f"  gen {k}: replicate {d['hall']:.1f} / {d['blank']:.1f} / {d['ratio']:.1f} / {d['tv']:.0f} | original {o['hall']:.1f} / {o['blank']:.1f} / {o['ratio']:.1f} / {o['tv']:.0f}"
              f" | counts {d['counts']} | spread AUROC {d['spread_auroc']:.3f} Hal AUROC {d['hal_auroc']:.3f} | kept hall {d['kept_hall']:.1f} blank {d['kept_blank']:.1f}")

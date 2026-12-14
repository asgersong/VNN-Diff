"""Per-generation summary of the TF32-off recursion reruns (ledger E3, E4). Reads runs/<arm>/<arm>_g<k>.json and
_samples.npz (k = 1..4 are generations 2..5 of the tables). Writes notf32_summary.json and prints a table.
Usage: python summarise_nt.py"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import glob, json, os
import numpy as np

HERE = layout.workdir("overnight/blank_mitigation/notf32")
TRAIN_MIX = np.array([0, 42, 44, 14, 0.0])
out = {}
for arm in ("spread_s3_nt", "reject_blank_s3_nt", "reject_blank_s0_nt", "reject_blank_s2_nt"):
    for k in range(1, 5):
        js = f"{HERE}/runs/{arm}/{arm}_g{k}.json"
        if not os.path.exists(js):
            continue
        d = json.load(open(js)); L = d["labels"]; S = np.load(js[:-5] + "_samples.npz")
        n = S["lab_px"].sum(1); c = np.bincount(np.clip(n, 0, 4), minlength=5) / len(n) * 100
        y = S["lab_hall"].astype(bool); sp = S["spread"].astype(float)
        out.setdefault(arm, {})[k + 1] = dict(
            hall=100 * L["hall"], blank=100 * L["blank"], ratio=100 * L["paper_code_hall"], tv=0.5 * np.abs(c - TRAIN_MIX).sum(),
            counts=[round(float(x), 1) for x in c], spread_auroc=d["scores"]["spread"]["auroc"], hal_auroc=d["scores"]["hal"]["auroc"],
            spread_in=float(sp[~y].mean()), spread_blank=float(sp[S["lab_blank"].astype(bool)].mean()) if S["lab_blank"].any() else None,
            kept_hall=100 * d["kept"]["hall_rate"], kept_blank=100 * d["kept"]["blank"], rule=d["kept"]["filter"])
json.dump(out, open(f"{HERE}/notf32_summary.json", "w"), indent=1)
for arm, g in out.items():
    print(arm)
    for k, d in sorted(g.items()):
        sb = "n/a" if d["spread_blank"] is None else f"{d['spread_blank']:.2e}"
        print(f"  gen {k}: {d['hall']:.1f} / {d['blank']:.1f} / {d['ratio']:.1f} / {d['tv']:.0f} | counts {d['counts']} | spread AUROC {d['spread_auroc']:.3f} "
              f"Hal AUROC {d['hal_auroc']:.3f} | in-support spread {d['spread_in']:.2e} blank spread {sb} | kept hall {d['kept_hall']:.1f} blank {d['kept_blank']:.1f}")

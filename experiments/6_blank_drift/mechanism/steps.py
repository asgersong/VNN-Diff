"""Decompose each generation's change in shape count / blank rate into a selection step (kept_g - gen_g)
and a model step (gen_{g+1} - kept_g). Reads stats.json. Prints tables and writes steps.json."""
import json, numpy as np
d = json.load(open("stats.json"))
mT = d["train"]["mean"]
fam = {}
rows = []
for k, gens in d["arms"].items():
    if len(gens) < 2: continue
    arm = k.rsplit("_s", 1)[0]
    # generation-1 step from the real data
    rows.append(dict(arm=arm, key=k, g=-1, sel_mean=0.0, model_mean=gens[0]["gen_mean"] - mT, sel_blank=0.0,
                     model_blank=gens[0]["blank"], kept_blank=0.0, kept_mean=mT, next_blank=gens[0]["blank"]))
    for g in range(len(gens) - 1):
        a, b = gens[g], gens[g + 1]
        rows.append(dict(arm=arm, key=k, g=g, sel_mean=a["kept_mean"] - a["gen_mean"], model_mean=b["gen_mean"] - a["kept_mean"],
                         sel_blank=a["kept_blank"] - a["blank"], model_blank=b["blank"] - a["kept_blank"],
                         kept_blank=a["kept_blank"], kept_mean=a["kept_mean"], next_blank=b["blank"], next_mean=b["gen_mean"]))
json.dump(rows, open("steps.json", "w"), indent=1)
print(f"{'arm':12s} {'n':>3s} {'sel dmean':>12s} {'model dmean':>14s} {'sel dblank%':>12s} {'model dblank%':>14s}  (mean +- se over seed x generation steps g>=0)")
for arm in ["det_random", "det_hal", "mid_random", "mid_hal", "mid_spread"]:
    r = [x for x in rows if x["arm"] == arm and x["g"] >= 0]
    def ms(key, s=1):
        v = np.array([x[key] for x in r]) * s
        return f"{v.mean():+.3f}+-{v.std(ddof=1) / np.sqrt(len(v)):.3f}"
    print(f"{arm:12s} {len(r):3d} {ms('sel_mean'):>12s} {ms('model_mean'):>14s} {ms('sel_blank', 100):>12s} {ms('model_blank', 100):>14s}")
print("\ngeneration-1 model step (gen-1 mean - train mean), blank%:")
for arm in ["det_random", "mid_random"]:
    pass
for k in sorted({x["key"] for x in rows}):
    pass

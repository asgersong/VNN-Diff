"""Tables from offline.json: mean over sets of each kept-set metric, per (set group, base score, rule).
Retention r_c = kept share / generated share of true-count bin c (0, 1, 2, 3+): the per-generation multiplier the
selection applies to that bin. Usage: python summarise.py [group]"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = layout.workdir("overnight/blank_mitigation/selection")
D = json.load(open(f"{HERE}/offline.json"))
rows = D["rows"]
GROUPS = {
    "vnn_all": lambda r: r["arm"].startswith(("vnn_mid", "mid_")) and r["arm"] != "vnn_mid_ap",
    "vnn_gen1": lambda r: r["arm"] == "vnn_mid",
    "mid_spread_g2-5": lambda r: r["arm"] == "mid_spread",
    "vnn_ap_gen1": lambda r: r["arm"] == "vnn_mid_ap",
    "det_all": lambda r: r["arm"].startswith("det"),
}


def h4(h):
    return np.array([h[0], h[1], h[2], h[3] + h[4]])


def table(group, base):
    acc = defaultdict(list)
    for r in rows:
        if GROUPS[group](r) and r["base"] == base:
            acc[r["rule"]].append(r)
    if not acc:
        return
    n = len(next(iter(acc.values())))
    print(f"\n## {group}, base={base}, {n} sets (means; %)")
    print("| rule | hall | paper ratio | blank | TV | hall removed | 0 | 1 | 2 | 3+ | r0 | r1 | r2 | r3+ |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    g = acc["base"]
    gm = lambda k: 100 * np.mean([x["generated"][k] for x in g])
    gh = np.mean([h4(x["generated"]["hist"]) for x in g], 0)
    print(f"| (generated) | {gm('hall'):.2f} | {gm('paper'):.2f} | {gm('blank'):.2f} | {gm('tv'):.1f} | - | "
          + " | ".join(f"{100 * v:.1f}" for v in gh) + " | | | | |")
    for rule, rs in acc.items():
        m = lambda k: 100 * np.mean([x[k] for x in rs])
        kh = np.mean([h4(x["hist"]) for x in rs], 0)
        # retention per bin, pooled (sum kept / sum generated)
        kg = np.sum([h4(x["hist"]) for x in rs], 0) * 5000
        gg = np.sum([h4(x["generated"]["hist"]) for x in rs], 0) * 5500
        ret = np.where(gg > 0, kg / np.maximum(gg, 1e-9), np.nan)
        print(f"| {rule} | {m('hall'):.2f} | {m('paper'):.2f} | {m('blank'):.2f} | {m('tv'):.1f} | {m('removed'):.1f} | "
              + " | ".join(f"{100 * v:.1f}" for v in kh) + " | " + " | ".join(f"{v:.2f}" for v in ret) + " |")


if __name__ == "__main__":
    for grp in (sys.argv[1:] or GROUPS):
        for base in ("spread", "hal"):
            table(grp, base)

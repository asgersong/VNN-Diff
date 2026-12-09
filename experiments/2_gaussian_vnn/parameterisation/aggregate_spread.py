"""Summarize results/e_onepass/vnn/spread/*.json: AUROC (hallucination vs in-support)
per score, mean ± std over (model seed x sampling seed)."""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

D = os.path.join(layout.workdir("param_study"), "results/e_onepass/vnn/spread")
KEYS = ["eps_spread|t<8", "eps_spread|8-50", "eps_spread|50-200", "eps_spread|all", "x0_spread|t<8",
        "x0_spread|8-50", "v_spread|t<8", "v_mean|t<8", "v_mean|all", "aithal_x0|t<8"]

G = defaultdict(list)
for f in sorted(glob.glob(os.path.join(D, "*.json"))):
    G[re.sub(r"_s\d+\.json$", "", os.path.basename(f))].append(json.load(open(f)))
for g, rs in G.items():
    runs = [r for x in rs for r in x["runs"].values()]
    nh = [r["n_hall"] for r in runs]
    print(f"\n### {g}  ({len(rs)} models x 2 sampling seeds, n=20000 each; hallucinations per run: "
          f"{np.mean(nh):.0f} ± {np.std(nh):.0f}, rate {100*np.mean([r['hall_rate'] for r in runs]):.2f}%)\n")
    print("| score | AUROC | mean (hall) / mean (in-support) |")
    print("|---|---|---|")
    for k in KEYS:
        if k not in runs[0]["scores"]:
            continue
        a = [r["scores"][k]["auroc"] for r in runs]
        rat = [r["scores"][k]["mean_hall"] / r["scores"][k]["mean_in"] for r in runs
               if r["scores"][k]["mean_hall"] is not None and r["scores"][k]["mean_in"] not in (0,)]
        print(f"| {k} | {np.mean(a):.3f} ± {np.std(a):.3f} | {np.mean(rat):.2f} |")

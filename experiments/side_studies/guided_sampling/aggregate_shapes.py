"""Aggregate SIMPLE SHAPES arms over seeds. Usage: python aggregate_shapes.py <glob> <out stem>"""
import glob
import json
import sys

import numpy as np

pat, stem = sys.argv[1], sys.argv[2]
runs = [json.load(open(f)) for f in sorted(glob.glob(pat))]
runs = [r for r in runs if any(a.startswith("mask_random") or a.startswith("restart_random") for a in r["arms"])] or runs
K = ["hall", "blank", "unknown", "count_tv", "combo_tv", "combo_entropy", "pair_l2", "nfe"]
arms = [a for a in runs[0]["arms"] if all(a in r["arms"] for r in runs)]
lines = [f"### {stem} ({len(runs)} seeds, N = {runs[0]['N']} each)\n",
         "| arm | hall % | blank % | unknown % | count TV | combo TV | combo entropy | pair L2 | NFE/image | flagged (of them halluc.) | halluc. left among flagged |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
agg = {}
for a in arms:
    v = {k: np.array([r["arms"][a][k] for r in runs]) for k in K}
    agg[a] = {k: (float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else 0.0) for k, x in v.items()}
    fl = [(r["arms"][a].get("n_flag"), r["arms"][a].get("n_flag_hall"), r["arms"][a].get("flag_hall_after")) for r in runs]
    fls = "" if fl[0][0] is None else f"{sum(f[0] for f in fl)} ({sum(f[1] for f in fl)})"
    fla = "" if fl[0][2] is None else f"{sum(f[2] for f in fl)}"
    m = agg[a]
    lines.append(f"| {a} | {m['hall'][0]:.2f} ± {m['hall'][1]:.2f} | {m['blank'][0]:.2f} ± {m['blank'][1]:.2f} | "
                 f"{m['unknown'][0]:.2f} | {m['count_tv'][0]:.3f} | {m['combo_tv'][0]:.3f} | {m['combo_entropy'][0]:.3f} | "
                 f"{m['pair_l2'][0]:.4f} | {m['nfe'][0]:.0f} | {fls} | {fla} |")
au = [r.get("auroc", {}) for r in runs]
lines.append("\nAUROC of the post-hoc scores on the plain run: " + ", ".join(
    f"{k} {np.mean([x[k] for x in au]):.3f} ± {np.std([x[k] for x in au], ddof=1) if len(au) > 1 else 0:.3f}" for k in au[0]))
txt = "\n".join(lines)
open(f"out/{stem}_table.md", "w").write(txt)
json.dump(agg, open(f"out/{stem}_agg.json", "w"), indent=1)
print(txt)

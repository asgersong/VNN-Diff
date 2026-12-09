"""Print markdown tables (mean ± std over seeds) for results/e_onepass."""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

OUT = os.path.join(layout.workdir("param_study"), "results/e_onepass")


def ms(vals, fmt="{:.3f}"):
    v = np.array([x for x in vals if x is not None], dtype=float)
    if len(v) == 0:
        return "-"
    return (fmt + " ± " + fmt).format(v.mean(), v.std())


def load():
    groups = defaultdict(list)
    for jp in sorted(glob.glob(os.path.join(OUT, "*_s[0-9].json")) + glob.glob(os.path.join(OUT, "vnn", "*_s[0-9].json"))):
        rec = json.load(open(jp))
        cp = jp[:-5] + "_calib.json"
        if os.path.exists(cp):
            rec["evals"][-1]["calib"] = json.load(open(cp))["calib"]
        groups[re.sub(r"_s\d+$", "", rec["config"]["name"])].append(rec)
    return groups


def main():
    G = load()
    print("## Sample metrics\n")
    print("| config | n | epoch | modes /8 | in6 % | mean_dist | kld |")
    print("|---|---|---|---|---|---|---|")
    for g, recs in G.items():
        for ep in recs[0]["config"]["evals"]:
            rows = [e for r in recs for e in r["evals"] if e["epoch"] == ep]
            if not rows:
                continue
            m = [e["metrics"] for e in rows]
            print(f"| {g} | {len(rows)} | {ep} | {ms([x['modes_covered'] for x in m], '{:.1f}')} | "
                  f"{ms([100*x['in6'] for x in m], '{:.2f}')} | {ms([x['mean_dist'] for x in m], '{:.4f}')} | "
                  f"{ms([x['kld'] for x in m])} |")
            mp = [e["metrics_meanpass"] for e in rows if "metrics_meanpass" in e]
            if mp:
                print(f"| {g} (means-only sampling) | {len(mp)} | {ep} | {ms([x['modes_covered'] for x in mp], '{:.1f}')} | "
                      f"{ms([100*x['in6'] for x in mp], '{:.2f}')} | {ms([x['mean_dist'] for x in mp], '{:.4f}')} | "
                      f"{ms([x['kld'] for x in mp])} |")
    print("\n## Training var_ratio (loss_curve, mean of last 10 logged epochs) and losses at end\n")
    print("| config | var_ratio @300 | var_ratio @1000 | var_ratio @end | mse @end | vb @end |")
    print("|---|---|---|---|---|---|")
    for g, recs in G.items():
        def at(r, ep):
            c = [x for x in r["loss_curve"] if x["epoch"] <= ep][-10:]
            return np.mean([x["var_ratio"] for x in c]) if c else None
        end = [r["loss_curve"][-10:] for r in recs]
        print(f"| {g} | {ms([at(r, 300) for r in recs])} | {ms([at(r, 1000) for r in recs])} | "
              f"{ms([np.mean([x['var_ratio'] for x in c]) for c in end])} | "
              f"{ms([np.mean([x['mse'] for x in c]) for c in end], '{:.4f}')} | "
              f"{ms([np.mean([x['vb'] for x in c]) for c in end], '{:.4f}')} |")
    print("\n## Eval-time calibration at final epoch: model_ratio / oracle_ratio, z2\n")
    buckets = None
    for g, recs in G.items():
        cals = [r["evals"][-1].get("calib") for r in recs if r["evals"] and r["evals"][-1]["epoch"] == 3000]
        cals = [c for c in cals if c]
        if not cals:
            continue
        if buckets is None:
            buckets = list(cals[0])
            print("| config | quantity | " + " | ".join(f"t {b}" for b in buckets) + " |")
            print("|---|---|" + "---|" * len(buckets))
        for q, fmt in (("model_ratio", "{:.2f}"), ("oracle_ratio", "{:.2f}"), ("z2", "{:.2f}")):
            print(f"| {g} | {q} | " + " | ".join(ms([c[b][q] for c in cals], fmt) for b in buckets) + " |")
        cm = [r["evals"][-1].get("calib_meanpass") for r in recs if r["evals"]]
        cm = [c for c in cm if c]
        if cm:
            for q, fmt in (("model_ratio", "{:.2f}"), ("z2", "{:.2f}")):
                print(f"| {g} (means-only) | {q} | " + " | ".join(ms([c[b][q] for c in cm], fmt) for b in buckets) + " |")
    print("\n## eps_err (implied-eps MSE) at final epoch\n")
    bk = None
    for g, recs in G.items():
        es = [r["evals"][-1]["eps_err"] for r in recs if r["evals"] and r["evals"][-1]["epoch"] == 3000]
        if not es:
            continue
        if bk is None:
            bk = list(es[0])
            print("| config | " + " | ".join(bk) + " |")
            print("|---|" + "---|" * len(bk))
        print(f"| {g} | " + " | ".join(ms([e[b] for e in es], "{:.4f}") for b in bk) + " |")


if __name__ == "__main__":
    main()

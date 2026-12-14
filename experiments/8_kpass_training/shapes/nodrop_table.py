"""Table of the K-mean runs without dropout, knd<K>_s<seed> for K = 1, 3, 8 (ledger C10, bullet "Without dropout"),
next to the runs with the authors' dropout of 0.1 from ../kseries/kseries_table.json (kmean1, kmean3, kmean8 and the
one-pass runs with the ordinary script, vnn_midap). All on A40s with TF32 off. Bootstrap intervals over the 5,500
samples of a run (rng seed 0, 2,000 resamples), as in kseries_table.py.
Usage: python nodrop_table.py [seeds, default 0,1,2]      (writes nodrop_table.md and nodrop_table.json)"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import json
import os
import sys

import numpy as np
from scipy.stats import rankdata

HERE = layout.workdir("overnight/ktrain/nodrop")
SEEDS = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "0,1,2").split(",")]
REF = json.load(open(f"{HERE}/../kseries/kseries_table.json"))


def auroc(s, y):
    r = rankdata(s); n1 = y.sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def boot(cols, y, f):
    rng = np.random.default_rng(0); n = len(y); B = []
    for _ in range(2000):
        i = rng.integers(0, n, n)
        B.append(f(*[c[i] for c in cols], y[i]))
    return float(np.percentile(B, 2.5)), float(np.percentile(B, 97.5))


out, rows = [], []
for K in (1, 3, 8):
    for seed in SEEDS:
        name = f"knd{K}_s{seed}"; pre = f"{HERE}/runs/{name}"
        if not (os.path.exists(pre + ".json") and os.path.exists(pre + "_samples.npz")):
            rows.append(f"| {K} | `{name}` | not finished | | | | | | | | | |")
            continue
        d = json.load(open(pre + ".json")); S = np.load(pre + "_samples.npz"); L = d["labels"]; c = d["loss_curve"][-1]
        assert d["config"]["dropout"] == 0.0 and d["config"]["train_K"] == K
        y = S["lab_hall"].astype(bool); h = S["hal"].astype(np.float64); sp = S["spread"].astype(np.float64)
        a = auroc(h, y); sa = auroc(sp, y); slo, shi = boot([sp], y, auroc)
        dlo, dhi = boot([sp, h], y, lambda s_, h_, y_: auroc(s_, y_) - auroc(h_, y_))
        ef = f"{HERE}/eval/{name}.json"; E = json.load(open(ef)) if os.path.exists(ef) else None
        r = dict(run=name, family=f"knd{K}", K=K, seed=seed, hall=100 * L["hall"], blank=100 * L["blank"], n_hall=int(y.sum()),
                 heldout=E["val"]["mse_of_mean"] if E else None, heldout_var=E["val"]["spread"] if E else None,
                 train_mse=c.get("mse"), train_mse_last10=float(np.mean([e["mse"] for e in d["loss_curve"][-10:]])),
                 trunk_std=c["trunk_std"], hal_auroc=float(a), spread_auroc=float(sa), spread_ci=[slo, shi],
                 diff=float(sa - a), diff_ci=[dlo, dhi], spread_support=float(sp[~y].mean()), ratio=float(sp[y].mean() / sp[~y].mean()),
                 train_h=d["train_s"] / 3600, peak_gb=d.get("peak_mem_gb"))
        out.append(r)
        ho = f"{r['heldout']:.5f}" if E else "pending"; hv = f"{r['heldout_var']:.1e}" if E else "pending"
        rows.append(f"| {K} | `{name}` | {r['hall']:.2f} ({r['n_hall']}) | {r['blank']:.2f} | {ho} | {r['trunk_std']:.4f} | {hv} | "
                    f"{r['spread_support']:.1e} | {a:.3f} | {sa:.3f} [{slo:.3f}, {shi:.3f}] | {sa - a:+.3f} [{dlo:+.3f}, {dhi:+.3f}] | "
                    f"{r['train_h']:.2f} h, {r['peak_gb']:.1f} GB |")

summ = []
ms = lambda v: f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}" if len(v) > 1 else (f"{v[0]:.3f}" if v else "")
for K, fams in ((1, ("vnn_midap", "kmean1")), (3, ("kmean3",)), (8, ("kmean8",))):
    ref = [r for r in REF if r["family"] in fams and r.get("spread_auroc")]
    nd = [r for r in out if r["K"] == K]
    for lab, g in ((f"{K}, dropout 0.1", ref), (f"{K}, no dropout", nd)):
        if not g:
            summ.append(f"| {lab} | 0 | | | | | | |"); continue
        ho = [r["heldout"] for r in g if r["heldout"] is not None]
        summ.append(f"| {lab} | {len(g)} | {np.mean([r['hall'] for r in g]):.1f} | {np.mean([r['blank'] for r in g]):.1f} | "
                    f"{('%.5f' % np.mean(ho) if ho else 'pending')} | {np.mean([r['hal_auroc'] for r in g]):.3f} | "
                    f"{', '.join('%.3f' % r['spread_auroc'] for r in g)} | {ms([r['spread_auroc'] for r in g])} |")
md = ["| K in training | run | hall % (n) | blank % | held-out error | mean noise scale | held-out variance across passes | spread score in support | "
      "Hal AUROC | spread AUROC [95%] | spread − Hal [95%] | training |", "|---|---|---|---|---|---|---|---|---|---|---|---|"] + rows + [
      "", "| K in training, dropout | runs | hall % | blank % | held-out error | Hal AUROC | spread AUROC by run | spread AUROC, mean ± sd |",
      "|---|---|---|---|---|---|---|---|"] + summ
open(f"{HERE}/nodrop_table.md", "w").write("\n".join(md) + "\n")
json.dump(out, open(f"{HERE}/nodrop_table.json", "w"), indent=1)
print("\n".join(md))

"""Table over the number of training passes K for the K-mean loss on the bottleneck VNN (ledger C10).

Rows: kmean<K>_s<seed> for K = 1, 2, 3 (kseries/runs), kmean8_s<seed> (kmean/runs) and, as the one-pass reference
trained with the ordinary script and the attention prior on, vnn_midap_s<seed> (loss_audit/runs). All on A40s
with TF32 off. Bootstrap intervals over the 5,500 samples of a run (rng seed 0, 2,000 resamples).
Usage: python kseries_table.py [seeds, default 0,1,2,3,4]      (writes kseries_table.md and kseries_table.json)"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import json
import os
import sys

import numpy as np
from scipy.stats import rankdata

HERE = layout.workdir("overnight/ktrain/kseries")
RES = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
FAMS = [("vnn_midap", "1, ordinary script", f"{RES}/loss_audit/runs", f"{RES}/loss_audit/eval"),
        ("kmean1", "1", f"{HERE}/runs", f"{HERE}/eval"), ("kmean2", "2", f"{HERE}/runs", f"{HERE}/eval"),
        ("kmean3", "3", f"{HERE}/runs", f"{HERE}/eval"), ("kmean8", "8", f"{HERE}/../kmean/runs", f"{HERE}/../kmean/eval")]
SEEDS = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "0,1,2,3,4").split(",")]


def auroc(s, y):
    r = rankdata(s); n1 = y.sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def boot(cols, y, f):
    rng = np.random.default_rng(0); n = len(y); B = []
    for _ in range(2000):
        i = rng.integers(0, n, n)
        B.append(f(*[c[i] for c in cols], y[i]))
    return float(np.percentile(B, 2.5)), float(np.percentile(B, 97.5))


out, rows, summ = [], [], []
for fam, klab, rd, ed in FAMS:
    fam_rows = []
    for seed in SEEDS:
        pre = f"{rd}/{fam}_s{seed}"
        if not (os.path.exists(pre + ".json") and os.path.exists(pre + "_samples.npz")):
            rows.append(f"| {klab} | `{fam}_s{seed}` | not finished | | | | | | | | | |")
            continue
        d = json.load(open(pre + ".json")); S = np.load(pre + "_samples.npz"); L = d["labels"]; c = d["loss_curve"][-1]
        y = S["lab_hall"].astype(bool); h = S["hal"].astype(np.float64); sp = S["spread"].astype(np.float64)
        a = auroc(h, y); sa = auroc(sp, y); slo, shi = boot([sp], y, auroc)
        dlo, dhi = boot([sp, h], y, lambda s_, h_, y_: auroc(s_, y_) - auroc(h_, y_))
        E = json.load(open(f"{ed}/{fam}_s{seed}.json")) if os.path.exists(f"{ed}/{fam}_s{seed}.json") else None
        r = dict(run=f"{fam}_s{seed}", family=fam, K=klab, seed=seed, hall=100 * L["hall"], blank=100 * L["blank"], n_hall=int(y.sum()),
                 heldout=E["val"]["mse_of_mean"] if E else None, heldout_var=E["val"]["spread"] if E else None,
                 train_mse=c.get("mse"), trunk_std=c["trunk_std"], hal_auroc=float(a), spread_auroc=float(sa), spread_ci=[slo, shi],
                 diff=float(sa - a), diff_ci=[dlo, dhi], spread_support=float(sp[~y].mean()), ratio=float(sp[y].mean() / sp[~y].mean()),
                 train_h=d["train_s"] / 3600, peak_gb=d.get("peak_mem_gb"))
        out.append(r); fam_rows.append(r)
        ho = f"{r['heldout']:.5f}" if E else "pending"; hv = f"{r['heldout_var']:.1e}" if E else "pending"
        rows.append(f"| {klab} | `{r['run']}` | {r['hall']:.2f} ({r['n_hall']}) | {r['blank']:.2f} | {ho} | {r['trunk_std']:.4f} | {hv} | "
                    f"{r['spread_support']:.2e} | {a:.3f} | {sa:.3f} [{slo:.3f}, {shi:.3f}] | {sa - a:+.3f} [{dlo:+.3f}, {dhi:+.3f}] | "
                    f"{r['train_h']:.2f} h, {r['peak_gb']:.1f} GB |")
    if fam_rows:
        m = lambda k: np.mean([x[k] for x in fam_rows if x[k] is not None])
        summ.append(f"| {klab} | `{fam}` | {len(fam_rows)} | {m('hall'):.2f} | {m('blank'):.2f} | {m('heldout'):.5f} | {m('spread_support'):.2e} | "
                    f"{m('hal_auroc'):.3f} | {m('spread_auroc'):.3f} | {m('diff'):+.3f} | {m('train_h'):.2f} |")

md = ["| K in training | run | hall % (n) | blank % | held-out error | mean noise scale | held-out variance across passes | spread score in support | "
      "Hal AUROC | spread AUROC [95%] | spread − Hal [95%] | training time, peak memory |", "|---|---|---|---|---|---|---|---|---|---|---|---|"] + rows + [
      "", "| K in training | family | runs | hall % | blank % | held-out error | spread score in support | Hal AUROC | spread AUROC | spread − Hal | training hours |",
      "|---|---|---|---|---|---|---|---|---|---|---|"] + summ
open(f"{HERE}/kseries_table.md", "w").write("\n".join(md) + "\n")
json.dump(out, open(f"{HERE}/kseries_table.json", "w"), indent=1)
print("\n".join(md))

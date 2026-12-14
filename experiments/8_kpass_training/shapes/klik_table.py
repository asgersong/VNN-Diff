"""Table for the spread-likelihood runs with bottleneck noise klik8_s<seed> (ledger C6), next to the K-mean runs
kmean8_s<seed> and the one-pass runs vnn_midap_s<seed> of the same seeds. All on A40s with TF32 off.
Bootstrap intervals over the 5,500 samples of a run (rng seed 0, 2,000 resamples).
Usage: python klik_table.py [seeds, default 0,1]      (writes klik_table.md and klik_table.json)"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import json
import os
import sys

import numpy as np
from scipy.stats import rankdata

HERE = layout.workdir("overnight/ktrain/klik")
RES = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
FAMS = [("klik8", "K-mean error + likelihood on the K-pass variance", f"{HERE}/runs", f"{HERE}/eval"),
        ("kmean8", "K-mean error", f"{HERE}/../kmean/runs", f"{HERE}/../kmean/eval"),
        ("vnn_midap", "one pass", f"{RES}/loss_audit/runs", f"{RES}/loss_audit/eval")]
SEEDS = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "0,1").split(",")]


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
for fam, lab, rd, ed in FAMS:
    for seed in SEEDS:
        pre = f"{rd}/{fam}_s{seed}"
        d = json.load(open(pre + ".json")); S = np.load(pre + "_samples.npz"); L = d["labels"]; c = d["loss_curve"][-1]
        y = S["lab_hall"].astype(bool); h = S["hal"].astype(np.float64); sp = S["spread"].astype(np.float64)
        a = auroc(h, y); alo, ahi = boot([h], y, auroc); sa = auroc(sp, y); slo, shi = boot([sp], y, auroc)
        dlo, dhi = boot([sp, h], y, lambda s_, h_, y_: auroc(s_, y_) - auroc(h_, y_))
        E = json.load(open(f"{ed}/{fam}_s{seed}.json"))
        r = dict(run=f"{fam}_s{seed}", family=fam, loss=lab, seed=seed, hall=100 * L["hall"], blank=100 * L["blank"], n_hall=int(y.sum()),
                 heldout=E["val"]["mse_of_mean"], heldout_one=E["val"].get("mse_one"), heldout_var=E["val"]["spread"],
                 last_epoch={k: v for k, v in c.items() if isinstance(v, (int, float))}, trunk_std=c["trunk_std"],
                 hal_auroc=float(a), hal_ci=[alo, ahi], spread_auroc=float(sa), spread_ci=[slo, shi], diff=float(sa - a), diff_ci=[dlo, dhi],
                 spread_support=float(sp[~y].mean()), spread_hall=float(sp[y].mean()), train_h=d["train_s"] / 3600, peak_gb=d.get("peak_mem_gb"))
        out.append(r)
        rows.append(f"| `{r['run']}` | {lab} | {r['hall']:.2f} ({r['n_hall']}) | {r['blank']:.2f} | {r['heldout']:.5f} | {r['trunk_std']:.4f} | "
                    f"{r['heldout_var']:.1e} | {r['spread_support']:.2e} | {a:.3f} [{alo:.3f}, {ahi:.3f}] | {sa:.3f} [{slo:.3f}, {shi:.3f}] | "
                    f"{sa - a:+.3f} [{dlo:+.3f}, {dhi:+.3f}] | {r['train_h']:.2f} h, {r['peak_gb']:.1f} GB |")
head = ("| run | loss | hall % (n) | blank % | held-out error | mean noise scale | held-out variance across passes | spread score in support | "
        "Hal AUROC [95%] | spread AUROC [95%] | spread − Hal [95%] | training time, peak memory |\n|---|---|---|---|---|---|---|---|---|---|---|---|\n")
md = head + "\n".join(rows) + "\n"
open(f"{HERE}/klik_table.md", "w").write(md); json.dump(out, open(f"{HERE}/klik_table.json", "w"), indent=1)
print(md)
for r in out:
    if r["family"] == "klik8": print(r["run"], r["last_epoch"], "val keys:", r["heldout_one"])

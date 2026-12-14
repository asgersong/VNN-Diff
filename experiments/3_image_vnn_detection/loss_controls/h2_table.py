"""Tables for ledger H2 (loss controls at generation 1) from the finished control runs and their references.
Per seed: det (fixed variance), det_hyb, vnn_mid (continuous last step), vnn_disc. Bootstrap intervals over the 5,500
samples of a run (rng seed 0, 2,000 resamples, as experiments/7_energy_score/boot.py). The VNN spread of a run scored on the A40 server is
taken from the TF32-off rescoring (tf32/full_s<seed>_<name>_tf32_off.npz) and is omitted when that does not exist
(ledger H3). Usage: python h2_table.py"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import glob
import json
import os

import numpy as np
from scipy.stats import rankdata

HERE = layout.workdir("loss_audit")
RES = os.path.dirname(HERE)


def find(name):
    for d in (f"{HERE}/runs", f"{RES}/shapes_study/runs/p3", f"{RES}/shapes_study/runs/mid", f"{RES}/overnight/seeds5/runs"):
        if os.path.exists(f"{d}/{name}.json") and os.path.exists(f"{d}/{name}_samples.npz"):
            return f"{d}/{name}"


def heldout(name):
    for f in (f"{HERE}/eval/{name}.json", f"{RES}/overnight/seeds5/eval/{name}.json"):
        if os.path.exists(f):
            return json.load(open(f))["val"]["mse_of_mean"]


def auroc(s, y):
    r = rankdata(s); n1 = y.sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def keep95(s, y):
    thr = np.quantile(s[~y], 0.95)
    return 100 * (s[y] > thr).mean()


def boot(cols, y, f):
    rng = np.random.default_rng(0); n = len(y); B = []
    for _ in range(2000):
        i = rng.integers(0, n, n)
        B.append(f(*[c[i] for c in cols], y[i]))
    return np.percentile(B, 2.5), np.percentile(B, 97.5)


KIND = {"det": ("det", "fixed", "no vb term"), "det_hyb": ("det", "learned", "continuous"),
        "vnn_mid": ("bottleneck VNN", "learned", "continuous"), "vnn_disc": ("bottleneck VNN", "learned", "discretised")}
rows, srows, summ = [], [], {k: [] for k in KIND}
for seed in range(5):
    for fam in ("det", "det_hyb", "vnn_mid", "vnn_disc"):
        name = f"{fam}_s{seed}"
        pre = find(name)
        if not pre:
            continue
        d = json.load(open(pre + ".json")); S = np.load(pre + "_samples.npz"); L = d["labels"]
        y = S["lab_hall"].astype(bool); h = S["hal"].astype(np.float64)
        a = auroc(h, y); lo, hi = boot([h], y, auroc); ho = heldout(name)
        net, var, last = KIND[fam]
        rows.append(f"| {seed} | `{name}` | {net} | {var} | {last} | {100 * L['hall']:.2f} | {100 * L['blank']:.2f} | "
                    f"{100 * L['paper_code_hall']:.2f} | {int(y.sum())} | {ho:.5f} | {a:.3f} [{lo:.3f}, {hi:.3f}] | {keep95(h, y):.1f} |"
                    if ho is not None else f"| {seed} | `{name}` | {net} | {var} | {last} | {100 * L['hall']:.2f} | {100 * L['blank']:.2f} | "
                    f"{100 * L['paper_code_hall']:.2f} | {int(y.sum())} | pending | {a:.3f} [{lo:.3f}, {hi:.3f}] | {keep95(h, y):.1f} |")
        summ[fam].append((seed, 100 * L["hall"], 100 * L["blank"], a, ho))
        if fam in ("vnn_mid", "vnn_disc"):
            sp, src = S["spread"].astype(np.float64), "stored (1080 Ti)"
            if fam == "vnn_disc":
                g = glob.glob(f"{HERE}/tf32/*_{name}_tf32_off.npz")
                on_dtl = "asgerp" in d["config"]["data"]
                if g:
                    sp, src = np.load(g[0])["spread"].astype(np.float64), "rescored with TF32 off"
                elif on_dtl:
                    srows.append(f"| {seed} | `{name}` | not yet rescored (stored score invalid, H3) | | | | | |")
                    continue
            sa = auroc(sp, y); slo, shi = boot([sp], y, auroc)
            dlo, dhi = boot([sp, h], y, lambda s_, h_, y_: auroc(s_, y_) - auroc(h_, y_))
            srows.append(f"| {seed} | `{name}` | {src} | {sa:.3f} [{slo:.3f}, {shi:.3f}] | {keep95(sp, y):.1f} | {sa - a:+.3f} [{dlo:+.3f}, {dhi:+.3f}] | "
                         f"{sp[~y].mean():.2e} / {sp[y].mean():.2e} | {sp[y].mean() / sp[~y].mean():.2f} |")
print("| seed | run | network | variance | last-step term | hall % | blank % | authors' ratio % | hallucinated samples | held-out eps error | Hal AUROC | Hal keep95 |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
print("\n".join(rows))
print()
print("| seed | run | spread score | spread AUROC | spread keep95 | spread minus Hal | mean spread in-support / hallucinated | ratio |")
print("|---|---|---|---|---|---|---|---|")
print("\n".join(srows))
print()
for fam, v in summ.items():
    if v:
        print(fam, "seeds", [x[0] for x in v], "hall", ["%.2f" % x[1] for x in v], "mean %.2f" % np.mean([x[1] for x in v]),
              "| Hal AUROC", ["%.3f" % x[3] for x in v], "mean %.3f" % np.mean([x[3] for x in v]),
              "| held-out", ["%.5f" % x[4] if x[4] is not None else "-" for x in v])

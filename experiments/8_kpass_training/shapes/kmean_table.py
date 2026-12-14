"""Tables for the K-mean-error-only runs (kmean8_s<seed>, ledger C10) next to the one-pass bottleneck runs.

Families: vnn_mid (November, 1080 Ti), vnn_midn (11 December, A40, TF32 off), vnn_mid_ap (3 December,
1080 Ti, one pass with attn_prior on, seed 0 only), vnn_midap (11 December, A40, TF32 off, one pass with attn_prior on, the
matching baseline of the K-pass runs), kmean8 (10 December, A40, TF32 off). Bootstrap intervals over the 5,500 samples of a run (rng seed 0, 2,000 resamples, as experiments/3_image_vnn_detection/loss_controls/h2_table.py).
Usage: python kmean_table.py"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import json
import os

import numpy as np
from scipy.stats import rankdata

HERE = layout.workdir("overnight/ktrain/kmean")
RES = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
DIRS = {"vnn_mid": [f"{RES}/shapes_study/runs/mid", f"{RES}/overnight/seeds5/runs"], "vnn_midn": [f"{RES}/loss_audit/runs"],
        "vnn_mid_ap": [f"{RES}/overnight/seeds5/runs"], "vnn_midap": [f"{RES}/loss_audit/runs"], "kmean8": [f"{HERE}/runs"]}
EVAL = {"vnn_mid": f"{RES}/overnight/seeds5/eval", "vnn_midn": f"{RES}/loss_audit/eval", "vnn_mid_ap": f"{RES}/overnight/seeds5/eval",
        "vnn_midap": f"{RES}/loss_audit/eval", "kmean8": f"{HERE}/eval"}
DESC = {"vnn_mid": "one pass, November, 1080 Ti", "vnn_midn": "one pass, 11 December, A40",
        "vnn_mid_ap": "one pass, attention prior on, 3 December, 1080 Ti", "vnn_midap": "one pass, attention prior on, 11 December, A40",
        "kmean8": "K-mean error, K = 8, A40"}


def find(fam, seed):
    for d in DIRS[fam]:
        if os.path.exists(f"{d}/{fam}_s{seed}.json") and os.path.exists(f"{d}/{fam}_s{seed}_samples.npz"):
            return f"{d}/{fam}_s{seed}"


def auroc(s, y):
    r = rankdata(s); n1 = y.sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def keep95(s, y):
    return 100 * (s[y] > np.quantile(s[~y], 0.95)).mean()


def boot(cols, y, f):
    rng = np.random.default_rng(0); n = len(y); B = []
    for _ in range(2000):
        i = rng.integers(0, n, n)
        B.append(f(*[c[i] for c in cols], y[i]))
    return np.percentile(B, 2.5), np.percentile(B, 97.5)


rows, summ, curves, evals, ends = [], {}, [], [], []
for fam in ("vnn_mid", "vnn_midn", "vnn_mid_ap", "vnn_midap", "kmean8"):
    for seed in range(6):
        pre = find(fam, seed)
        if not pre:
            continue
        d = json.load(open(pre + ".json")); S = np.load(pre + "_samples.npz"); L = d["labels"]
        y = S["lab_hall"].astype(bool); h = S["hal"].astype(np.float64); sp = S["spread"].astype(np.float64)
        a = auroc(h, y); lo, hi = boot([h], y, auroc)
        sa = auroc(sp, y); slo, shi = boot([sp], y, auroc)
        dlo, dhi = boot([sp, h], y, lambda s_, h_, y_: auroc(s_, y_) - auroc(h_, y_))
        ev = f"{EVAL[fam]}/{fam}_s{seed}.json"
        E = json.load(open(ev)) if os.path.exists(ev) else None
        ho = f"{E['val']['mse_of_mean']:.5f}" if E else ("not evaluated" if fam == "vnn_mid_ap" else "pending")
        rows.append(f"| `{fam}_s{seed}` | {DESC[fam]} | {100 * L['hall']:.2f} | {100 * L['blank']:.2f} | {int(y.sum())} | {ho} | "
                    f"{a:.3f} [{lo:.3f}, {hi:.3f}] | {sa:.3f} [{slo:.3f}, {shi:.3f}] | {sa - a:+.3f} [{dlo:+.3f}, {dhi:+.3f}] | "
                    f"{keep95(sp, y):.1f} | {sp[~y].mean():.2e} | {sp[y].mean() / sp[~y].mean():.2f} |")
        summ.setdefault(fam, []).append((100 * L["hall"], 100 * L["blank"], a, sa, sa - a, sp[~y].mean(),
                                         E["val"]["mse_of_mean"] if E else np.nan))
        lc = d["loss_curve"]
        for e in (1, 25, 50, 75, 100):
            if e <= len(lc):
                c = lc[e - 1]
                curves.append((f"| `{fam}_s{seed}` | {e} | {c.get('mse', float('nan')):.5f} | {c.get('spread', float('nan')):.2e} | "
                               f"{c.get('vb', float('nan')):+.4f} | {c.get('prior_kl', float('nan')):.4f} | {c.get('trunk_std', float('nan')):.4f} |").replace("nan", "n/a"))
        if E:
            v = E["val"]
            evals.append(f"| `{fam}_s{seed}` | {np.mean(v['mse_passes']):.5f} | {v['mse_of_mean']:.5f} | {v.get('mse_noise_off', float('nan')):.5f} | "
                         f"{v['spread']:.2e} | " + " | ".join(f"{b['spread']:.1e}" for b in v["by_t"]) + " |")
        if "eval_spread" in d:
            es = d["eval_spread"]
            ends.append(f"| `{fam}_s{seed}` | " + " | ".join(f"{x['spread']:.1e} ({x['mse']:.4f})" for k, x in es.items()) + " |")

print("| run | training | hall % | blank % | hallucinated samples | held-out eps error | Hal AUROC | spread AUROC | spread - Hal | spread keep95 | mean spread in support | ratio hall / support |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
print("\n".join(rows))
print()
print("| family | runs | hall % mean (sd) | blank % mean | Hal AUROC mean (sd) | spread AUROC mean (sd) | range | spread - Hal mean | held-out mean |")
print("|---|---|---|---|---|---|---|---|---|")
for fam, v in summ.items():
    v = np.array(v); sd = lambda c: v[:, c].std(ddof=1) if len(v) > 1 else float("nan")
    print(f"| `{fam}` ({DESC[fam]}) | {len(v)} | {v[:, 0].mean():.2f} ({sd(0):.2f}) | {v[:, 1].mean():.2f} | {v[:, 2].mean():.3f} ({sd(2):.3f}) | "
          f"{v[:, 3].mean():.3f} ({sd(3):.3f}) | {v[:, 3].min():.3f} to {v[:, 3].max():.3f} | {v[:, 4].mean():+.3f} | {np.nanmean(v[:, 6]):.5f} |")
print()
print("| run | epoch | training eps error | spread across passes (variance, training) | vb | prior KL | mean noise scale |")
print("|---|---|---|---|---|---|---|")
print("\n".join(curves))
print()
print("| run | one-pass error | error of 10-pass mean | error with noise off | variance across passes | t 0 to 50 | 50 to 200 | 200 to 500 | 500 to 800 | 800 to 1000 |")
print("|---|---|---|---|---|---|---|---|---|---|")
print("\n".join(evals))
print()
print("| run | t = 10 | t = 200 | t = 500 | t = 800 | t = 950 |")
print("|---|---|---|---|---|---|")
print("\n".join(ends))

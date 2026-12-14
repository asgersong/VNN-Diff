"""Bootstrap intervals (2,000 resamples of the 5,500 samples) for the detection AUROCs of the energy-score runs and
their one-pass references, and for the paired difference spread minus Hal on the same samples.
Usage: python boot.py   (CPU)"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import rankdata

HERE = layout.workdir("overnight/energy")
RES = os.path.abspath(os.path.join(HERE, "..", ".."))
RUNS = {os.path.basename(f)[:-12]: f for f in sorted(glob.glob(f"{HERE}/runs/es_*_s?_samples.npz"))}
RUNS.update({f"vnn_mid_s{s}": f"{RES}/shapes_study/runs/mid/vnn_mid_s{s}_samples.npz" for s in (0, 1)})
RUNS.update({f"det_s{s}": f"{RES}/shapes_study/runs/p3/det_s{s}_samples.npz" for s in (0, 1)})
RUNS["dec_mid_s0"] = f"{RES}/overnight/seeds5/runs/dec_mid_s0_samples.npz"     # one-pass counterpart of es_dec_s0


def auroc(s, y):
    r = rankdata(s)
    n1 = y.sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


rng = np.random.default_rng(0)
out = {}
for name, f in RUNS.items():
    S = np.load(f)
    y = S["lab_hall"].astype(bool)
    sc = {k: S[k].astype(np.float64) for k in ("hal", "spread") if k in S.files}
    B = {k: [] for k in sc}
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() < 2:
            continue
        for k in sc:
            B[k].append(auroc(sc[k][i], y[i]))
    r = {k: dict(auroc=float(auroc(v, y)), lo=float(np.percentile(B[k], 2.5)), hi=float(np.percentile(B[k], 97.5))) for k, v in sc.items()}
    if "spread" in sc:
        d = np.array(B["spread"]) - np.array(B["hal"])
        r["spread_minus_hal"] = dict(diff=r["spread"]["auroc"] - r["hal"]["auroc"], lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)))
        r["corr_hal_spread"] = float(np.corrcoef(rankdata(sc["hal"]), rankdata(sc["spread"]))[0, 1])
        r["ratio_hall_in"] = float(sc["spread"][y].mean() / sc["spread"][~y].mean())
    r["n_hall"] = int(y.sum())
    out[name] = r
    print(name, "n_hall", r["n_hall"], " ".join(f"{k} {v['auroc']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]" for k, v in r.items() if isinstance(v, dict) and "auroc" in v),
          ("| spread - hal %+.3f [%+.3f, %+.3f] | rank corr %.2f | spread hall/in %.2f" % (r["spread_minus_hal"]["diff"], r["spread_minus_hal"]["lo"], r["spread_minus_hal"]["hi"], r["corr_hal_spread"], r["ratio_hall_in"])) if "spread" in sc else "")
json.dump(out, open(f"{HERE}/boot.json", "w"), indent=1)

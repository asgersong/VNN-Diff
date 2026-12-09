"""Recursive training on MNIST (paper Sec. 6, Fig. 9c), as the authors' train_mnist loop:
generation 0 trains on the 60k real images, generation g+1 on 60,000 of the 80,000 samples of
generation g, 6,000 per digit (class-balanced, as their variance_x0 and random filters). Each
generation trains a fresh model. The 6,000 per digit are chosen by the arm's filter:
  random        uniformly at random
  hal           lowest Hal(x), post hoc in the README window (t = 200..245)
  hal_paper     lowest Hal(x) in the paper text's window (t = 100..145)
  spread        lowest VNN x0 spread, README window (VNN models only)
  spread_paper  lowest VNN x0 spread, paper window (VNN models only)
The kept set is evaluated too (FID, precision, recall, LeNet accuracy). Resumable per generation.

Usage: python recursive.py '<json cfg>' <out_dir>
  cfg = train.py's cfg plus generations (default 5), filter, keep (60000), and optionally g0, the
  path prefix of a finished train.py run to use as generation 0 (shared by arms of one model and seed).
"""
import json
import os
import shutil
import sys

import numpy as np

import metrics
import train


def run(cfg, out_dir, device="cuda:0"):
    G, filt, keep = cfg.get("generations", 5), cfg["filter"], cfg.get("keep", 60000)
    base, data = cfg["name"], cfg.get("data", train.DEFAULTS["data"])
    for g in range(G):
        name = f"{base}_g{g}"
        js = os.path.join(out_dir, f"{name}.json")
        if g == 0 and cfg.get("g0") and not os.path.exists(js):
            os.makedirs(out_dir, exist_ok=True)
            shutil.copy(cfg["g0"] + ".json", js)  # the samples are read from the source, not copied
        if not os.path.exists(js):
            train.run({**cfg, "name": name, "data": data, "seed": cfg["seed"] + 1000 * g}, out_dir, device)
        rec = json.load(open(js))
        S = np.load((cfg["g0"] if g == 0 and cfg.get("g0") else os.path.join(out_dir, name)) + "_samples.npz")
        X, Y = S["X"], S["Y"]
        rng = np.random.default_rng(cfg["seed"] + 1000 * g)
        idx = []
        for d in range(10):
            cls = np.where(Y == d)[0]
            if filt == "random":
                idx.append(rng.choice(cls, keep // 10, replace=False))
            else:
                idx.append(cls[np.argsort(S[filt][cls], kind="stable")[:keep // 10]])
        idx = np.concatenate(idx)
        data = os.path.join(out_dir, f"{name}_kept.npz")
        np.savez_compressed(data, X=X[idx], Y=Y[idx])
        if "kept" not in rec:
            rec["kept"] = dict(filter=filt, **metrics.evaluate(X[idx], Y[idx], train.real_train(), device))
            with open(js, "w") as fh:
                json.dump(rec, fh, indent=1)
        print(f"[{name}] all: fid {rec['metrics']['fid']:.3f} prec {rec['metrics']['precision']:.3f} "
              f"-> kept ({filt}): fid {rec['kept']['fid']:.3f} prec {rec['kept']['precision']:.3f}", flush=True)


if __name__ == "__main__":
    run(json.loads(sys.argv[1]), sys.argv[2])

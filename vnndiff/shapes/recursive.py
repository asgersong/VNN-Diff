"""Recursive training on SIMPLE SHAPES (paper Sec. 6, Fig. 9b), as in the authors' main.py loop:
generation 0 trains on the real data, generation g+1 on 5000 of the 5500 samples of generation g.
The 5000 are chosen by the arm's filter:
  random   uniformly at random (the authors' "random" filter, also the no-filter baseline)
  hal      the 5000 with the lowest Hal(x), post hoc as the authors' filter (t = 700..840, 15 steps)
  spread   the 5000 with the lowest VNN x0 spread at the same noised inputs (VNN models only)
Every generation is a full train.run (training, 5500 samples, labels, detection numbers), and
the kept set's hallucination rate is logged too. Resumable per generation.

Usage: python recursive.py '<json cfg>' <out_dir>
  cfg = train.py's cfg plus generations (default 5), filter ("random", "hal" or "spread"), keep (5000),
  and optionally g0, the path prefix of a finished train.py run (e.g. runs/p3/det_s1) to use as
  generation 0, so arms that share a model and seed share its generation 0 instead of retraining it.
"""
import json
import os
import shutil
import sys

import numpy as np

import train


def run(cfg, out_dir, device="cuda:0"):
    G, filt, keep = cfg.get("generations", 5), cfg["filter"], cfg.get("keep", 5000)
    base, data = cfg["name"], cfg.get("data", train.DEFAULTS["data"])
    for g in range(G):
        name = f"{base}_g{g}"
        js = os.path.join(out_dir, f"{name}.json")
        if g == 0 and cfg.get("g0") and not os.path.exists(js):
            os.makedirs(out_dir, exist_ok=True)
            shutil.copy(cfg["g0"] + ".json", js)  # the samples are read from the source, not copied
        if not os.path.exists(js):
            # generations after 0 only need the post-hoc scores: skip the trajectory spread passes
            train.run({"traj_K": 0, **cfg, "name": name, "data": data, "seed": cfg["seed"] + 1000 * g}, out_dir, device)
        rec = json.load(open(js))
        S = np.load((cfg["g0"] if g == 0 and cfg.get("g0") else os.path.join(out_dir, name)) + "_samples.npz")
        X, hall = S["X"], S["lab_hall"]
        rng = np.random.default_rng(cfg["seed"] + 1000 * g)
        if filt == "random":
            idx = rng.choice(len(X), keep, replace=False)
        elif filt in ("hal", "spread"):
            idx = np.argsort(S[filt], kind="stable")[:keep]
        else:
            raise ValueError(filt)
        data = os.path.join(out_dir, f"{name}_kept.npz")
        np.savez_compressed(data, X=X[idx])
        rec["kept"] = dict(filter=filt, n=int(keep), hall_rate=float(hall[idx].mean()),
                           removed=float(1 - hall[idx].sum() / max(hall.sum(), 1)))
        with open(js, "w") as fh:
            json.dump(rec, fh, indent=1)
        print(f"[{name}] generated hall {100 * hall.mean():.2f}% -> kept hall {100 * hall[idx].mean():.2f}% "
              f"({filt})", flush=True)


if __name__ == "__main__":
    run(json.loads(sys.argv[1]), sys.argv[2])

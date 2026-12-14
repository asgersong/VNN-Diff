"""SIMPLE SHAPES recursive training, det model, filter = post-hoc Hal averaged over D noise draws.
Imports shapes_study (train.py, posthoc.py, labels via train.run) without editing it.

Protocol as vnndiff/shapes/recursive.py: generation 0 is runs/p3/det_s<seed> (shared with the 2080 Ti det arms;
seeds 3 and 4 come from overnight/seeds5/runs),
generation g+1 trains on the 5000 of the 5500 samples of generation g with the lowest score, train seed
seed + 1000 g. The only change is the score: the mean of D = 8 independent post-hoc Hal draws
(posthoc.score with seed 100 + d + 1000 g), which Stage A (repro_shapes) found necessary for 95/95.

Resumable: a finished generation has <name>.json with "kept"; the D-draw scores are saved after every draw
(<name>_hal8.npz) and resumed; an interrupted training restarts that generation's training from scratch.
Usage: python shapes_rec8.py <seed> [D] [generations]       (GPU via CUDA_VISIBLE_DEVICES)
Smoke: SMOKE=1 python shapes_rec8.py 0 2 2   (2 epochs, 40 samples, 30 kept, scratch out dir)
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/shapes")
import json
import os
import shutil
import sys
import time

import numpy as np
import torch

HERE = layout.workdir("overnight/compare")
SS = os.path.abspath(os.path.join(HERE, "..", "..", "shapes_study"))
import train  # noqa: E402  (puts param_study on the path for vnndiff.metrics)
import posthoc  # noqa: E402
from vnndiff import metrics as pm  # noqa: E402
from diffusion import GaussianDiffusion  # noqa: E402

SMOKE = os.environ.get("SMOKE") == "1"
OUT = os.environ.get("OUT", os.path.join(HERE, "shapes_recursive"))
DET = dict(model="unet", micro_batch=32)


def hal_draws(pt, X, D, g, path, device="cuda:0"):
    """Mean of D post-hoc Hal draws, resumable per draw."""
    H = list(np.load(path)["H"]) if os.path.exists(path) else []
    if len(H) >= D:
        return np.array(H[:D])
    model = train.make_model({**train.DEFAULTS, **DET}).to(device)
    model.load_state_dict(torch.load(pt, map_location=device))
    model.eval()
    diff = GaussianDiffusion(1000, device)
    t0 = time.time()
    for d in range(len(H), D):
        H.append(posthoc.score(model, diff, X, seed=100 + d + 1000 * g, batch=100, device=device)["hal"])
        np.savez(path, H=np.array(H))
        print(f"  draw {d + 1}/{D} ({time.time() - t0:.0f}s)", flush=True)
    return np.array(H)


def main(seed, D=8, G=5):
    keep = 30 if SMOKE else 5000
    base = f"det_hal{D}_s{seed}"
    g0src = os.path.join(SS, "runs", "p3", f"det_s{seed}")
    if not os.path.exists(g0src + ".pt"):  # seeds 3 and 4 were trained in overnight/seeds5
        g0src = os.path.join(HERE, "..", "seeds5", "runs", f"det_s{seed}")
    if not SMOKE:
        for ext in (".pt", ".json", "_samples.npz"):
            assert os.path.exists(g0src + ext), f"missing generation-1 file {g0src + ext}"
    data = train.DEFAULTS["data"]
    os.makedirs(OUT, exist_ok=True)
    for g in range(G):
        name = f"{base}_g{g}"
        js = os.path.join(OUT, name + ".json")
        if g == 0 and not os.path.exists(js) and not SMOKE:
            shutil.copy(g0src + ".json", js)
        if os.path.exists(js) and "kept" in json.load(open(js)):
            data = os.path.join(OUT, name + "_kept.npz")
            continue
        if not os.path.exists(js):
            extra = dict(epochs=2, n_samples=40, sample_batch=20) if SMOKE else {}
            train.run({"traj_K": 0, **DET, **extra, "name": name, "data": data, "seed": seed + 1000 * g}, OUT)
        src = g0src if (g == 0 and not SMOKE) else os.path.join(OUT, name)
        S = np.load(src + "_samples.npz")
        X, hall = S["X"], S["lab_hall"].astype(bool)
        H = hal_draws(src + ".pt", X, D, g, os.path.join(OUT, name + "_hal8.npz"))
        score = H.mean(0)
        idx = np.argsort(score, kind="stable")[:keep]
        data = os.path.join(OUT, name + "_kept.npz")
        np.savez_compressed(data, X=X[idx])
        rec = json.load(open(js))
        rec["hal_mean_draws"] = dict(D=int(D), report=pm.report(score, hall),
                                     single_draw=[pm.report(h, hall)["auroc"] for h in H])
        rec["kept"] = dict(filter=f"hal_mean{D}", n=int(keep), hall_rate=float(hall[idx].mean()),
                           removed=float(1 - hall[idx].sum() / max(hall.sum(), 1)))
        json.dump(rec, open(js, "w"), indent=1)
        print(f"[{name}] generated hall {100 * hall.mean():.2f}% -> kept hall {100 * hall[idx].mean():.2f}% "
              f"(hal mean of {D}, AUROC {rec['hal_mean_draws']['report']['auroc']:.3f})", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]), int(a[1]) if len(a) > 1 else 8, int(a[2]) if len(a) > 2 else 5)

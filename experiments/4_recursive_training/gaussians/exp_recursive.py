"""Recursive training on Gaussian25 (paper Sec. 6, Fig. 8-9a), with VNN arms (Phase 2).
As the authors' train_toy_filter.py: T = 500, 100k training points, each generation samples
102,500 points and keeps 100,000 for the next one; 10,000 epochs per generation (batch 10k),
5 generations counting generation 0 (run.sh). Each generation trains a fresh model.

Arms (filter that picks the 100,000 kept points):
  det random    the paper's model, random subset (the no-filter baseline)
  det hal       the paper's model, lowest Hal(x) (pred-x0 variance, t <= 8, the paper's window)
  vnn random    the eps VNN with the sigma_p = 0.3 prior, random subset
  vnn hal       the VNN, lowest Hal(x)
  vnn spread    the VNN, lowest x0 spread across K = 16 passes over the same window
Generation 0 trains on the real data and is shared by every arm of a (model, seed) pair.
Per generation we log the generated set's 6-sigma hallucination rate, modes covered and histogram
KL against the true mixture, the same for the kept set, and the detection numbers of both scores.

Usage: python exp_recursive.py <gpu:slots,...> [seeds]   e.g. 1:6,2:6 0,1,2
Smoke:  python exp_recursive.py --smoke <gpu>   (1 seed, 2 generations, 300 epochs, 10k points)
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/gaussians", "experiments/1_reproduction/gaussians")
import json
import os
import subprocess
import sys
import threading
import time

import numpy as np
import torch

import core
import exp_phase1 as P
from vnndiff import metrics as pm
import spread_halluc as sh
from vnn_model import make_vnn

HERE = layout.workdir("param_study")
PY = sys.executable
OUT = os.path.join(HERE, "results", "recursive")
N_SAMPLE, N_KEEP, K, GENERATIONS = 102_500, 100_000, 16, 5
MODELS = {"det": dict(param="eps", loss="native"), "vnn": dict(P.VNN, **P.PRIOR)}
ARMS = [("det", "random"), ("det", "hal"), ("vnn", "random"), ("vnn", "hal"), ("vnn", "spread")]
SCORE = {"hal": "aithal_x0|t<=8", "spread": "x0_spread|t<=8"}
TRAIN = {"det": ["run_one.py"], "vnn": ["vnn_model.py"]}  # training command per model (exp_recursive_kpass.py adds one)


def train_cfg(m, s, g, name, data_file=None, epochs=10000, n_data=None):
    c = dict(dataset="gaussian25", T=500, batch_size=10000, n_samples=10000, evals=[epochs], save_model=True,
             seed=s + 1000 * g, data_seed=s, name=name, **MODELS[m])
    if data_file:
        c["data_file"] = data_file
    if n_data:
        c["n_data"] = n_data
    return c


def score_generation(pt, cfg, out_npz, n_sample, device="cuda:0"):
    """Sample n_sample points from a trained model and score them (labels against the true mixture)."""
    vnn = cfg.get("runner") == "vnn"
    model = (make_vnn(cfg) if vnn else core.make_model(cfg)).to(device)
    model.load_state_dict(torch.load(pt, map_location=device))
    model.eval()
    real, modes, _ = core.get_data(cfg)
    sigma = core.empirical_sigma(real, modes)
    S = core.Schedule(T=cfg["T"])
    torch.manual_seed(cfg["seed"] + 500)
    x, sc = sh.run(model, cfg["param"], S, n_sample, K, device, seed=cfg["seed"] + 500,
                   stochastic=vnn, learned_var=cfg.get("learned_var", vnn), k_below=9)
    d = np.sqrt(((x[:, None] - modes[None]) ** 2).sum(-1)).min(1)
    hall = ~(d < 6 * sigma)
    keep = {k: sc[v] for k, v in SCORE.items() if v in sc}
    np.savez_compressed(out_npz, x=x.astype(np.float32), hall=hall, **keep)
    return dict(n=int(n_sample), metrics=core.sample_metrics(x, modes, sigma, real=real),
                n_hall=int(hall.sum()), scores={k: pm.report(v, hall) for k, v in keep.items()})


def select(S, filt, n_keep, rng):
    if filt == "random":
        idx = rng.choice(len(S["x"]), n_keep, replace=False)
    else:
        idx = np.argsort(S[filt], kind="stable")[:n_keep]
    return rng.permutation(idx)  # core.run batches in file order, so shuffle


def generation(m, filt, s, g, d, epochs, n_sample, n_keep, gpu, n_data=None):
    """Train (or reuse) generation g of arm (m, filt, s), score it, keep n_keep points. Returns the record."""
    shared = g == 0
    name = f"{m}_s{s}_g0" if shared else f"{m}_{filt}_s{s}_g{g}"
    gdir = os.path.join(d, "g0" if shared else f"{m}_{filt}_s{s}")
    os.makedirs(os.path.join(gdir, "logs"), exist_ok=True)
    js, pt, npz = (os.path.join(gdir, name + e) for e in (".json", ".pt", "_scored.npz"))
    prev = None if shared else os.path.join(d, f"{m}_{filt}_s{s}", f"kept_g{g - 1}.npz")
    cfg = train_cfg(m, s, g, name, prev, epochs, n_data)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1")
    lock = os.path.join(gdir, name + ".lock")
    if shared:  # several arms may reach the shared generation 0 at once: one trains, the others wait
        while True:
            try:
                os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
                break
            except FileExistsError:
                if os.path.exists(npz + ".json"):
                    break
                time.sleep(60)
    if not os.path.exists(npz + ".json"):
        if not os.path.exists(pt):
            cmd = TRAIN[m]
            with open(os.path.join(gdir, "logs", name + ".log"), "w") as fh:
                subprocess.run([PY, "-u", layout.script(cmd[0]), *cmd[1:], json.dumps(cfg), gdir], env=env,
                               stdout=fh, stderr=subprocess.STDOUT, cwd=HERE, check=True)
        with open(os.path.join(gdir, "logs", name + "_score.log"), "w") as fh:
            subprocess.run([PY, "-u", os.path.abspath(__file__), "--score", pt, js, npz, str(n_sample)], env=env,
                           stdout=fh, stderr=subprocess.STDOUT, cwd=HERE, check=True)
    gen = json.load(open(npz + ".json"))
    S = np.load(npz)
    idx = select(S, filt, n_keep, np.random.default_rng(1000 * s + g))
    kept = os.path.join(d, f"{m}_{filt}_s{s}", f"kept_g{g}.npz")
    os.makedirs(os.path.dirname(kept), exist_ok=True)
    np.savez_compressed(kept, x=S["x"][idx])
    real, modes, _ = core.get_data(cfg)
    sigma = core.empirical_sigma(real, modes)
    gen["kept"] = dict(filter=filt, n=int(n_keep), metrics=core.sample_metrics(S["x"][idx], modes, sigma, real=real),
                       n_hall=int(S["hall"][idx].sum()), removed=float(1 - S["hall"][idx].sum() / max(S["hall"].sum(), 1)))
    return gen


def arm(m, filt, s, d, gpu, G=GENERATIONS, epochs=10000, n_sample=N_SAMPLE, n_keep=N_KEEP, n_data=None):
    rec_path = os.path.join(d, f"{m}_{filt}_s{s}.json")
    rec = json.load(open(rec_path)) if os.path.exists(rec_path) else {"arm": [m, filt, s], "generations": []}
    for g in range(len(rec["generations"]), G):
        gen = generation(m, filt, s, g, d, epochs, n_sample, n_keep, gpu, n_data)
        rec["generations"].append(gen)
        json.dump(rec, open(rec_path, "w"), indent=1)
        k, mt = gen["kept"], gen["metrics"]
        print(f"[{m}_{filt}_s{s}] g{g}: hall {100 * mt['hall']:.3f}% modes {mt['modes_covered']} kld {mt['kld']:.3f}"
              f" -> kept hall {100 * k['metrics']['hall']:.3f}% (removed {100 * k['removed']:.0f}%)", flush=True)


def pool(arms, slots, **kw):
    q, lock = list(arms), threading.Lock()

    def worker(gpu):
        while True:
            with lock:
                if not q:
                    return
                m, f, s = q.pop(0)
            try:
                arm(m, f, s, gpu=gpu, **kw)
                print(f"OK   gpu{gpu} {m}_{f}_s{s}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"FAIL gpu{gpu} {m}_{f}_s{s}: {e!r}", flush=True)

    threads = [threading.Thread(target=worker, args=(g,)) for g, n in slots for _ in range(n)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()


if __name__ == "__main__":
    if sys.argv[1] == "--score":
        pt, js, npz, n = sys.argv[2:6]
        cfg = json.load(open(js))["config"]
        res = score_generation(pt, cfg, npz, int(n))
        json.dump(res, open(npz + ".json", "w"), indent=1)
        print({k: round(v["auroc"], 3) for k, v in res["scores"].items()}, res["n_hall"], flush=True)
    elif sys.argv[1] == "--smoke":
        d = os.path.join(HERE, "results", "_validate", "recursive")
        pool([("det", "hal", 0), ("vnn", "spread", 0), ("vnn", "random", 0)], [(int(sys.argv[2]), 3)], d=d,
             G=2, epochs=300, n_sample=10_250, n_keep=10_000, n_data=10_000)
        print("SMOKE DONE", flush=True)
    else:
        slots = [(int(g), int(n)) for g, n in (x.split(":") for x in sys.argv[1].split(","))]
        seeds = [int(s) for s in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0, 1, 2]
        os.makedirs(OUT, exist_ok=True)
        pool([(m, f, s) for s in seeds for m, f in ARMS], slots, d=OUT)
        print("ALL DONE", flush=True)

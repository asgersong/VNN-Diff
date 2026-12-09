"""Gaussian25 recursive training, VNN arm with the strongest VNN score at T = 500.
Same protocol as experiments/4_recursive_training/gaussians/exp_recursive.py (imported): the sigma_p 0.3 prior VNN, train seed s + 1000 g, 102,500
samples, the 100,000 lowest kept. Score: VNN x0 spread over K = 16 passes at t < 5 (g25_score_vnn.py found it the
best VNN window at g0, AUROC 0.996). Scoring calls spread_halluc.run as exp_recursive does, with WINDOWS replaced.
Generation 0 is results/recursive/g0/vnn_s<s>_g0 (copied). Resumable.
Usage: python g25_recursive_vnn.py <gpu> <seed,...>
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/gaussians")
import json
import os
import shutil
import subprocess
import sys
import threading

import numpy as np

HERE = layout.workdir("overnight/compare")
PS = os.path.abspath(os.path.join(HERE, "..", "..", "param_study"))
os.chdir(PS)
import core  # noqa: E402
import exp_recursive as R  # noqa: E402

PY = sys.executable
OUT = os.path.join(HERE, "recursive")
KEY = "x0_spread|t<5"
G0SRC = os.path.join(PS, "results", "recursive", "g0")
WIN = {"t<3": (0, 3), "t<5": (0, 5), "t<8": (0, 8), "t<=8": (0, 9)}


def score(pt, js, npz, n=R.N_SAMPLE):
    import torch
    from vnndiff import metrics as pm
    import spread_halluc as sh
    from vnn_model import make_vnn
    cfg = json.load(open(js))["config"]
    sh.WINDOWS = WIN
    model = make_vnn(cfg).to("cuda:0")
    model.load_state_dict(torch.load(pt, map_location="cuda:0"))
    model.eval()
    real, modes, _ = core.get_data(cfg)
    sigma = core.empirical_sigma(real, modes)
    S = core.Schedule(T=cfg["T"])
    torch.manual_seed(cfg["seed"] + 500)
    x, sc = sh.run(model, cfg["param"], S, int(n), R.K, "cuda:0", seed=cfg["seed"] + 500, stochastic=True,
                   learned_var=True, k_below=9)
    d = np.sqrt(((x[:, None] - modes[None]) ** 2).sum(-1)).min(1)
    hall = ~(d < 6 * sigma)
    keep = {k: v for k, v in sc.items() if k.startswith("x0_spread") or k.startswith("aithal")}
    np.savez_compressed(npz, x=x.astype(np.float32), hall=hall, **keep)
    res = dict(n=int(n), metrics=core.sample_metrics(x, modes, sigma, real=real), n_hall=int(hall.sum()),
               scores={k: pm.report(v, hall) for k, v in keep.items()})
    json.dump(res, open(npz + ".json", "w"), indent=1)


def generation(s, g, gpu):
    d = os.path.join(OUT, f"vnn_spread5_s{s}")
    os.makedirs(os.path.join(d, "logs"), exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1")
    if g == 0:
        gdir, name = os.path.join(OUT, "g0"), f"vnn_s{s}_g0"
        os.makedirs(gdir, exist_ok=True)
        for e in (".pt", ".json"):
            if not os.path.exists(os.path.join(gdir, name + e)):
                shutil.copy(os.path.join(G0SRC, name + e), gdir)
        cfg = json.load(open(os.path.join(gdir, name + ".json")))["config"]
    else:
        gdir, name = d, f"vnn_spread5_s{s}_g{g}"
        cfg = R.train_cfg("vnn", s, g, name, os.path.join(d, f"kept_g{g - 1}.npz"))
    pt, js, npz = (os.path.join(gdir, name + e) for e in (".pt", ".json", "_scored.npz"))
    if not os.path.exists(npz + ".json"):
        if not os.path.exists(pt):
            with open(os.path.join(d, "logs", name + ".log"), "w") as fh:
                subprocess.run([PY, "-u", layout.script("vnn_model.py"), json.dumps(cfg), gdir], env=env,
                               stdout=fh, stderr=subprocess.STDOUT, cwd=PS, check=True)
        with open(os.path.join(d, "logs", name + "_score.log"), "w") as fh:
            subprocess.run([PY, "-u", os.path.abspath(__file__), "--score", pt, js, npz, str(R.N_SAMPLE)], env=env, stdout=fh,
                           stderr=subprocess.STDOUT, cwd=PS, check=True)
    gen = json.load(open(npz + ".json"))
    S = np.load(npz)
    idx = R.select(S, KEY, R.N_KEEP, np.random.default_rng(1000 * s + g))
    np.savez_compressed(os.path.join(d, f"kept_g{g}.npz"), x=S["x"][idx])
    real, modes, _ = core.get_data(cfg)
    sigma = core.empirical_sigma(real, modes)
    gen["kept"] = dict(filter=KEY, n=int(R.N_KEEP), metrics=core.sample_metrics(S["x"][idx], modes, sigma, real=real),
                       n_hall=int(S["hall"][idx].sum()),
                       removed=float(1 - S["hall"][idx].sum() / max(S["hall"].sum(), 1)))
    return gen


def arm(s, gpu):
    rp = os.path.join(OUT, f"vnn_spread5_s{s}.json")
    rec = json.load(open(rp)) if os.path.exists(rp) else {"arm": ["vnn", "spread5", s], "generations": []}
    for g in range(len(rec["generations"]), R.GENERATIONS):
        gen = generation(s, g, gpu)
        rec["generations"].append(gen)
        json.dump(rec, open(rp, "w"), indent=1)
        k, mt = gen["kept"], gen["metrics"]
        print(f"[vnn_spread5_s{s}] g{g}: hall {100 * mt['hall']:.3f}% modes {mt['modes_covered']} kld {mt['kld']:.3f}"
              f" -> kept hall {100 * k['metrics']['hall']:.3f}% (removed {100 * k['removed']:.0f}%)", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--score":
        score(*sys.argv[2:6])
        sys.exit(0)
    gpu = int(sys.argv[1])
    th = [threading.Thread(target=lambda s=int(s): (arm(s, gpu), print(f"OK vnn_spread5_s{s}", flush=True)))
          for s in sys.argv[2].split(",")]
    for t in th:
        t.start()
    for t in th:
        t.join()
    print("ALL DONE", flush=True)

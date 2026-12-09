"""Gaussian25 recursive training with strong det scores.

Same protocol as experiments/4_recursive_training/gaussians/exp_recursive.py (imported, not edited): T = 500, 100k points, 10k epochs,
102,500 samples per generation, the 100,000 lowest-score samples kept, train seed s + 1000 g, selection rng
1000 s + g. Only the score differs. Arms:
  det jspread3   det jittered-input spread, K = 16 over t < 3 (48 extra NFE per sample)
  det halw5      Hal over the last 5 steps (free)
Generation 0 is the shared det g0 model of results/recursive/g0 (copied), rescored by g25_score.py with
identical samples. Resumable: rerunning skips finished generations, trained models and scored files.
Usage: python g25_recursive.py <gpu> <arm,...> <seed,...>   e.g. 2 jspread3,halw5 0,1,2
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
KEY = {"jspread3": "jspread_t<3", "halw5": "hal_w5"}
G0SRC = os.path.join(PS, "results", "recursive", "g0")


def generation(filt, s, g, gpu):
    d = os.path.join(OUT, f"det_{filt}_s{s}")
    os.makedirs(os.path.join(d, "logs"), exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1")
    if g == 0:
        gdir = os.path.join(OUT, "g0")
        name = f"det_s{s}_g0"
        os.makedirs(gdir, exist_ok=True)
        for e in (".pt", ".json"):
            if not os.path.exists(os.path.join(gdir, name + e)):
                shutil.copy(os.path.join(G0SRC, name + e), gdir)
        cfg = json.load(open(os.path.join(gdir, name + ".json")))["config"]
    else:
        gdir, name = d, f"det_{filt}_s{s}_g{g}"
        cfg = R.train_cfg("det", s, g, name, os.path.join(d, f"kept_g{g - 1}.npz"))
    pt, npz = os.path.join(gdir, name + ".pt"), os.path.join(gdir, name + "_scored.npz")
    if not os.path.exists(npz + ".json"):
        if not os.path.exists(pt):
            with open(os.path.join(d, "logs", name + ".log"), "w") as fh:
                subprocess.run([PY, "-u", layout.script("run_one.py"), json.dumps(cfg), gdir], env=env,
                               stdout=fh, stderr=subprocess.STDOUT, cwd=PS, check=True)
        with open(os.path.join(d, "logs", name + "_score.log"), "w") as fh:
            subprocess.run([PY, "-u", layout.script("g25_score.py"), pt, os.path.join(gdir, name + ".json"),
                            npz, str(R.N_SAMPLE), str(R.K)], env=env, stdout=fh, stderr=subprocess.STDOUT,
                           cwd=PS, check=True)
    gen = json.load(open(npz + ".json"))
    S = np.load(npz)
    idx = R.select(S, KEY[filt], R.N_KEEP, np.random.default_rng(1000 * s + g))
    np.savez_compressed(os.path.join(d, f"kept_g{g}.npz"), x=S["x"][idx])
    real, modes, _ = core.get_data(cfg)
    sigma = core.empirical_sigma(real, modes)
    gen["kept"] = dict(filter=KEY[filt], n=int(R.N_KEEP),
                       metrics=core.sample_metrics(S["x"][idx], modes, sigma, real=real),
                       n_hall=int(S["hall"][idx].sum()),
                       removed=float(1 - S["hall"][idx].sum() / max(S["hall"].sum(), 1)))
    return gen


def arm(filt, s, gpu):
    rp = os.path.join(OUT, f"det_{filt}_s{s}.json")
    rec = json.load(open(rp)) if os.path.exists(rp) else {"arm": ["det", filt, s], "generations": []}
    for g in range(len(rec["generations"]), R.GENERATIONS):
        gen = generation(filt, s, g, gpu)
        rec["generations"].append(gen)
        json.dump(rec, open(rp, "w"), indent=1)
        k, mt = gen["kept"], gen["metrics"]
        print(f"[det_{filt}_s{s}] g{g}: hall {100 * mt['hall']:.3f}% modes {mt['modes_covered']} kld {mt['kld']:.3f}"
              f" -> kept hall {100 * k['metrics']['hall']:.3f}% (removed {100 * k['removed']:.0f}%)", flush=True)


if __name__ == "__main__":
    gpu = int(sys.argv[1])
    arms = [(f, int(s)) for s in sys.argv[3].split(",") for f in sys.argv[2].split(",")]
    th = []
    for f, s in arms:
        def w(f=f, s=s):
            try:
                arm(f, s, gpu)
                print(f"OK det_{f}_s{s}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"FAIL det_{f}_s{s}: {e!r}", flush=True)
        th.append(threading.Thread(target=w))
        th[-1].start()
    for t in th:
        t.join()
    print("ALL DONE", flush=True)

"""MNIST recursion to the paper's 5 generations (g0-g4), plus the det spread control. Written for the A40 server (6 A40s,
two jobs per GPU). Every arm keeps the config it ran with to g2 (run_recursive.py / run_recursive_mid.py) except
generations=5 and sample_batch 1000. recursive.py resumes per generation, so finished generations are only re-read.
  runs/recursive:     det random / hal, seed 0
  runs/recursive_mid: det random / hal, seed 1; vnn_mid spread / hal / random, seeds 0-1;
                      det spread (new): det model filtered by jspread (x0 std over K = 8 fresh forward-noise draws per
                      t), generation 0 = runs/g0/det_s<n> with jspread added by add_jspread.py into runs/jspread_g0
Usage: python run_extend.py <gpu,gpu,...> [slots per gpu=2] [smoke]
  smoke: det spread only, seed 0, 2 generations, 1 epoch, 1000 samples (keep 600), into runs/smoke_extend
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/mnist")
import json
import os
import subprocess
import sys
import threading
import time

HERE = layout.workdir("mnist_study")
PY = sys.executable
G0 = os.path.join(HERE, "runs", "g0")
JG0 = os.path.join(HERE, "runs", "jspread_g0")
LOGS = os.path.join(HERE, "logs")
SCALE = dict(n_feat=128, generations=5, sample_batch=1000)
MODELS = {"det": dict(model="unet", micro_batch=256),
          "vnn_mid": dict(model="vnn", noise="mid", prior_kl=0.01, prior_std=0.3, micro_batch=128, K=8),
          "det_spread": dict(model="unet", micro_batch=256, K=8, jitter=True)}
SMOKE = dict(generations=2, epochs=1, n_samples=1000, keep=600)


def jobs(smoke=False):
    out = []
    arms = [("det_spread", "spread", s, "recursive_mid") for s in (0, 1)]
    if not smoke:
        arms += [("det", f, 0, "recursive") for f in ("hal", "random")]
        arms += [("det", f, 1, "recursive_mid") for f in ("hal", "random")]
        arms += [("vnn_mid", f, s, "recursive_mid") for s in (0, 1) for f in ("spread", "hal", "random")]
    jg0 = os.path.join(HERE, "runs", "smoke_extend", "jspread_g0") if smoke else JG0
    for m, f, s, d in arms[:1] if smoke else arms:
        name = f"det_spread_s{s}" if m == "det_spread" else f"{m}_{f}_s{s}"
        g0 = os.path.join(jg0 if m == "det_spread" else G0, f"{'det' if m == 'det_spread' else m}_s{s}")
        cfg = dict(name=name, seed=s, filter=f, g0=g0, **{**SCALE, **MODELS[m], **(SMOKE if smoke else {})})
        od = os.path.join(HERE, "runs", "smoke_extend" if smoke else d)
        pre = None
        if m == "det_spread" and not os.path.exists(g0 + ".json"):
            pre = [layout.script("add_jspread.py"), os.path.join(G0, f"det_s{s}"), jg0, "8"] + (["3000"] if smoke else [])
        out.append(dict(name=name, pre=pre, args=[layout.script("recursive.py"), json.dumps(cfg), od]))
    return out


def worker(gpu, q, lock):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    while True:
        with lock:
            if not q:
                return
            j = q.pop(0)
        with open(os.path.join(LOGS, f"ext_{j['name']}.log"), "a") as fh:
            r = 0
            if j["pre"]:
                r = subprocess.run([PY, "-u", *j["pre"]], env=env, stdout=fh, stderr=subprocess.STDOUT, cwd=HERE).returncode
            if r == 0:
                r = subprocess.run([PY, "-u", *j["args"]], env=env, stdout=fh, stderr=subprocess.STDOUT,
                                   cwd=HERE).returncode
        print(f"{'OK ' if r == 0 else 'FAIL'} gpu{gpu} {j['name']} {time.strftime('%H:%M')}", flush=True)


if __name__ == "__main__":
    gpus = [int(g) for g in sys.argv[1].split(",")]
    slots = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    smoke = len(sys.argv) > 3 and sys.argv[3] == "smoke"
    os.makedirs(LOGS, exist_ok=True)
    q, lock = jobs(smoke), threading.Lock()
    print(f"{len(q)} jobs on GPUs {gpus} x {slots}: " + ", ".join(j["name"] for j in q), flush=True)
    threads = [threading.Thread(target=worker, args=(g, q, lock)) for g in gpus for _ in range(slots)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    print("ALL DONE", flush=True)

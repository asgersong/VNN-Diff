"""Job pool for the SIMPLE SHAPES recursive-training arms (Phase 3, step 6), one job per GPU.
Generation 0 is shared: every arm of a (model, seed) pair starts from runs/p3/<model>_s<seed>,
trained by train.py (here, or on the other server and synced over). Missing generation-0 runs
are trained first; an arm starts once its generation 0 exists. Jobs run in seed order, so seed 0
completes first. Resumable: rerunning skips finished generations.

Arms: det random, det hal, vnn hal, vnn spread (the det random arm is the no-filter baseline).
Usage: python run_recursive.py <gpu,gpu,...> [seeds] [incoming]   e.g. 0,1,2,3,4 0,1,2 vnn_s0
  incoming: generation-0 runs being trained elsewhere and synced in later; their arms wait for
  them instead of training them here.
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/shapes")
import json
import os
import subprocess
import sys
import threading
import time

HERE = layout.workdir("shapes_study")
PY = sys.executable
G0 = os.path.join(HERE, "runs", "p3")
OUT = os.path.join(HERE, "runs", "recursive")
LOGS = os.path.join(HERE, "logs")
MODELS = {"det": dict(model="unet", micro_batch=32),
          "vnn": dict(model="vnn", learned_var=True, prior_kl=0.01, prior_std=0.3, micro_batch=16, K=8)}
ARMS = [("det", "random"), ("det", "hal"), ("vnn", "hal"), ("vnn", "spread")]


def g0_done(m, s):
    return os.path.exists(os.path.join(G0, f"{m}_s{s}.json"))  # train.py writes the json last


def jobs(seeds, incoming=()):
    out = []
    for s in seeds:
        for m in MODELS:
            if not g0_done(m, s) and f"{m}_s{s}" not in incoming:
                out.append(dict(kind="g0", m=m, s=s, name=f"{m}_s{s}",
                                args=[layout.script("train.py"), json.dumps(dict(name=f"{m}_s{s}", seed=s, save_every=25, **MODELS[m])), G0]))
        for m, f in ARMS:
            name = f"{m}_{f}_s{s}"
            cfg = dict(name=name, seed=s, filter=f, generations=5, g0=os.path.join(G0, f"{m}_s{s}"), **MODELS[m])
            out.append(dict(kind="arm", m=m, s=s, name=name, args=[layout.script("recursive.py"), json.dumps(cfg), OUT]))
    return out


def worker(gpu, q, lock):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    while True:
        with lock:
            if not q:
                return
            # first job whose generation 0 is ready (g0 jobs are always ready) and not being trained elsewhere
            j = next((j for j in q if j["kind"] == "g0" or g0_done(j["m"], j["s"])), None)
            if j:
                q.remove(j)
        if j is None:
            time.sleep(60)
            continue
        with open(os.path.join(LOGS, f"rec_{j['name']}.log"), "a") as fh:
            r = subprocess.run([PY, "-u", *j["args"]], env=env, stdout=fh, stderr=subprocess.STDOUT, cwd=HERE)
        print(f"{'OK ' if r.returncode == 0 else 'FAIL'} gpu{gpu} {j['kind']} {j['name']}", flush=True)


if __name__ == "__main__":
    gpus = [int(g) for g in sys.argv[1].split(",")]
    seeds = [int(s) for s in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0, 1, 2]
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(LOGS, exist_ok=True)
    incoming = sys.argv[3].split(",") if len(sys.argv) > 3 else []
    q, lock = jobs(seeds, incoming), threading.Lock()
    print(f"{len(q)} jobs on GPUs {gpus}: " + ", ".join(j["name"] for j in q), flush=True)
    threads = [threading.Thread(target=worker, args=(g, q, lock)) for g in gpus]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    print("ALL DONE", flush=True)

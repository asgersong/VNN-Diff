"""Job pool for the MNIST recursive-training arms (Phase 4), one job per GPU, at the reduced scale
agreed for the 2080 Tis: ContextUnet n_feat 128 (the authors' "128 ok" setting), 1 seed,
3 generations, the authors' 80k generated / 60k kept per generation.
Generation 0 is shared: runs/g0/<model>_s<seed> is trained first, and every arm of that model
starts from it once its json exists. Resumable.

Arms: det random (no-filter baseline), det hal (the paper's filter), vnn spread.
Usage: python run_recursive.py <gpu,gpu,...> [seeds]   e.g. 6,7 0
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
OUT = os.path.join(HERE, "runs", "recursive")
LOGS = os.path.join(HERE, "logs")
SCALE = dict(n_feat=128, generations=3)
MODELS = {"det": dict(model="unet", micro_batch=256),
          "vnn": dict(model="vnn", prior_kl=0.01, prior_std=0.3, micro_batch=128, K=8)}
ARMS = [("det", "random"), ("det", "hal"), ("vnn", "spread")]


def g0_done(m, s):
    return os.path.exists(os.path.join(G0, f"{m}_s{s}.json"))  # train.py writes the json last


def jobs(seeds):
    out = []
    for s in seeds:
        for m in MODELS:
            if not g0_done(m, s):
                cfg = dict(name=f"{m}_s{s}", seed=s, n_feat=SCALE["n_feat"], **MODELS[m])
                out.append(dict(kind="g0", m=m, s=s, name=f"{m}_s{s}", args=[layout.script("train.py"), json.dumps(cfg), G0]))
        for m, f in ARMS:
            name = f"{m}_{f}_s{s}"
            cfg = dict(name=name, seed=s, filter=f, g0=os.path.join(G0, f"{m}_s{s}"), **SCALE, **MODELS[m])
            out.append(dict(kind="arm", m=m, s=s, name=name, args=[layout.script("recursive.py"), json.dumps(cfg), OUT]))
    return out


def worker(gpu, q, lock):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    while True:
        with lock:
            if not q:
                return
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
    seeds = [int(s) for s in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0]
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(LOGS, exist_ok=True)
    q, lock = jobs(seeds), threading.Lock()
    print(f"{len(q)} jobs on GPUs {gpus}: " + ", ".join(j["name"] for j in q), flush=True)
    threads = [threading.Thread(target=worker, args=(g, q, lock)) for g in gpus]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    print("ALL DONE", flush=True)

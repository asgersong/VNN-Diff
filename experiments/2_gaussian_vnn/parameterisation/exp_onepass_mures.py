"""Added design (lead request): param=mu_res (mu = x_t + f), loss=eps_space.
Part 1: core.run, learned_var=True. Part 2: VNN trunk off and on.
Scheduler: runs on GPUs {0,1,3}, starting a job only when that GPU has < 2 compute
processes (counting everyone's), so shared GPUs never exceed 2 processes.
Usage: python exp_onepass_mures.py
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/gaussians")
import json
import os
import subprocess
import sys
import threading
import time

from launch import done
from exp_onepass import OUT, OUT_VNN, SEEDS, EVALS, HERE

GPUS = [0, 1, 3]
MAX_PER_GPU = 2

jobs = []
for s in SEEDS:
    c = dict(name=f"e_mu_res_eps_space_s{s}", param="mu_res", loss="eps_space", seed=s, evals=EVALS,
             learned_var=True, vlb_weight=1.0, save_model=True)
    jobs.append((c, OUT, "run_one.py"))
    for tr in ("off", "on"):
        c = dict(name=f"vnn_mu_res_eps_space_trunk{tr}_s{s}", param="mu_res", loss="eps_space", trunk=tr, seed=s,
                 evals=EVALS, vlb_weight=1.0, save_model=True)
        jobs.append((c, OUT_VNN, "vnn_model.py"))
jobs = [j for j in jobs if not done(j[0], j[1])]

lock = threading.Lock()
mine = {g: 0 for g in GPUS}  # jobs we started that may not be visible to nvidia-smi yet


def gpu_counts():
    idx = subprocess.run(["nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip().splitlines()
    bus2i = {b.strip(): int(i) for i, b in (l.split(",") for l in idx)}
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_bus_id,pid", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip().splitlines()
    cnt = {i: 0 for i in bus2i.values()}
    for l in apps:
        if l.strip():
            cnt[bus2i[l.split(",")[0].strip()]] += 1
    return cnt


def run_job(c, out, script, gpu, starting):
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    with open(os.path.join(out, "logs", f"{c['name']}.log"), "w") as fh:
        p = subprocess.Popen([sys.executable, "-u", layout.script(script), json.dumps(c), out],
                             env=env, stdout=fh, stderr=subprocess.STDOUT, cwd=HERE)
        time.sleep(30)  # let it register with nvidia-smi
        with lock:
            starting[gpu] -= 1
        r = p.wait()
    print(f"{'OK ' if r == 0 else 'FAIL'} gpu{gpu} {c['name']}", flush=True)


if __name__ == "__main__":
    print(f"{len(jobs)} mu_res jobs to run", flush=True)
    starting = {g: 0 for g in GPUS}
    threads = []
    while jobs:
        cnt = gpu_counts()
        with lock:
            drv_done = "VNN DONE" in open(os.path.join(OUT, "driver.log")).read()  # GPU 3 is the main driver's until then
            free = [g for g in GPUS if cnt.get(g, 0) + starting[g] < MAX_PER_GPU and (g != 3 or drv_done)]
            if free:
                g = free[0]
                starting[g] += 1
        if free:
            c, out, script = jobs.pop(0)
            print(f"start gpu{g} {c['name']}", flush=True)
            th = threading.Thread(target=run_job, args=(c, out, script, g, starting))
            th.start()
            threads.append(th)
            time.sleep(5)
        else:
            time.sleep(30)
    for th in threads:
        th.join()
    print("MURES DONE", flush=True)

"""Run exp_phase1 in one job pool: train each model, then score it with spread_halluc.py on its
3,000-epoch checkpoint and its final model (into <out>/spread_paper/). Resumable.
Usage: python run_phase1.py <gpu:slots,...>   e.g. 3:8
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("experiments/2_gaussian_vnn/prior_and_detection", "vnndiff/gaussians")
import os
import queue
import subprocess
import sys
import threading

import exp_phase1 as P
import run_vb_kl_all as pool
from launch import done

OUT_OF = {c["name"]: out for out, cs in P.JOBS for c in cs}


def spread_jobs(c, out):
    n, K = P.SPREAD[c["dataset"]]
    K = K if c.get("runner") == "vnn" else 1
    jobs = []
    for ep in P.SPREAD_AT:
        suffix = "" if ep == c["evals"][-1] else f"_e{ep}"
        dst = os.path.join(out, "spread_paper", f"{c['name']}{suffix}.json")
        if not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            jobs.append(("spread", dict(c, name=c["name"] + suffix + "_paper"), out,
                         [layout.script("spread_halluc.py"), os.path.join(out, f"{c['name']}{suffix}.pt"),
                          os.path.join(out, f"{c['name']}.json"), dst, str(n), str(K)]))
    return jobs


def on_trained(c, out=None):
    for j in spread_jobs(c, OUT_OF[c["name"]]):
        pool.put(j)


def worker(gpu, retries=1):
    """pool.worker, except that every trained model (deterministic ones too) gets its spread jobs,
    and a failed job (e.g. out of memory on a shared card) is retried."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    while True:
        with pool.lock:
            if pool.pending[0] == 0:
                return
        try:
            kind, c, out, args = pool.q.get(timeout=10)
        except queue.Empty:
            continue
        os.makedirs(os.path.join(out, "logs"), exist_ok=True)
        log = os.path.join(out, "logs", f"{c['name']}{'_spread' if kind == 'spread' else ''}.log")
        for attempt in range(retries + 1):
            with open(log, "w") as fh:
                r = subprocess.run([pool.PY, "-u", *args], env=env, stdout=fh, stderr=subprocess.STDOUT, cwd=pool.HERE)
            print(f"{'OK ' if r.returncode == 0 else 'FAIL'} gpu{gpu} {kind} {c['name']}"
                  f"{f' (attempt {attempt + 1})' if attempt else ''}", flush=True)
            if r.returncode == 0:
                break
        if r.returncode == 0 and kind == "train":
            on_trained(c)
        with pool.lock:
            pool.pending[0] -= 1


if __name__ == "__main__":
    slots = [(int(g), int(n)) for g, n in (x.split(":") for x in sys.argv[1].split(","))]
    for out, cs in P.JOBS:
        os.makedirs(out, exist_ok=True)
        for c in cs:
            if not done(c, out):
                pool.put(pool.train_job(c, out))
            else:
                on_trained(c)
    print(f"{pool.pending[0]} jobs queued on {slots}", flush=True)
    threads = [threading.Thread(target=worker, args=(g,)) for g, n in slots for _ in range(n)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    print("ALL DONE", flush=True)

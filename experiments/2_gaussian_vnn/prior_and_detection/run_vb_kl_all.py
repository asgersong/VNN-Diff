"""Run every VB / prior-KL investigation in one job pool: exp_vb, exp_vnn_kl stage1, stage2,
stage3 and confirm, then spread_halluc.py on each trunk-on VNN as soon as its training finishes.
Resumable: finished runs and existing spread JSONs are skipped.
Usage: python run_vb_kl_all.py <gpu:slots,...>   e.g. 0:3,1:4,2:3,3:3
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/gaussians")
import json
import os
import queue
import subprocess
import sys
import threading

import exp_vb
import exp_vnn_kl
from launch import done

HERE = layout.workdir("param_study")
PY = sys.executable

q = queue.Queue()
pending = [0]
lock = threading.Lock()


def put(job):
    with lock:
        pending[0] += 1
    q.put(job)


def spread_job(c, out):
    d = os.path.join(out, "spread")
    dst = os.path.join(d, f"{c['name']}.json")
    if os.path.exists(dst):
        return None
    os.makedirs(d, exist_ok=True)
    return ("spread", c, out, [layout.script("spread_halluc.py"), os.path.join(out, f"{c['name']}.pt"),
                               os.path.join(out, f"{c['name']}.json"), dst])


def on_trained(c, out):
    """Queue the follow-up jobs of a finished training. Other drivers replace this."""
    j = spread_job(c, out)
    if j:
        put(j)


def train_job(c, out):
    script = "vnn_model.py" if c.get("runner") == "vnn" else "run_one.py"
    return ("train", c, out, [layout.script(script), json.dumps(c), out])


def worker(gpu):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    while True:
        with lock:
            if pending[0] == 0:
                return
        try:
            kind, c, out, args = q.get(timeout=10)
        except queue.Empty:
            continue
        os.makedirs(os.path.join(out, "logs"), exist_ok=True)
        log = os.path.join(out, "logs", f"{c['name']}{'_spread' if kind == 'spread' else ''}.log")
        with open(log, "w") as fh:
            r = subprocess.run([PY, "-u", *args], env=env, stdout=fh, stderr=subprocess.STDOUT, cwd=HERE)
        print(f"{'OK ' if r.returncode == 0 else 'FAIL'} gpu{gpu} {kind} {c['name']}", flush=True)
        if r.returncode == 0 and kind == "train" and c.get("runner") == "vnn" and c.get("trunk") == "on":
            on_trained(c, out)
        with lock:
            pending[0] -= 1


if __name__ == "__main__":
    slots = [(int(g), int(n)) for g, n in (x.split(":") for x in sys.argv[1].split(","))]
    jobs = [(c, exp_vnn_kl.OUT) for c in exp_vnn_kl.stage1 + exp_vnn_kl.stage2 + exp_vnn_kl.stage3
                                       + exp_vnn_kl.confirm] + \
           [(c, exp_vb.OUT) for c in exp_vb.configs]
    for c, out in jobs:
        if not done(c, out):
            put(train_job(c, out))
        elif c.get("runner") == "vnn":
            j = spread_job(c, out)
            if j:
                put(j)
    print(f"{pending[0]} jobs queued on {slots}", flush=True)
    threads = [threading.Thread(target=worker, args=(g,)) for g, n in slots for _ in range(n)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    print("ALL DONE", flush=True)

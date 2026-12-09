"""Dispatch a list of configs across GPUs with a job queue. Resumable: a run whose
JSON already holds every requested eval is skipped."""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import json
import os
import queue
import subprocess
import sys
import threading

HERE = layout.workdir("param_study")
PY = sys.executable


def done(cfg, out_dir):
    p = os.path.join(out_dir, f"{cfg['name']}.json")
    if not os.path.exists(p):
        return False
    with open(p) as fh:
        got = {e["epoch"] for e in json.load(fh)["evals"]}
    return set(cfg["evals"]) <= got


def launch(configs, out_dir, gpus, slots=2):
    os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
    q = queue.Queue()
    for c in configs:
        if not done(c, out_dir):
            q.put(c)
    print(f"{q.qsize()} of {len(configs)} configs to run on GPUs {gpus} x {slots} slots", flush=True)

    def worker(gpu):
        while True:
            try:
                c = q.get_nowait()
            except queue.Empty:
                return
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
            with open(os.path.join(out_dir, "logs", f"{c['name']}.log"), "w") as fh:
                script = "vnn_model.py" if c.get("runner") == "vnn" else "run_one.py"
                r = subprocess.run([PY, "-u", layout.script(script), json.dumps(c), out_dir],
                                   env=env, stdout=fh, stderr=subprocess.STDOUT)
            print(f"{'OK ' if r.returncode == 0 else 'FAIL'} gpu{gpu} {c['name']}", flush=True)

    threads = [threading.Thread(target=worker, args=(g,)) for g in gpus for _ in range(slots)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    print("ALL DONE", flush=True)

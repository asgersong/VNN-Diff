"""One-pass mean+variance study. Part 1: deterministic core.Denoiser with learned
variance (core.run via launch). Part 2: VNN backbone (vnn_model.run_vnn).
Usage: python exp_onepass.py [part1|part2|all]   (GPU 3 only, 2 slots)
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/gaussians")
import json
import os
import queue
import subprocess
import sys
import threading

from launch import launch, done

HERE = layout.workdir("param_study")
OUT = os.path.join(HERE, "results/e_onepass")
OUT_VNN = os.path.join(OUT, "vnn")
SEEDS = [0, 1, 2]
EVALS = [300, 1000, 3000]
GPU, SLOTS = 3, 2

P1 = [("a", "eps", "native"), ("b", "mu", "eps_space"), ("c", "mu", "native"), ("d", "mu_skipA", "eps_space")]
part1 = [dict(name=f"{tag}_{p}_{l}_s{s}", param=p, loss=l, seed=s, evals=EVALS, learned_var=True,
              vlb_weight=1.0, save_model=True) for s in SEEDS for tag, p, l in P1]

P2 = [("eps", "native", "off"), ("eps", "native", "on"), ("mu", "eps_space", "off")]
part2 = [dict(name=f"vnn_{p}_{l}_trunk{tr}_s{s}", param=p, loss=l, trunk=tr, seed=s, evals=EVALS,
              vlb_weight=1.0, save_model=True) for s in SEEDS for p, l, tr in P2]


def launch_vnn(configs, out_dir):
    os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
    q = queue.Queue()
    for c in configs:
        if not done(c, out_dir):
            q.put(c)
    print(f"{q.qsize()} of {len(configs)} vnn configs to run", flush=True)

    def worker():
        while True:
            try:
                c = q.get_nowait()
            except queue.Empty:
                return
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(GPU))
            with open(os.path.join(out_dir, "logs", f"{c['name']}.log"), "w") as fh:
                r = subprocess.run([sys.executable, "-u", layout.script("vnn_model.py"), json.dumps(c), out_dir],
                                   env=env, stdout=fh, stderr=subprocess.STDOUT, cwd=HERE)
            print(f"{'OK ' if r.returncode == 0 else 'FAIL'} {c['name']}", flush=True)

    ths = [threading.Thread(target=worker) for _ in range(SLOTS)]
    for th in ths:
        th.start()
    for th in ths:
        th.join()
    print("VNN DONE", flush=True)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("part1", "all"):
        launch(part1, OUT, gpus=[GPU], slots=SLOTS)
    if which in ("part2", "all"):
        launch_vnn(part2, OUT_VNN)

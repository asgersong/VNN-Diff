"""Job pool for the MNIST recursive arms with the bottleneck VNN (noise="mid", one noisy layer at up0), the VNN
that matches the det model at generation 0 (FID 5.89 against 5.73 on seed 0). Same scale and protocol as
run_recursive.py, which it reuses: n_feat 128, 3 generations, 80k generated / 60k kept.
Generation 0 is runs/g0/<model>_s<seed> (det_s<n>, vnn_mid_s<n>), output in runs/recursive_mid.
Arms, in launch order: det hal, vnn_mid spread, det random, vnn_mid hal, vnn_mid random.
Each GPU first waits for the tmux session given for it to end, so jobs can be queued behind other work.
Usage: python run_recursive_mid.py <gpu[:session],...> [seeds]   e.g. 3:rm_mid_hal_s1,4,5 1
"""
import os
import subprocess
import sys
import threading
import time

import run_recursive as rr

TMUX = os.path.expanduser("~/miniforge3/bin/tmux")
rr.OUT = os.path.join(rr.HERE, "runs", "recursive_mid")
rr.MODELS = {"det": dict(model="unet", micro_batch=256),
             "vnn_mid": dict(model="vnn", noise="mid", prior_kl=0.01, prior_std=0.3, micro_batch=128, K=8,
                             sample_batch=250)}
rr.ARMS = [("det", "hal"), ("vnn_mid", "spread"), ("det", "random"), ("vnn_mid", "hal"), ("vnn_mid", "random")]


def waiting_worker(gpu, session, q, lock):
    while session and subprocess.run([TMUX, "has-session", "-t", session], capture_output=True).returncode == 0:
        time.sleep(300)
    print(f"gpu{gpu} free, starting", flush=True)
    rr.worker(gpu, q, lock)


if __name__ == "__main__":
    gpus = [(int(g.split(":")[0]), g.split(":")[1] if ":" in g else None) for g in sys.argv[1].split(",")]
    seeds = [int(s) for s in sys.argv[2].split(",")] if len(sys.argv) > 2 else [1]
    os.makedirs(rr.OUT, exist_ok=True)
    os.makedirs(rr.LOGS, exist_ok=True)
    q, lock = rr.jobs(seeds), threading.Lock()
    print(f"{len(q)} jobs on GPUs {gpus}: " + ", ".join(j["name"] for j in q), flush=True)
    threads = [threading.Thread(target=waiting_worker, args=(g, s, q, lock)) for g, s in gpus]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    print("ALL DONE", flush=True)

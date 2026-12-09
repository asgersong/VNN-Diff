"""Run the 10,000-epoch checks in one job pool: the prior VNN (exp_vnn_kl long, with
spread_halluc.py after each training) first, then exp_vb_10k. Resumable.
Usage: python run_10k.py <gpu:slots,...>   e.g. 0:6,1:6,2:6,3:6
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/gaussians")
import sys
import threading

import exp_vb_10k
import exp_vnn_kl
import run_vb_kl_all as pool
from launch import done

if __name__ == "__main__":
    slots = [(int(g), int(n)) for g, n in (x.split(":") for x in sys.argv[1].split(","))]
    jobs = [(c, exp_vnn_kl.LONG_OUT) for c in exp_vnn_kl.long] + [(c, exp_vb_10k.OUT) for c in exp_vb_10k.configs]
    for c, out in jobs:
        if not done(c, out):
            pool.put(pool.train_job(c, out))
        elif c.get("runner") == "vnn":
            j = pool.spread_job(c, out)
            if j:
                pool.put(j)
    print(f"{pool.pending[0]} jobs queued on {slots}", flush=True)
    threads = [threading.Thread(target=pool.worker, args=(g,)) for g, n in slots for _ in range(n)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    print("ALL DONE", flush=True)

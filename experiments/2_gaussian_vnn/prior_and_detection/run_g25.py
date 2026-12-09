"""Run exp_g25_prior in one job pool: train each model, then score the VNN spread with
spread_halluc.py on its 3,000-epoch checkpoint and its final model. Resumable.
Usage: python run_g25.py <gpu:slots,...>   e.g. 0:4,1:4,2:4,3:4
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/gaussians")
import os
import sys
import threading

import exp_g25_prior as G
import run_vb_kl_all as pool
from launch import done

OUT = G.OUT


def spread_jobs(c):
    jobs = []
    for ep in G.SPREAD_AT:
        suffix = "" if ep == c["evals"][-1] else f"_e{ep}"
        dst = os.path.join(OUT, "spread", f"{c['name']}{suffix}.json")
        if not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            jobs.append(("spread", dict(c, name=c["name"] + suffix), OUT,
                         [layout.script("spread_halluc.py"), os.path.join(OUT, f"{c['name']}{suffix}.pt"),
                          os.path.join(OUT, f"{c['name']}.json"), dst, str(G.SPREAD_N), str(G.SPREAD_K)]))
    return jobs


def on_trained(c, out=OUT):
    for j in spread_jobs(c):
        pool.put(j)


if __name__ == "__main__":
    slots = [(int(g), int(n)) for g, n in (x.split(":") for x in sys.argv[1].split(","))]
    for c in G.configs:
        if not done(c, OUT):
            pool.put(pool.train_job(c, OUT))
        else:
            on_trained(c)
    pool.on_trained = on_trained
    print(f"{pool.pending[0]} jobs queued on {slots}", flush=True)
    threads = [threading.Thread(target=pool.worker, args=(g,)) for g, n in slots for _ in range(n)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    print("ALL DONE", flush=True)

"""K-pass training of the Gaussian25 VNN, the form used on SIMPLE SHAPES (report Eq. eq:loss_k, ledger C10).

Added on 12 December after the Shapes K series. Recipe of ledger B2 (exp_g25_prior.py, setting
"_kl0.01_sp0.3"): epsilon prediction, learned variance head (hybrid loss, vlb_weight 1), prior KL 0.01 with prior std
0.3 on the trunk activations, 100k points, batch 10k, Adam 1e-3, 10,000 epochs, noise in every trunk layer.
One change: in training each noisy example is passed through the network K times with independent trunk noise, and
the loss (eps error and L_vb) is computed on the MEAN of the K outputs (both heads). The prior term is taken over the
activations of all K passes. There is no term on the spread. K = 1 is the B2 recipe (same random-number use as
vnn_model.run_vnn, which checks the wrapper). Sampling, the evaluations and the spread scoring (spread_halluc.py,
16 passes) use one pass per step and do not depend on K.

The network has no skip path around the noise (unlike the SIMPLE SHAPES U-Net), so the spread reaches the output.
Expectation, written before the runs: averaging K passes before the loss divides the penalty on the spread by K
(report Eq. eq:decomp), so the spread should grow with K. Whether detection gains is open.

Implementation: vnn_model.run_vnn unchanged. make_vnn is replaced by a subclass whose forward runs the K passes in
training mode only (one pass in eval mode), and core.loss_fn is wrapped to log the variance over the passes.

Usage: python kpass_g25.py train '<cfg json>' <out_dir>          one run (GPU via CUDA_VISIBLE_DEVICES)
       python kpass_g25.py pool <gpu:slots,...> [smoke]            all runs + spread scoring, resumable
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/gaussians", "experiments/2_gaussian_vnn/prior_and_detection")
import json
import os
import queue
import subprocess
import sys
import threading

import torch

import core
import vnn_model
import exp_vnn_kl as E

HERE = layout.workdir("param_study")
OUT = os.path.join(HERE, "results", "e_g25_kpass")
KS, SEEDS = [1, 3, 8], [0, 1, 2]
SPREAD_AT, SPREAD_N, SPREAD_K = [3000, 10000], 30000, 16


def cfg_for(K, s, smoke=False):
    c = dict(runner="vnn", trunk="on", param="eps", seed=s, dataset="gaussian25", batch_size=10000, n_samples=100000,
             evals=[1000, 3000, 10000], save_at=[3000], save_model=True, **E.LOSSES["eps_hybrid"],
             prior_mode=E.PRIOR_MODE, prior_kl=0.01, prior_std=0.3, train_K=K,
             name=f"g25_kpass{K}_s{s}")
    if smoke:
        c.update(evals=[2, 3], save_at=[2], n_samples=2000, name=c["name"] + "_smoke")
    return c


CONFIGS = [cfg_for(K, s) for s in SEEDS for K in KS]


class KPassVNN(vnn_model.VNNDenoiser):
    def __init__(self, *a, train_K=1, **k):
        super().__init__(*a, **k)
        self.train_K, self.last_spread = train_K, None

    def forward(self, x, t):
        K = self.train_K
        if not self.training or K == 1:
            return super().forward(x, t)
        out = super().forward(x.repeat(K, 1), t.repeat(K)).view(K, len(x), -1)
        self.last_spread = out[..., :self.dim].detach().var(0).mean().item()   # variance over passes, eps head
        return out.mean(0)


def make_vnn_k(cfg):
    return KPassVNN(d_in=core.data_dim(cfg), mid=cfg.get("mid", 128), n_layers=cfg.get("n_layers", 3),
                    share_layers=cfg.get("share_layers", True), trunk=cfg["trunk"],
                    learned_var=cfg.get("learned_var", True), train_K=cfg.get("train_K", 1))


def train(cfg, out_dir):
    holder = {}
    orig_make, orig_loss = vnn_model.make_vnn, core.loss_fn

    def make(c):
        holder["m"] = make_vnn_k(c)
        return holder["m"]

    def loss(*a, **k):
        l, st = orig_loss(*a, **k)
        if holder["m"].last_spread is not None:
            st["spread"] = holder["m"].last_spread
        return l, st

    vnn_model.make_vnn, core.loss_fn = make, loss
    try:
        return vnn_model.run_vnn(cfg, out_dir, device="cuda:0")
    finally:
        vnn_model.make_vnn, core.loss_fn = orig_make, orig_loss


def done(c, out):
    p = os.path.join(out, c["name"] + ".json")
    return os.path.exists(p) and os.path.exists(os.path.join(out, c["name"] + ".pt")) and \
        set(c["evals"]) <= {e["epoch"] for e in json.load(open(p))["evals"]}


def pool(slots, smoke=False):
    out = OUT + ("_smoke" if smoke else "")
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    os.makedirs(os.path.join(out, "spread"), exist_ok=True)
    cfgs = [cfg_for(K, s, smoke) for s, K in ([(9, 3), (9, 8)] if smoke else [(s, K) for K in sorted(KS, reverse=True) for s in SEEDS])]
    at = [2, 3] if smoke else SPREAD_AT
    n, k = (2000, 4) if smoke else (SPREAD_N, SPREAD_K)
    q, lock = queue.Queue(), threading.Lock()

    def spread_jobs(c):
        jobs = []
        for ep in at:
            suffix = "" if ep == c["evals"][-1] else f"_e{ep}"
            dst = os.path.join(out, "spread", c["name"] + suffix + ".json")
            if not os.path.exists(dst):
                jobs.append(("spread " + c["name"] + suffix, [layout.script("spread_halluc.py"),
                             os.path.join(out, c["name"] + suffix + ".pt"), os.path.join(out, c["name"] + ".json"),
                             dst, str(n), str(k)], None))
        return jobs

    for c in cfgs:
        if done(c, out):
            for j in spread_jobs(c):
                q.put(j)
        else:
            q.put(("train " + c["name"], [os.path.abspath(__file__), "train", json.dumps(c), out], c))
    print(f"{q.qsize()} jobs on {slots}", flush=True)

    def worker(gpu):
        while True:
            try:
                name, args, c = q.get(timeout=5)
            except queue.Empty:
                with lock:
                    if q.empty() and not busy[0]:
                        return
                continue
            with lock:
                busy[0] += 1
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1")
            with open(os.path.join(out, "logs", name.replace(" ", "_") + ".log"), "w") as fh:
                r = subprocess.run([sys.executable, "-u"] + args, env=env, stdout=fh, stderr=subprocess.STDOUT, cwd=HERE)
            print(f"{'OK ' if r.returncode == 0 else 'FAIL'} gpu{gpu} {name}", flush=True)
            if r.returncode == 0 and c is not None:
                for j in spread_jobs(c):
                    q.put(j)
            with lock:
                busy[0] -= 1

    busy = [0]
    threads = [threading.Thread(target=worker, args=(g,)) for g, m in slots for _ in range(m)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(json.loads(sys.argv[2]), sys.argv[3])
    else:
        pool([(int(g), int(m)) for g, m in (x.split(":") for x in sys.argv[2].split(","))],
             smoke=len(sys.argv) > 3 and sys.argv[3] == "smoke")

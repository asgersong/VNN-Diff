"""Recursive training on Gaussian25 with VNNs trained on the mean of K = 8 passes (report Eq. eq:loss_k).

Added on 12 December: the protocol of exp_recursive.py (T = 500, 100k training points,
102,500 samples per generation, keep 100,000, 10,000 epochs per generation, batch 10k, 5 generations, fresh model each
generation) with the VNN of exp_recursive.py (eps, hybrid loss, prior KL 0.01 with prior std 0.3), but every generation trained with
the K-pass loss of kpass_g25.py (train_K = 8). Sampling and scoring are unchanged (one pass per step, spread over
16 passes in the window t <= 8), so the arms compare with the "vnn" arms of exp_recursive.py on the same seed.

One seed (seed 0, for lack of time), two arms that share generation 0:
  vnnk8 spread   keep the 100,000 points with the lowest x0 spread
  vnnk8 random   random 100,000 points (the control for drift without filtering)
Run on the A40s: set NVIDIA_TF32_OVERRIDE=0 (lane script), the spread is lost to TF32 rounding otherwise.

Usage: python exp_recursive_kpass.py arm <filter> <seed> <gpu>    one arm, resumable (generation 0 shared via a lock)
       python exp_recursive_kpass.py --smoke <gpu>                both arms, 2 generations, 300 epochs, 10k points
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("experiments/1_reproduction/gaussians", "experiments/4_recursive_training/gaussians")
import os
import sys

import exp_phase1 as P
import exp_recursive as R

MODEL = "vnnk8"
R.MODELS[MODEL] = dict(P.VNN, **P.PRIOR, train_K=8)
R.TRAIN[MODEL] = ["kpass_g25.py", "train"]
OUT = os.path.join(R.HERE, "results", "recursive_kpass")

if __name__ == "__main__":
    if sys.argv[1] == "--smoke":
        d = os.path.join(R.HERE, "results", "_validate", "recursive_kpass")
        R.pool([(MODEL, "spread", 0), (MODEL, "random", 0)], [(int(sys.argv[2]), 2)], d=d,
               G=2, epochs=300, n_sample=10_250, n_keep=10_000, n_data=10_000)
        print("SMOKE DONE", flush=True)
    elif sys.argv[1] == "arm":
        filt, s, gpu = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
        os.makedirs(OUT, exist_ok=True)
        R.arm(MODEL, filt, s, d=OUT, gpu=gpu)
        print(f"ARM DONE {MODEL}_{filt}_s{s}", flush=True)

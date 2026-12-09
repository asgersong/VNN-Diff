"""Sample a K-pass-trained model under different uses of its noise and label the samples.

Modes: one   = one noisy pass per step (what train.sample_and_score does)
       off   = noise switched off
       kmean = the mean of K passes per step (encoder shared, as in training)
All modes start from the same x_T (the generator train.sample_and_score uses, same batch size).
Usage: python sample_modes.py <run_dir> <name> <mode> [n] [K]   writes <run_dir>/<name>_mode_<mode>.json/.npz
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/shapes")
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

import train_k
from train_k import train, labels  # noqa: F401  (train_k puts shapes_study on the path)
from diffusion import GaussianDiffusion, to_uint8


class KMean(nn.Module):
    def __init__(self, model, K):
        super().__init__()
        self.model, self.K = model, K

    def forward(self, x, t, y=None):
        # chunks of 25 images: 100 x K passes at once does not fit on an 11 GB card
        return torch.cat([train_k.forward_k(self.model, x[i:i + 25], t[i:i + 25], self.K).mean(0)
                          for i in range(0, len(x), 25)])


def main():
    run_dir, name, mode = sys.argv[1:4]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 300
    K = int(sys.argv[5]) if len(sys.argv) > 5 else 8
    cfg = {**train_k.DEFAULTS, **json.load(open(os.path.join(run_dir, f"{name}.json")))["config"]}
    model = train.make_model(cfg).to("cuda:0")
    model.noise = cfg["noise"]
    model.load_state_dict(torch.load(os.path.join(run_dir, f"{name}.pt"), map_location="cuda:0"))
    if mode == "off":
        model.set_live(False)
    net = KMean(model, K) if mode == "kmean" else model
    diff = GaussianDiffusion(1000, "cuda:0")
    g = torch.Generator(device="cuda:0").manual_seed(cfg["seed"] + 10_000)
    b, xs = cfg["sample_batch"], []
    for i in range(0, n, b):
        xT = torch.randn(min(b, n - i), 1, 64, 64, generator=g, device="cuda:0")
        x, _ = diff.sample(net, xT, cfg["steps"], tuple(cfg["window"]), K=0)
        xs.append(to_uint8(x))
        print(f"  {mode}: sampled {i + len(x)}/{n}", flush=True)
    X = np.concatenate(xs)
    lab = labels.label(X)
    summ = labels.summary(lab)
    json.dump({"name": name, "mode": mode, "n": n, "K": K, "labels": summ},
              open(os.path.join(run_dir, f"{name}_mode_{mode}.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(run_dir, f"{name}_mode_{mode}.npz"), X=X, **{f"lab_{k}": v for k, v in lab.items()})
    print(f"[{name} {mode}] " + " ".join(f"{k} {100 * v:.1f}%" for k, v in summ.items() if isinstance(v, float)))


if __name__ == "__main__":
    main()

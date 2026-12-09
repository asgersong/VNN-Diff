"""How far noise at each block of the trained det ContextUnet moves its eps prediction.
For each block, add Gaussian noise of 10% of that block's own activation std to its output and report the rms change
of the output (output rms is about 1), at several t. Picks where a VNN's noise can reach the output.
Usage: python sensitivity.py <run prefix, e.g. runs/g0/det_s0>"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/mnist")
import json
import sys

import numpy as np
import torch

import train
from ddpm import DDPM

dev = "cuda:0"
cfg = {**train.DEFAULTS, **json.load(open(sys.argv[1] + ".json"))["config"]}
model = train.make_model(cfg).to(dev)
model.load_state_dict(torch.load(sys.argv[1] + ".pt", map_location=dev))
model.eval()
ddpm = DDPM(device=dev)
D = np.load(cfg["data"])
x0 = torch.as_tensor(D["X"][:512], dtype=torch.float32, device=dev)[:, None] / 255.0 * 2 - 1
c = torch.as_tensor(D["Y"][:512], dtype=torch.long, device=dev)
mask = torch.zeros(len(c), device=dev)
net = model
blocks = ["init_conv", "down1", "down2", "timeembed1", "contextembed1", "up0", "up1", "up2", "out.0"]
g = torch.Generator(device=dev).manual_seed(0)
for tv in (10, 100, 250, 400):
    t = torch.full((len(c),), tv, device=dev)
    eps = torch.randn(x0.shape, generator=g, device=dev)
    xt = ddpm.s["sqrtab"][tv] * x0 + ddpm.s["sqrtmab"][tv] * eps
    with torch.no_grad():
        base = net(xt, c, t / ddpm.T, mask)
        row = []
        for b in blocks:
            mod = net.get_submodule(b)
            h = mod.register_forward_hook(lambda m, i, o: o + 0.1 * o.std() * torch.randn_like(o))
            torch.manual_seed(1)
            d = (net(xt, c, t / ddpm.T, mask) - base).pow(2).mean().sqrt().item()
            h.remove()
            row.append(f"{b} {d:.1e}")
    print(f"t={tv} out rms {base.pow(2).mean().sqrt().item():.2f} | " + "  ".join(row), flush=True)

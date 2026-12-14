"""Check that forward_k (train_k.py) gives what K separate calls of the model give, on the CPU with the weights of
kmean8_s0 (bottleneck noise). Three tests:
 1. noise off, eval mode: each of the K passes equals one ordinary forward pass (the shared encoder is exact).
 2. noise on, eval mode: mean and standard deviation over K passes from forward_k against K separate calls.
 3. noise off, training mode (dropout active): the K passes of forward_k are identical to each other (shared mask),
    while K copies through ordinary dropout are not.
Usage: CUDA_VISIBLE_DEVICES= python check_forward_k.py"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/shapes")
import os, sys
import torch, torch.nn as nn
HERE = layout.workdir("overnight/ktrain")
import train_k as tk
import vnn_unet

torch.set_num_threads(8); torch.manual_seed(0)
model = tk.share_dropout(vnn_unet.VNNUNet(learned_var=True, noise="middle")); model.noise = "middle"   # as train_k.py sets it
w = f"{HERE}/kmean/runs/kmean8_s0.pt"
sd = torch.load(w, map_location="cpu"); sd = sd.get("model", sd)
print("weights:", w, model.load_state_dict(sd))
N, K = 2, 64
x = torch.randn(N, 1, 64, 64); t = torch.tensor([150.0, 800.0])
with torch.no_grad():
    model.eval(); model.set_live(False)
    ref = model(x, t); out = tk.forward_k(model, x, t, 3)
    print(f"1. noise off, eval: max |forward_k - single pass| = {(out - ref[None]).abs().max():.2e} (output rms {ref.pow(2).mean().sqrt():.3f})")
    model.set_live(True)
    a = tk.forward_k(model, x, t, K)[:, :, :1]
    b = torch.stack([model(x, t) for _ in range(K)])[:, :, :1]
    sa, sb = a.std(0), b.std(0)
    print(f"2. noise on, eval, K = {K}: rms of std over passes  forward_k {sa.pow(2).mean().sqrt():.3e}  separate calls {sb.pow(2).mean().sqrt():.3e}"
          f"  ratio per input {[round(float(sa[i].pow(2).mean().sqrt() / sb[i].pow(2).mean().sqrt()), 3) for i in range(N)]}")
    z = (a.mean(0) - b.mean(0)) / ((sa ** 2 + sb ** 2) / K).sqrt()      # per pixel, should be standard normal
    print(f"   difference of the two means in units of its standard error, per pixel: mean {z.mean():+.3f}, std {z.std():.3f}, "
          f"share above 3 in size {100 * (z.abs() > 3).float().mean():.2f}% (0.27% for a normal)")
    print(f"   rms difference of the means {(a.mean(0) - b.mean(0)).pow(2).mean().sqrt():.2e}, expected {((sa ** 2 + sb ** 2) / K).mean().sqrt():.2e}")
    model.train(); model.set_live(False)
    c = tk.forward_k(model, x, t, 8)[:, :, :1]
    print(f"3. noise off, training mode, shared dropout: rms of std over 8 passes = {c.std(0).pow(2).mean().sqrt():.2e}")
    for m in model.modules():                      # ordinary dropout: each copy draws its own mask
        if isinstance(m, tk.SharedDropout):
            m.forward = (lambda p: (lambda h: nn.functional.dropout(h, p, True)))(m.p)
    d = tk.forward_k(model, x, t, 8)[:, :, :1]
    print(f"   same with ordinary dropout (a mask per copy):       rms of std over 8 passes = {d.std(0).pow(2).mean().sqrt():.2e}")

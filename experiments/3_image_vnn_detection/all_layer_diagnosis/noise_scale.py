"""Per-layer noise magnitude of the Shapes VNN, and the denoising error with noise on and off.

For x_t = q_sample(x0, t) from training images at several t: record (m, s) for every Noisy layer and
report rms(s)/rms(m) and mean|s|; also eps-MSE of the det model, the VNN live, the VNN with noise off,
and the across-draw std of the VNN's x0 prediction. Writes out/noise_scale.json.
Usage: python noise_scale.py [device] [n_images]
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/shapes")
import json
import os
import sys

import numpy as np
import torch

import ablate
from diffusion import GaussianDiffusion, u3

dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 16
ablate.DEV = dev
torch.manual_seed(0)
X = np.load(os.path.join(ablate.SS, "data", "train.npz"))["X"][:n]
x0 = torch.as_tensor(X, dtype=torch.float32, device=dev)[:, None] / 255.0 * 2 - 1
vnn = ablate.load_vnn("vnn_s0.pt")
det = ablate.load_det("det_s0.pt")
diff = GaussianDiffusion(1000, dev)
names = [nm for nm, m in vnn.named_modules() if isinstance(m, ablate.vnn_unet.Noisy)]
res = {"names": names, "t": {}}
with torch.no_grad():
    for t in [10, 100, 300, 500, 700, 800, 900, 990]:
        tt = torch.full((n,), t, device=dev, dtype=torch.long)
        torch.manual_seed(t)
        xt, eps = diff.q_sample(x0, tt)
        ab = diff.s["alpha_bar"][tt]
        to_x0 = lambda e: ((xt - u3((1 - ab).sqrt()) * e) / u3(ab.sqrt())).clamp(-1, 1)
        acts = vnn.record(True)
        out = vnn(xt, tt)
        vnn.record(False)
        ratio = [float(s.pow(2).mean().sqrt() / m.pow(2).mean().sqrt()) for m, s in acts]
        sabs = [float(s.abs().mean()) for _, s in acts]
        mabs = [float(m.abs().mean()) for m, _ in acts]
        draws = torch.stack([vnn(xt, tt)[:, :1] for _ in range(4)])
        vnn.set_live(False)
        off = vnn(xt, tt)
        vnn.set_live(True)
        d = det(xt, tt)
        r = {
            "mse_det": float(((d - eps) ** 2).mean()),
            "mse_vnn_live": float(((draws - eps) ** 2).mean()),
            "mse_vnn_off": float(((off[:, :1] - eps) ** 2).mean()),
            "eps_draw_std": float(draws.std(0).mean()),
            "x0_draw_std": float(torch.stack([to_x0(e) for e in draws]).std(0).mean()),
            "x0_err_det": float((to_x0(d) - x0).abs().mean()),
            "x0_err_vnn_live": float((to_x0(draws[0]) - x0).abs().mean()),
            "x0_err_vnn_off": float((to_x0(off[:, :1]) - x0).abs().mean()),
            "var_frac_mean": float(((out[:, 1:] + 1) / 2).mean()),
            "ratio": ratio, "s_abs": sabs, "m_abs": mabs,
        }
        res["t"][t] = r
        q = np.quantile(ratio, [0.1, 0.5, 0.9])
        print(t, {k: round(v, 5) for k, v in r.items() if not isinstance(v, list)},
              "s/m q10/50/90", np.round(q, 3), "median|s|", round(float(np.median(sabs)), 3), flush=True)
json.dump(res, open(os.path.join(ablate.OUT, "noise_scale.json"), "w"))

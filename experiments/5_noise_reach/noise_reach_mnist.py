"""MNIST counterpart of experiments/5_noise_reach/noise_inert.py (RESULTS F1).

CPU only, single denoising passes. Generated MNIST images of a generation-1 bottleneck VNN (vnn_mid_s<seed>) are
forward-noised to the post-hoc filter window t = 200, 205, ..., 245 (of T = 500, the window every MNIST arm uses) and
passed through the VNN and the det model of the same seed, with the labels the images were generated for and no
guidance mask, exactly as ddpm.posthoc does (x0 = (x_t - sqrt(1-ab) eps) / sqrt(ab), not clamped; clamped values are
reported next to them). rms change of the predicted x0, pixel range [-1, 1]:
  vnn_redraw     VNN, new activation-noise draw, same x_t   (what the VNN spread measures)
  vnn_off        VNN, activation noise switched off against one noisy pass
  vnn_zero_up0 / det_zero_up0   output of up0 (the layer that expands the bottleneck, the noisy layer) set to zero
  vnn_fwd / det_fwd             new forward-noise draw at the same t (what the det spread control measures)
  err_vnn / err_det             x0 error of the prediction against the image itself
Usage: python noise_reach_mnist.py [n_images=512]  -> <rnd_report>/figures/noise_reach_mnist.json and stdout table
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/mnist")
import json
import os
import sys

import numpy as np
import torch

HERE = layout.workdir("report_handover")
RES = os.path.dirname(HERE)
import train  # noqa: E402
from ddpm import DDPM  # noqa: E402

torch.set_num_threads(min(16, os.cpu_count()))
N = int(sys.argv[1]) if len(sys.argv) > 1 else 512
TS = list(range(200, 250, 5))
G0 = f"{RES}/mnist_study/runs/g0"
ddpm = DDPM(device="cpu")


def load(stem):
    cfg = {**train.DEFAULTS, **json.load(open(stem + ".json"))["config"]}
    m = train.make_model(cfg)
    m.load_state_dict(torch.load(stem + ".pt", map_location="cpu"))
    return m.eval()


class ZeroUp0:
    def __init__(self, model):
        self.m = model.net.up0 if hasattr(model, "net") else model.up0

    def __enter__(self):
        self.h = self.m.register_forward_hook(lambda mod, inp, out: torch.zeros_like(out))

    def __exit__(self, *a):
        self.h.remove()


rms = lambda a, b: float(((a - b) ** 2).mean().sqrt())
KEYS = ["vnn_redraw", "vnn_off", "vnn_zero_up0", "det_zero_up0", "det_fwd", "vnn_fwd", "err_vnn", "err_det"]
out = {"n_images": N, "timesteps": TS, "T": 500, "seeds": {}}
for seed in (0, 1):
    vnn, det = load(f"{G0}/vnn_mid_s{seed}"), load(f"{G0}/det_s{seed}")
    S = np.load(f"{G0}/vnn_mid_s{seed}_samples.npz")
    idx = np.random.default_rng(0).choice(len(S["X"]), N, replace=False)
    x0 = torch.as_tensor(S["X"][idx], dtype=torch.float32)[:, None] / 255.0 * 2 - 1
    c = torch.as_tensor(S["Y"][idx], dtype=torch.long)
    mask = torch.zeros(N)
    R = {cl: {k: [] for k in KEYS} for cl in ("raw", "clamped")}
    varr = []
    g = torch.Generator().manual_seed(1 + seed)
    with torch.no_grad():
        for t in TS:
            a, b = ddpm.s["sqrtab"][t], ddpm.s["sqrtmab"][t]
            tt = torch.full((N, 1, 1, 1), t / ddpm.T)
            noisy = lambda: a * x0 + b * torch.randn(x0.shape, generator=g)
            xt, xt2 = noisy(), noisy()
            pred = lambda m, x: (x - m(x, c, tt, mask) * b) / a
            torch.manual_seed(10 + t)
            vs = [pred(vnn, xt) for _ in range(8)]
            v1, v2 = vs[0], vs[1]
            vnn.set_live(False)
            v0 = pred(vnn, xt)
            vnn.set_live(True)
            with ZeroUp0(vnn):
                vz = pred(vnn, xt)
            d1, d2 = pred(det, xt), pred(det, xt2)
            with ZeroUp0(det):
                dz = pred(det, xt)
            vf = pred(vnn, xt2)
            P = dict(vnn_redraw=(v1, v2), vnn_off=(v1, v0), vnn_zero_up0=(v1, vz), det_zero_up0=(d1, dz), det_fwd=(d1, d2),
                     vnn_fwd=(v1, vf), err_vnn=(v1, x0), err_det=(d1, x0))
            for k, (p, q) in P.items():
                R["raw"][k].append(rms(p, q))
                R["clamped"][k].append(rms(p.clamp(-1, 1), q.clamp(-1, 1)))
            V = torch.stack(vs)
            # variance across the 8 passes against the squared error of their mean (both per pixel, averaged)
            varr.append(float(V.var(0).mean() / ((V.mean(0) - x0) ** 2).mean()))
    res = {cl: {k: float(np.mean(v)) for k, v in R[cl].items()} for cl in R}
    res["var_across_passes_over_sq_error_of_mean"] = float(np.mean(varr))
    res["stored_mean_spread_K8"] = float(S["spread"].mean())
    out["seeds"][f"s{seed}"] = res
    print(f"seed {seed}: " + " ".join(f"{k} {v:.2e}" for k, v in res["raw"].items()), flush=True)
    print(f"  clamped: " + " ".join(f"{k} {v:.2e}" for k, v in res["clamped"].items()), flush=True)
    print(f"  variance across passes / squared error of the mean {res['var_across_passes_over_sq_error_of_mean']:.2e}, "
          f"stored mean spread (K=8) {res['stored_mean_spread_K8']:.2e}", flush=True)
dst = sys.argv[2] if len(sys.argv) > 2 else os.path.join(layout.workdir("figures"), "noise_reach_mnist.json")
json.dump(out, open(dst, "w"), indent=1)

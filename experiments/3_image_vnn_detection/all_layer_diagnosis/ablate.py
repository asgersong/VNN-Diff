"""Sampling ablations on the Shapes VNN checkpoint (runs/p3/vnn_s0*). Imports shapes_study, edits nothing.

Usage: python ablate.py <ablation> [n] [batch]
Each ablation samples n images from the same xT (seed 12345), labels them with labels.py,
saves out/<ablation>.npz and out/<ablation>.png (first 64 images), appends a line to out/results.jsonl.
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/shapes")
import json
import os
import sys
import time

import numpy as np
import torch

HERE = layout.workdir("overnight/diag_vnn")
SS = os.path.join(HERE, "..", "..", "shapes_study")
import labels  # noqa: E402
import unets  # noqa: E402
import vnn_unet  # noqa: E402
from diffusion import GaussianDiffusion, to_uint8  # noqa: E402

RUNS = os.path.join(SS, "runs", "p3")
OUT = os.path.join(HERE, "out")
DEV = "cuda:0"


class FixedVar(torch.nn.Module):
    """Drop the variance channel so the sampler uses beta_tilde, as the det baseline."""
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x, t, y=None):
        return self.m(x, t, y=y)[:, :1]


def set_noise_scale(model, c):
    """Multiply every Noisy layer's s by c (temperature on the activation noise)."""
    for mod in model.noisy():
        mod._c = c
        if not hasattr(mod, "_orig_fwd"):
            mod._orig_fwd = mod.forward

            def fwd(x, *a, _mod=mod, **k):
                m = _mod.means(x, *a, **k)
                if not _mod.live or _mod._c == 0:
                    return m
                return m + _mod._c * _mod.stds(x, *a, **k) * torch.randn_like(m)
            mod.forward = fwd


def load_vnn(ck):
    m = vnn_unet.VNNUNet(learned_var=True, noise="all")
    sd = torch.load(os.path.join(RUNS, ck), map_location="cpu")
    m.load_state_dict(sd)
    return m.to(DEV).eval()


def load_det(ck="det_s0.pt"):
    m = unets.UNet(image_size=64, in_channels=1, out_channels=1)
    m.load_state_dict(torch.load(os.path.join(RUNS, ck), map_location="cpu"))
    return m.to(DEV).eval()


def build(name):
    """name: <ckpt>[+off][+fixvar][+sX] e.g. vnn_s0+off+fixvar, vnn_s0_e50, det_s0, vnn_s0+s0.5"""
    parts = name.split("+")
    ck = parts[0]
    if ck.startswith("det"):
        model = load_det(ck + ".pt")
    else:
        model = load_vnn(ck + ".pt")
        if "off" in parts:
            model.set_live(False)
        for p in parts:
            if p.startswith("s") and p[1:].replace(".", "").isdigit():
                set_noise_scale(model, float(p[1:]))
        if "zres" in parts:  # noise off in the zero-initialised residual/attention output layers only
            set_noise_scale(model, 1.0)
            for nm, mod in model.named_modules():
                if isinstance(mod, vnn_unet.Noisy) and (nm.endswith("out_layers.3") or nm.endswith("proj_out")):
                    mod._c = 0.0
        if "onlyres" in parts:  # noise kept only in those layers
            set_noise_scale(model, 0.0)
            for nm, mod in model.named_modules():
                if isinstance(mod, vnn_unet.Noisy) and (nm.endswith("out_layers.3") or nm.endswith("proj_out")):
                    mod._c = 1.0
    if "fixvar" in parts:
        model = FixedVar(model)
    return model


def main():
    name = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    b = int(sys.argv[3]) if len(sys.argv) > 3 else 100
    os.makedirs(OUT, exist_ok=True)
    model = build(name)
    diff = GaussianDiffusion(1000, DEV)
    g = torch.Generator(device=DEV).manual_seed(12345)
    torch.manual_seed(0)
    xs, t0 = [], time.time()
    for i in range(0, n, b):
        xT = torch.randn(min(b, n - i), 1, 64, 64, generator=g, device=DEV)
        x, _ = diff.sample(model, xT, 250, (700, 850), K=0)
        xs.append(to_uint8(x))
        print(f"{name} {i + len(x)}/{n} {time.time() - t0:.0f}s", flush=True)
    X = np.concatenate(xs)
    lab = labels.label(X)
    np.savez_compressed(os.path.join(OUT, name + ".npz"), X=X, **{f"lab_{k}": v for k, v in lab.items()})
    grid(X[:64], lab["hall"][:64], os.path.join(OUT, name + ".png"))
    rec = {"ablation": name, "n": n, "xT_seed": 12345, **labels.summary(lab), "n_hall": int(lab["hall"].sum()),
           "sec": time.time() - t0}
    with open(os.path.join(OUT, "results.jsonl"), "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)


def grid(X, hall, path, cols=8):
    import cv2
    n = len(X)
    rows = (n + cols - 1) // cols
    G = np.full((rows * 68, cols * 68, 3), 80, np.uint8)
    for k in range(n):
        r, c = divmod(k, cols)
        tile = np.repeat(X[k][..., None], 3, 2)
        G[r * 68:r * 68 + 68, c * 68:c * 68 + 68] = (0, 0, 220) if hall[k] else (0, 160, 0)  # BGR border
        G[r * 68 + 2:r * 68 + 66, c * 68 + 2:c * 68 + 66] = tile
    cv2.imwrite(path, cv2.resize(G, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))


if __name__ == "__main__":
    main()

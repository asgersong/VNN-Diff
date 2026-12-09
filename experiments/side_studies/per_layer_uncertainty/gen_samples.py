"""Plain samples from a Shapes VNN (the 250-step sampler of vnndiff/shapes/diffusion.py, K=0), with labels.
Usage: python gen_samples.py <model.pt> <out.npz> [n] [batch] [seed]"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/shapes")
import os
import sys

import numpy as np
import torch

HERE = layout.workdir("overnight/layer_unc")
import labels  # noqa: E402
from diffusion import GaussianDiffusion, to_uint8  # noqa: E402
from shapes_layers import load_model  # noqa: E402

pt, out = sys.argv[1:3]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 1500
b = int(sys.argv[4]) if len(sys.argv) > 4 else 100
seed = int(sys.argv[5]) if len(sys.argv) > 5 else 4242
torch.cuda.set_per_process_memory_fraction(float(os.environ.get("MEM_FRAC", "0.25")))
model, lv, noise = load_model(pt, "cuda:0")
diff = GaussianDiffusion(1000, "cuda:0")
torch.manual_seed(seed)
g = torch.Generator(device="cuda:0").manual_seed(seed)
X, H = [], []
for i in range(0, n, b):
    xT = torch.randn(min(b, n - i), 1, 64, 64, generator=g, device="cuda:0")
    x, o = diff.sample(model, xT, 250, (700, 850), K=0)
    X.append(to_uint8(x)), H.append(o["hal"].cpu().numpy())
    print(f"sampled {i + len(x)}/{n}", flush=True)
X = np.concatenate(X)
lab = labels.label(X)
np.savez_compressed(out, X=X, hal_traj=np.concatenate(H), **{f"lab_{k}": v for k, v in lab.items()})
print({k: float(v.mean()) for k, v in lab.items() if v.dtype == bool})

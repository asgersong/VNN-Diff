"""Quick composition check of a trained generation model on CPU: sample n images (same sampler as train.py, no
scores) and print blank rate, hallucination rate and the true shape-count histogram. For an early read of a
generation whose full 5,500-sample scoring is still running on the GPU.
Usage: python quick_check.py <model.pt> <n> [seed] [threads]"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("vnndiff/shapes")
import os
import sys
import time

import numpy as np
import torch

HERE = layout.workdir("overnight/blank_mitigation/selection")
RES = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
import labels  # noqa: E402
import train  # noqa: E402
from diffusion import GaussianDiffusion, to_uint8  # noqa: E402

if __name__ == "__main__":
    path, n = sys.argv[1], int(sys.argv[2])
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    torch.set_num_threads(int(sys.argv[4]) if len(sys.argv) > 4 else 8)
    cfg = dict(train.DEFAULTS, model="vnn", noise="middle", learned_var=True)
    model = train.make_model(cfg)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    diff = GaussianDiffusion(1000, "cpu")
    g = torch.Generator().manual_seed(seed)
    xs, t0 = [], time.time()
    with torch.no_grad():
        for i in range(0, n, 50):
            xT = torch.randn(min(50, n - i), 1, 64, 64, generator=g)
            x, _ = diff.sample(model, xT, 250, (700, 850), K=0)
            xs.append(to_uint8(x))
            print(f"  {i + len(x)}/{n} ({time.time() - t0:.0f}s)", flush=True)
    X = np.concatenate(xs)
    lab = labels.label(X)
    c = np.minimum(lab["px"].sum(1), 3)
    print(f"{path}: n={n} blank {100 * lab['blank'].mean():.1f}% hall {100 * lab['hall'].mean():.1f}% "
          f"paper {100 * lab['paper_code_hall'].mean():.1f}% counts 0/1/2/3+ "
          f"{np.round(100 * np.bincount(c, minlength=4) / n, 1)}")
    os.makedirs(f"{HERE}/quick", exist_ok=True)
    np.savez_compressed(f"{HERE}/quick/" + os.path.basename(path).replace(".pt", f"_quick{n}_s{seed}.npz"), X=X)

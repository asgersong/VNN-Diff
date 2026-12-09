"""How much does the bottleneck activation noise move the eps prediction and the sampled images? CPU check.
Usage: python check_noise.py <model.pt> <run.json> [tiny.npz]"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
layout.use("experiments/5_noise_reach")
import json, sys
import numpy as np, torch
import noise_sample as ns
cfg = {**ns.train.DEFAULTS, **json.load(open(sys.argv[2]))["config"]}
m = ns.train.make_model(cfg); m.load_state_dict(torch.load(sys.argv[1], map_location="cpu")); m.eval()
diff = ns.GaussianDiffusion(1000, "cpu")
X = np.load(ns.os.path.join(ns.SH, "data", "train.npz"))["X"][:8]
x0 = torch.as_tensor(X, dtype=torch.float32)[:, None] / 127.5 - 1
torch.manual_seed(0)
ms = m.noisy()
with torch.no_grad():
    for t in [50, 300, 700, 900]:
        xt, _ = diff.q_sample(x0, torch.full((8,), t))
        tt = torch.full((8,), t)
        acts = m.record(True); ns.SCALE["c"] = 1.0
        e1 = m(xt, tt)[:, :1]; e1b = m(xt, tt)[:, :1]
        m.record(False)
        rs = np.mean([float(s.pow(2).mean().sqrt() / (mm.pow(2).mean().sqrt() + 1e-12)) for mm, s in acts[:len(ms)]])
        ns.SCALE["c"] = 0.0; e0 = m(xt, tt)[:, :1]
        print(f"t {t}: rms eps {e0.pow(2).mean().sqrt():.4f} | rms(on-off) {(e1 - e0).pow(2).mean().sqrt():.2e} "
              f"rms(on-on') {(e1 - e1b).pow(2).mean().sqrt():.2e} | mean rms(s)/rms(m) over {len(ms)} layers {rs:.3f}")
if len(sys.argv) > 3:
    T = np.load(sys.argv[3])
    a, b = T["X_c1"].astype(float), T["X_c0"].astype(float)
    print("images: max |c1-c0|", np.abs(a - b).max(), "mean", np.abs(a - b).mean(), "identical frac", (a == b).all((1, 2)).mean())
